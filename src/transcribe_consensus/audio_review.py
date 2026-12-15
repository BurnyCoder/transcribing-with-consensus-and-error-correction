"""Opt-in file transcription with an independent voice reading and audio at both editing stages."""
import json
import logging
import re
from argparse import Namespace
from pathlib import Path

from openai import OpenAI

from .artifacts import load_raw, save, sha256, write_outputs
from .audio import duration_seconds, extract_audio
from .correct import correct
from .merge import AUDIO_MODEL, Audio, ask, consensus
from .player import render_player
from .stt import MODELS, Segment, Transcript, transcribe
from .turns import parse_turns, timing_checks

log = logging.getLogger("transcribe")
DIRECT = f"{AUDIO_MODEL}[audio]"
VOICE_PROMPT = """Transcribe the full recording verbatim with one utterance per line.
Keep the original language, switches of language, dialect, repetitions, interruptions, fillers and
quiet replies. Give each distinct voice a consistent anonymous letter in order of appearance.
Use chronological [m:ss] A: text lines with times relative to the beginning of the audio.
Mark doubtful words with [?] and unintelligible speech with [~]. Do not complete missing words.
Return only transcript lines, with no headings or commentary."""


def _csv(value: str) -> list[str]:
    """Keep the supplied order, deduplicating repeated language codes and model names."""
    return list(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def _readings(args: Namespace) -> list[tuple[str, list[str], str | None]]:
    """Retain the unprompted baselines, then add only the requested hint passes."""
    models = _csv(args.models)
    if not models or set(models) - MODELS.keys():
        raise ValueError(f"Choose one or more of {list(MODELS)}")
    languages, whisper = _csv(args.languages), _csv(args.whisper_languages)
    if any(not re.fullmatch("[a-z]{2}", code) for code in languages + whisper):
        raise ValueError("Use lowercase two-letter language codes, e.g. cs,sk,en")
    # Imports supply the baseline. Only add explicitly configured hint passes that are missing.
    plan = [] if args.from_raw else [(name, [], None) for name in models]
    if languages or args.prompt:
        if "gpt-transcribe" not in models:
            raise ValueError("Include gpt-transcribe for --languages or --prompt in audio review")
        plan.append(("gpt-transcribe", languages, args.prompt))
    if whisper and "whisper-1" not in models:
        raise ValueError("Include whisper-1 for --whisper-languages")
    plan.extend(("whisper-1", [code], args.prompt) for code in whisper)
    return plan


def _prepare(args: Namespace, folder: Path, mp3: Path) -> float:
    """Pin audio and run settings so retries cannot silently mix sources or recognition hints."""
    manifest = folder / "audio-review.json"
    settings = {
        "version": 1, "source_sha256": sha256(args.input), "audio_model": AUDIO_MODEL,
        "context": args.context, "models": args.models, "languages": args.languages,
        "whisper_languages": args.whisper_languages, "prompt": args.prompt,
        "raw_sha256": sha256(args.from_raw) if args.from_raw else None,
    }
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        digest = previous.pop("mp3_sha256")
        if previous != settings or not mp3.is_file() or sha256(mp3) != digest:
            raise ValueError("Audio or settings changed. Use a fresh --out directory.")
        log.info("Resuming verified recording and settings in %s", folder)
    else:
        if folder.exists() and any(folder.iterdir()):
            raise ValueError("Output already contains unrelated files. Choose a fresh --out directory.")
        if args.from_raw:
            source = args.from_raw.with_name(manifest.name)
            if source.exists() and json.loads(source.read_text(encoding="utf-8"))["source_sha256"] != settings["source_sha256"]:
                raise ValueError("Imported raw transcripts belong to a different recording")
        if duration_seconds(args.input) > 20 * 60:
            raise ValueError("Audio review supports up to 20 minutes. See docs/audio-review.md for splitting.")
        extract_audio(args.input, mp3)
        settings["mp3_sha256"] = sha256(mp3)
        save(manifest, json.dumps(settings, indent=2, ensure_ascii=False))
    # https://developers.openai.com/api/docs/guides/audio-understanding#formats-and-limits
    duration = duration_seconds(mp3)
    if duration > 20 * 60:
        raise ValueError("Audio review supports up to 20 minutes per MP3. See docs/audio-review.md for splitting.")
    log.info("Audio %.2fs, sha256=%s", duration, settings["source_sha256"])
    return duration


def _collect(client: OpenAI, args: Namespace, mp3: Path, audio: Audio, duration: float) -> list[Transcript]:
    """Commit each successful reading before starting the next billable API call."""
    folder = mp3.parent
    raw = folder / "raw.json"
    source = raw if raw.exists() else args.from_raw
    runs = load_raw(source) if source else []
    saved = {t.run_id for t in runs}
    for model, hints, prompt in _readings(args):
        run_id = model + (f"[{','.join(hints)}]" if hints else "[prompt]" if prompt else "")
        if run_id in saved:
            continue
        reading = transcribe(client, MODELS[model], [(mp3, 0.0)], hints, prompt, run_id=run_id)
        if not reading.render().strip():
            raise ValueError(f"No speech returned by {run_id}")
        runs.append(reading)
        write_outputs(args.out, args.input.stem, runs, None)

    if DIRECT not in saved:
        # This pass gets the recording and language hints, never earlier model outputs.
        prompt = "Transcribe from the first audible word through the last."
        if args.languages:
            prompt += f" Possible languages: {args.languages}."
        text = ask(client, "voice reading", AUDIO_MODEL, VOICE_PROMPT, prompt, audio)
        save(folder / "audio-reading.txt", text)
        segments = [Segment(t.start, t.text, t.speaker) for t in parse_turns(text, duration)]
        runs.append(Transcript(DIRECT, text, segments))
    write_outputs(args.out, args.input.stem, runs, None)
    return runs


def run_audio_review(client: OpenAI, args: Namespace) -> str:
    """Resume complete phases, saving the consensus even if the proofreader fails later."""
    folder = args.out / args.input.stem
    mp3 = folder / f"{args.input.stem}.mp3"
    duration = _prepare(args, folder, mp3)
    audio = [("Full recording", "audio/mpeg", mp3.read_bytes())]
    runs = _collect(client, args, mp3, audio, duration)
    # Text-only models provide no time anchors. Omit timing checks for them.
    report = {}
    for run in runs:
        entry = {"segments": len(run.segments), "characters": len(run.text)}
        if run.segments:
            entry.update(timing_checks(run.segments, duration))
        report[run.run_id] = entry
    save(folder / "raw-review.json", json.dumps(report, indent=2, ensure_ascii=False))
    if args.no_merge:
        return runs[0].render()

    merged, corrected = folder / "consensus.txt", folder / "corrected.txt"
    if not merged.exists():
        text = consensus(client, runs, args.merge_model, args.context, audio=audio)
        parse_turns(text, duration)
        save(merged, text)
    best = merged.read_text(encoding="utf-8")
    turns = parse_turns(best, duration)
    if not args.no_correct:
        proof = (corrected.read_text(encoding="utf-8") if corrected.exists() else
                 correct(client, best, runs, args.correct_model, args.context, audio=audio))
        turns = parse_turns(proof, duration, turns)
        write_outputs(args.out, args.input.stem, runs, best, proof)
        best = proof
    render_player(mp3, turns)
    log.info("Done: %d turns, %d flagged. Review %s", len(turns), sum(t.flagged for t in turns), folder / "review.html")
    return best
