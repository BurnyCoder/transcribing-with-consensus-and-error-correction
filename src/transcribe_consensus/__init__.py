"""transcribe-consensus: multi-model speech-to-text with an LLM-reconciled consensus transcript.

Global context: this is the orchestration wrapper. It reads config from `.env`/CLI, then runs
the phases in order: prepare audio chunks (audio.py) -> transcribe with each requested model
(stt.py) -> optionally merge into a consensus (merge.py) -> optionally proofread it for likely
mishearings (correct.py) -> write every intermediate result.
"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .artifacts import load_raw, write_outputs
from .audio import prepare_chunks
from .audio_review import run_audio_review
from .correct import correct
from .log import get_logger
from .merge import AUDIO_MODEL, consensus
from .stt import MODELS, language_runs, transcribe

# gpt-transcribe for the best text, whisper-1 for timestamps, the diarize model for speaker labels.
DEFAULT_MODELS = "gpt-transcribe,whisper-1,gpt-4o-transcribe-diarize"
# Keep the original text-only workflow's default when audio review is not requested.
DEFAULT_LLM = "gpt-6-astra"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI surface. Keep extra billable audio passes opt-in on the command line."""
    p = argparse.ArgumentParser(prog="transcribe-consensus", description=__doc__.splitlines()[0])
    p.add_argument("input", type=Path, help="video or audio file")
    p.add_argument("--models", default=os.getenv("TRANSCRIBE_MODELS", DEFAULT_MODELS),
                   help=f"comma-separated subset of {list(MODELS)} (default: %(default)s)")
    p.add_argument("--languages", default=os.getenv("TRANSCRIBE_LANGUAGES", ""),
                   help="comma-separated language hints (default: auto-detect)")
    p.add_argument("--audio-review", action="store_true",
                   help="add a direct speaker reading, audio-backed merge, correction and offline player")
    p.add_argument("--whisper-languages",
                   help="extra single-language Whisper readings in --audio-review mode, e.g. sk,cs")
    p.add_argument("--prompt", default=os.getenv("TRANSCRIBE_PROMPT"), help="vocabulary/style hint passed to the STT models")
    p.add_argument("--context", default=os.getenv("TRANSCRIBE_CONTEXT"), help="description of the recording for the merge step")
    p.add_argument("--merge-model", help="text consensus model (audio review uses GPT-6.3 Astra)")
    p.add_argument("--no-merge", action="store_true", help="skip the consensus step")
    p.add_argument("--correct-model", help="text correction model (audio review uses GPT-6.3 Astra)")
    p.add_argument("--no-correct", action="store_true", help="skip the error-correction step")
    p.add_argument("--out", type=Path, default=Path(os.getenv("TRANSCRIBE_OUT", "output")), help="output directory")
    p.add_argument("--from-raw", type=Path,
                   help="reuse raw.json. Audio review adds missing requested hint passes and the voice reading")
    args = p.parse_args(argv)
    if args.audio_review:
        if args.whisper_languages is None:
            args.whisper_languages = os.getenv("TRANSCRIBE_WHISPER_LANGUAGES", "")
        if any(m and m != AUDIO_MODEL for m in (args.merge_model, args.correct_model)):
            p.error(f"--audio-review requires {AUDIO_MODEL} for merge and correction")
        if args.no_merge and not args.no_correct:
            p.error("Use --no-merge --no-correct together for a raw-only audio review")
        args.merge_model = args.correct_model = AUDIO_MODEL
    else:
        if args.whisper_languages:
            p.error("--whisper-languages requires --audio-review")
        args.merge_model = args.merge_model or os.getenv("TRANSCRIBE_MERGE_MODEL", DEFAULT_LLM)
        args.correct_model = args.correct_model or os.getenv("TRANSCRIBE_CORRECT_MODEL", DEFAULT_LLM)
    return args


def main(argv: list[str] | None = None) -> None:
    """Entry point: load .env, parse args, run the phases, print the final transcript."""
    load_dotenv(".env")
    args = parse_args(argv)
    log = get_logger()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to a legacy codepage
    if args.audio_review:
        print(run_audio_review(OpenAI(timeout=1000.0, max_retries=1), args))
        return
    if (args.out / args.input.stem / "audio-review.json").exists():
        raise ValueError("This directory contains an audio review. Choose a different --out for the standard run.")
    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    specs = [MODELS[m.strip()] for m in args.models.split(",") if m.strip()]
    languages = [l.strip() for l in args.languages.split(",") if l.strip()]  # empty = auto-detect

    if args.from_raw:
        log.info("phase 1-2/4: skipped, loading transcripts from %s", args.from_raw)
        transcripts = load_raw(args.from_raw)
    else:
        log.info("phase 1/4: preparing audio for %s", args.input)
        chunks = prepare_chunks(args.input, args.out / args.input.stem)
        log.info("phase 1/4: %d chunk(s)", len(chunks))
        log.info("phase 2/4: transcribing with %s, language hints %s", [s.name for s in specs], languages or "auto")
        transcripts = [transcribe(client, s, chunks, langs, args.prompt) for s in specs for langs in language_runs(s, languages)]

    merged = None
    if not args.no_merge and len(transcripts) > 1:
        log.info("phase 3/4: merging %d transcripts with %s", len(transcripts), args.merge_model)
        merged = consensus(client, transcripts, args.merge_model, args.context)
    else:
        log.info("phase 3/4: merge skipped")
    best = merged if merged is not None else transcripts[0].render()

    corrected = None
    if not args.no_correct:
        log.info("phase 4/4: correcting likely mistranscriptions with %s", args.correct_model)
        corrected = correct(client, best, transcripts, args.correct_model, args.context)
    else:
        log.info("phase 4/4: correction skipped")

    d = write_outputs(args.out, args.input.stem, transcripts, merged, corrected)
    log.info("done: outputs in %s", d)
    print(corrected if corrected is not None else best)
