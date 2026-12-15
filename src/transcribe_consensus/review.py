"""Inspect a saved transcript locally. Only --ask submits selected audio for a second listen."""
import argparse
import json
import logging
import os
import re
import subprocess
from collections import Counter
from itertools import batched
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .artifacts import changes, save, sha256
from .audio import duration_seconds, extract_audio
from .log import get_logger
from .merge import AUDIO_MODEL, ask
from .player import render_player
from .turns import Turn, parse_turns

log = logging.getLogger("transcribe")


def _report(turns: list[Turn], duration: float, changed: list[int]) -> dict:
    """Suggest places to listen. Silence and genuine repetitions can trigger these checks."""
    starts = [t.start for t in turns]
    return {
        "duration_seconds": duration, "lines": len(turns),
        "speakers": Counter(t.speaker for t in turns),
        "flagged_lines": [i for i, t in enumerate(turns, 1) if t.flagged],
        "changed_lines": changed,
        "uncertain_words": sum(t.text.count("[?]") for t in turns),
        "unclear_spans": sum(t.text.count("[~]") for t in turns),
        "repeated_phrase_lines": [i for i, t in enumerate(turns, 1) if re.search(r"(.{2,65})\1{3}", t.text)],
        "long_intervals_seconds": [[a, b] for a, b in zip([0] + starts, starts + [duration]) if b - a >= 18],
    }


def _ranges(turns: list[Turn], report: dict, args: argparse.Namespace) -> list[tuple[float, float]]:
    """Pad selected lines, allowing simultaneous turns, and deduplicate matching intervals."""
    duration = report["duration_seconds"]
    ranges = set()
    for start, end in args.clip:
        if not (0 <= start < end <= duration and end - start <= 60):
            raise ValueError(f"Invalid clip {start}–{end}. Choose up to 60 seconds within the recording.")
        ranges.add((start, end))
    selected = set(report["flagged_lines"] if args.flags else [])
    if args.changes:
        selected.update(report["changed_lines"])
    for i in selected:
        start = turns[i - 1].start
        following = next((t.start for t in turns[i:] if t.start > start), duration)
        ranges.add((max(0, start - 2), min(duration, following + 2, start + 58)))
    return sorted(ranges)


def _extract_clips(src: Path, folder: Path, ranges: list[tuple[float, float]]) -> list[Path]:
    """Re-decode the original, avoiding a second lossy conversion. https://ffmpeg.org/ffmpeg.html"""
    clips = []
    folder.mkdir(exist_ok=True)
    for start, end in ranges:
        path = folder / f"{start:g}-{end:g}.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", str(start), "-t", str(end - start),
                        "-i", str(src), "-vn", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(path)], check=True)
        clips.append(path)
    log.info("Saved %d clips from the original in %s", len(clips), folder)
    return clips


def _listen(clips: list[Path], folder: Path, languages: str) -> None:
    """Get unanchored alternatives. The reviewer decides which changes, if any, to accept."""
    client = OpenAI(timeout=250.0, max_retries=0)
    instructions = (
        "Transcribe each isolated excerpt verbatim in its original language or mix of languages. "
        "Listen for distant voices. Mark doubtful words with [?] and unclear speech with [~]. "
        "Do not complete clipped speech. Return each excerpt's time label followed by its transcription."
    )
    prompt = "Keep the clips in the order supplied."
    if languages:
        prompt += f" Possible languages: {languages}."
    readings = []
    # Eight 60-second mono 24 kHz PCM16 clips occupy about 22 MiB before base64 encoding.
    for batch in batched(clips, 8):
        audio = [(f"{p.stem} seconds", "audio/wav", p.read_bytes()) for p in batch]
        readings.append(ask(client, "spot check", AUDIO_MODEL, instructions, prompt, audio))
        save(folder / "spot-checks.txt", "\n\n".join(readings))


def main(argv: list[str] | None = None) -> None:
    """Rebuild the player and review report from the saved turn sequence."""
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="original recording")
    parser.add_argument("--out", type=Path, default=Path(os.getenv("TRANSCRIBE_OUT", "output")))
    parser.add_argument("--reviewed", type=Path, help="edited transcript with the same timestamps and speakers")
    parser.add_argument("--export", action="store_true", help="write a new sibling .txt without overwriting")
    parser.add_argument("--flags", action="store_true", help="save local WAV clips for [?] and [~] lines")
    parser.add_argument("--changes", action="store_true", help="include lines changed during correction or review")
    parser.add_argument("--clip", type=float, nargs=2, action="append", default=[], metavar=("START", "END"),
                        help="additional range in seconds, up to 60 seconds, repeatable")
    parser.add_argument("--ask", action="store_true", help="send only selected clips to OpenAI for a paid second listen")
    parser.add_argument("--languages", default=os.getenv("TRANSCRIBE_LANGUAGES", ""), help="language hints for --ask")
    args = parser.parse_args(argv)
    get_logger()
    src = args.input
    folder = args.out / src.stem
    mp3 = folder / (src.stem + ".mp3")
    manifest = folder / "audio-review.json"
    if manifest.exists():
        settings = json.loads(manifest.read_text(encoding="utf-8"))
        if sha256(src) != settings["source_sha256"] or sha256(mp3) != settings["mp3_sha256"]:
            raise ValueError("Recording or playback file differs from the original audio review")
    duration = duration_seconds(src)
    merged, proof = folder / "consensus.txt", folder / "corrected.txt"
    base = proof if proof.exists() else merged
    if not base.exists():
        raise ValueError(f"No corrected.txt or consensus.txt in {folder}. Check --out and the input name.")
    before = base.read_text(encoding="utf-8")
    text = args.reviewed.read_text(encoding="utf-8-sig") if args.reviewed else before
    original = parse_turns(merged.read_text(encoding="utf-8") if merged.exists() else before, duration)
    corrected = parse_turns(before, duration, original)
    turns = parse_turns(text, duration, corrected)
    changed = [i for i, (a, b, c) in enumerate(zip(original, corrected, turns, strict=True), 1) if a != b or b != c]
    report = _report(turns, duration, changed)
    ranges = _ranges(turns, report, args)
    if args.export:
        # Exclusive creation protects existing notes, including earlier manually edited copies.
        with src.with_suffix(".txt").open("x", encoding="utf-8") as stream:
            stream.write(text)
    if args.reviewed:
        save(folder / "review.diff", changes(before, text, base.name, args.reviewed.name))
    if not mp3.exists():
        extract_audio(src, mp3)
    save(folder / "review.json", json.dumps(report, ensure_ascii=False, indent=2))
    player = render_player(mp3, turns)
    log.info("Review %s: %d lines, %d flagged, %d changed", player, len(turns), len(report["flagged_lines"]), len(changed))
    if ranges:
        clips = _extract_clips(src, folder / "clips", ranges)
        if args.ask:
            _listen(clips, folder, args.languages)
    elif args.ask:
        log.info("No clips selected. No API requests sent.")
