"""UTF-8 checkpoints shared by the standard pipeline and the audio review workflow."""
import difflib
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from .stt import Segment, Transcript


def sha256(path: Path) -> str:
    """Hash large source recordings without loading them into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, text: str) -> None:
    """Replace a checkpoint only after its complete contents have been written."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def changes(before: str, after: str, source: str, target: str) -> str:
    """Generate a zero-context unified diff, including inputs without a terminal newline."""
    diff = difflib.unified_diff(before.splitlines(), after.splitlines(), source, target, n=0, lineterm="")
    return "\n".join(diff) + "\n"


def _validate_ids(transcripts: list[Transcript]) -> None:
    """Only permit distinct, safe filename components from flags and imported raw JSON."""
    seen = {"consensus", "corrected", "reviewed", "audio-reading", "spot-checks"}
    if not transcripts:
        raise ValueError("At least one transcription is required")
    for t in transcripts:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*(?:\[[a-zA-Z0-9,_-]+\])?", t.run_id):
            raise ValueError(f"Invalid run ID: {t.run_id!r}")
        if t.run_id.casefold() in seen:
            raise ValueError(f"Duplicate or reserved run ID: {t.run_id!r}")
        seen.add(t.run_id.casefold())


def load_raw(path: Path) -> list[Transcript]:
    """Load each model's text and timestamped segments from a previous run."""
    data = json.loads(path.read_text(encoding="utf-8"))
    runs = [Transcript(d["run_id"], d["text"], [Segment(**s) for s in d["segments"]]) for d in data]
    _validate_ids(runs)
    return runs


def write_outputs(out_dir: Path, stem: str, transcripts: list[Transcript], merged: str | None,
                  corrected: str | None = None) -> Path:
    """Save raw evidence first, then any available consensus and proofreading diff."""
    _validate_ids(transcripts)
    d = out_dir / stem
    d.mkdir(parents=True, exist_ok=True)
    save(d / "raw.json", json.dumps([asdict(t) for t in transcripts], ensure_ascii=False, indent=1))
    for t in transcripts:
        save(d / f"{t.run_id}.txt", t.render())
    if merged is not None:
        save(d / "consensus.txt", merged)
    if corrected is not None:
        before = merged if merged is not None else transcripts[0].render()
        save(d / "corrections.diff", changes(before, corrected, "input", "corrected.txt"))
        save(d / "corrected.txt", corrected)
    return d
