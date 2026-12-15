"""Use the same timeline for validation, clip selection and the local player."""
import re
from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

from .stt import Segment


class Turn(NamedTuple):
    """Keep the original timestamp spelling so drift is detectable after proofreading."""

    stamp: str
    speaker: str
    text: str

    @property
    def start(self) -> int:
        minutes, seconds = self.stamp.split(":")
        return int(minutes) * 60 + int(seconds)

    @property
    def flagged(self) -> bool:
        return "[?]" in self.text or "[~]" in self.text


def parse_turns(text: str, duration: float, reference: list[Turn] | None = None) -> list[Turn]:
    """Reject malformed or reordered utterances. Overlap within a second is legitimate."""
    turns = []
    for line_no, line in enumerate(text.strip().splitlines(), 1):
        match = re.fullmatch(r"\[([0-9]+:[0-5][0-9])\] ([^:\s][^:]*?): (\S.*)", line)
        if not match:
            raise ValueError(f"Expected [m:ss] SPEAKER: text at line {line_no}")
        turn = Turn(*match.groups())
        if turn.start > duration or (turns and turn.start < turns[-1].start):
            raise ValueError(f"Out-of-order or out-of-range timestamp at line {line_no}")
        if reference is not None and (line_no > len(reference) or turn[:2] != reference[line_no - 1][:2]):
            raise ValueError(f"Changed timestamp or speaker at line {line_no}")
        turns.append(turn)
    if not turns or (reference is not None and len(turns) != len(reference)):
        raise ValueError("Transcript is empty or line count changed")
    return turns


def timing_checks(turns: Sequence[Turn | Segment], duration: float) -> dict:
    """Find listening candidates, never delete words on the basis of these heuristics."""
    starts = [t.start for t in turns]
    return {
        "speakers": Counter(t.speaker for t in turns if t.speaker),
        "first_start_seconds": starts[0], "last_start_seconds": starts[-1],
        "repeated_phrase_lines": [i for i, t in enumerate(turns, 1) if re.search(r"(.{2,240})\1{3}", t.text)],
        "long_intervals_seconds": [[a, b] for a, b in zip([0] + starts, starts + [duration]) if b - a >= 18],
    }
