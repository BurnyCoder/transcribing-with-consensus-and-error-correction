"""Build a static, offline audio player from validated turns. Escape all transcript content."""
import re
from html import escape
from pathlib import Path
from string import Template
from urllib.parse import quote

from .artifacts import save
from .turns import Turn


def _row(turn: Turn) -> str:
    """Only our own markup is trusted. Speech and speaker names are plain text."""
    speaker = escape(turn.speaker)
    words = re.sub(r"\[[?~]\]", r"<mark>\g<0></mark>", escape(turn.text))
    color = speaker if speaker in ("A", "B") else "other"
    return (
        f'<li data-time="{turn.start}" class="{"flag" if turn.flagged else "plain"}">'
        f'<button aria-label="Play from {turn.stamp}">{turn.stamp}</button>'
        f'<b class="{color}" aria-label="Speaker {speaker}">{speaker}</b><span>{words}</span></li>'
    )


def render_player(mp3: Path, turns: list[Turn]) -> Path:
    """Keep the MP3 separate so regenerating the transcript never duplicates the recording."""
    template = Template(Path(__file__).with_name("player.html").read_text(encoding="utf-8"))
    page = template.substitute(title=escape(mp3.stem), media=quote(mp3.name),
                               count=sum(t.flagged for t in turns), rows="\n".join(map(_row, turns)))
    output = mp3.with_name("review.html")
    save(output, page)
    return output
