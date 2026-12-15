"""Verify offline replay, safe exports and optional second listens on generated samples."""
import json
import subprocess

import pytest

from transcribe_consensus.audio import extract_audio
from transcribe_consensus.review import main


@pytest.fixture
def example(tmp_path, monkeypatch):
    """The review CLI must work in an empty folder without credentials or network access."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TRANSCRIBE_OUT", raising=False)
    src = tmp_path / "test #1 & demo.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=8", str(src)], check=True)
    d = tmp_path / "output" / src.stem
    extract_audio(src, d / (src.stem + ".mp3"))
    transcript = "[0:00] A: <script>bad()</script>\n[0:03] B: Hi[?].\n[0:03] A: [~]\n[0:06] C: Bye."
    (d / "consensus.txt").write_text(transcript.replace("Bye.", "Buy."), encoding="utf-8")
    (d / "corrected.txt").write_text(transcript, encoding="utf-8")
    return src, d, transcript


def test_offline_review_export_and_filter(example):
    src, d, text = example
    reviewed = d / "reviewed.txt"
    final = text.replace("Hi[?].", "Ahoj.")
    reviewed.write_text(final, encoding="utf-8")
    main([str(src), "--reviewed", str(reviewed), "--export", "--flags"])
    html = (d / "review.html").read_text(encoding="utf-8")
    assert "test%20%231%20%26%20demo.mp3" in html
    assert "&lt;script&gt;" in html and "<script>bad()" not in html
    assert 'class="flag"' in html and "Only flagged lines (1)" in html
    assert "Ahoj." in html and "Bye." in html
    assert src.with_suffix(".txt").read_text(encoding="utf-8") == final
    assert "+[0:03] B: Ahoj." in (d / "review.diff").read_text(encoding="utf-8")
    assert (d / "corrected.txt").read_text(encoding="utf-8") == text
    report = json.loads((d / "review.json").read_text(encoding="utf-8"))
    assert report["lines"] == 4 and report["speakers"] == {"A": 2, "B": 1, "C": 1}
    assert report["flagged_lines"] == [3]
    wave, = (d / "clips").glob("*.wav")
    assert wave.read_bytes().startswith(b"RIFF")
    with pytest.raises(FileExistsError):
        main([str(src), "--export"])
    assert src.with_suffix(".txt").read_text(encoding="utf-8") == final


def test_clip_review_is_explicit_and_unanchored(example, monkeypatch):
    src, d, original = example
    calls = []

    def fake_ask(client, label, model, instructions, prompt, audio):
        assert "Bye." not in prompt + instructions
        assert all(mime == "audio/wav" and data[:4] == b"RIFF" for _, mime, data in audio)
        calls.extend(audio)
        return "alternate reading"

    monkeypatch.setattr("transcribe_consensus.review.ask", fake_ask)
    monkeypatch.setattr("transcribe_consensus.review.OpenAI", lambda **kw: object())
    main([str(src), "--changes", "--clip", "0", "1.5", "--ask"])
    assert len(calls) == 2 and "alternate reading" in (d / "spot-checks.txt").read_text(encoding="utf-8")
    assert (d / "corrected.txt").read_text(encoding="utf-8") == original


def test_bad_manual_edits_and_out_of_range_clips_are_rejected(example):
    src, d, original = example
    edit = d / "manual.txt"
    edit.write_text(original.splitlines()[0], encoding="utf-8")
    with pytest.raises(ValueError, match="line count"):
        main([str(src), "--reviewed", str(edit), "--export"])
    with pytest.raises(ValueError, match="clip"):
        main([str(src), "--clip", "10", "20", "--ask"])
    assert not src.with_suffix(".txt").exists()
