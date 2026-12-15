"""Reproduce the paid workflow offline with synthetic audio and strict fake responses."""
import base64
import json
import subprocess
from types import SimpleNamespace

import httpx2
import pytest
from openai import OpenAI

from transcribe_consensus import load_raw, parse_args
from transcribe_consensus.audio_review import run_audio_review
from transcribe_consensus.merge import AUDIO_MODEL, ask
from transcribe_consensus.turns import parse_turns, timing_checks


@pytest.fixture
def recording(tmp_path):
    """Include spaces and punctuation so the output path cannot be treated as a URL."""
    src = tmp_path / "short & demo.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=4", str(src)], check=True)
    return src


READING = "[0:00] A: Ahoj.\n[0:01] B: Good dey[?].\n[0:01] A: [~]"
CORRECTED = READING.replace("dey[?]", "day")


class Client:
    """The first three speech calls are unprompted, followed by two hinted variants."""

    def __init__(self, responses):
        self.speech, self.requests = [], []
        self.answers = iter(responses)
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self.stt))
        self.responses = SimpleNamespace(create=self.respond)

    def stt(self, file, **kwargs):
        assert file.read()
        self.speech.append(kwargs)
        return "Ahoj. Good day."

    def respond(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(status="completed", usage=None, output_text=next(self.answers))


def options(src, *extra):
    return parse_args([str(src), "--audio-review", "--languages", "cs,sk,en",
                       "--whisper-languages", "sk", "--prompt", "spelling",
                       "--context", "two voices", "--out", str(src.parent / "out"), *extra])


def test_six_readings_and_audio_at_all_three_stages(recording):
    args = options(recording)
    client = Client([READING, READING, CORRECTED])
    assert run_audio_review(client, args) == CORRECTED
    directory = args.out / recording.stem
    runs = load_raw(directory / "raw.json")
    assert [t.run_id for t in runs] == [
        "gpt-transcribe", "whisper-1", "gpt-4o-transcribe-diarize",
        "gpt-transcribe[cs,sk,en]", "whisper-1[sk]", "gpt-6.3-astra[audio]",
    ]
    assert runs[-1].segments[-1].speaker == "A" and runs[-1].segments[-1].start == 1
    for call in client.speech[:3]:
        assert not {"language", "languages", "prompt"} & call.keys()
    assert client.speech[3]["languages"] == ["cs", "sk", "en"]
    assert client.speech[4]["language"] == "sk" and client.speech[4]["prompt"] == "spelling"
    assert len(client.requests) == 3
    for request in client.requests:
        assert request["model"] == "gpt-6.3-astra" and request["store"] is False
        parts = request["input"][0]["content"]
        url = next(p["audio_url"] for p in parts if p["type"] == "input_audio")
        assert url.startswith("data:audio/mpeg;base64,")
        assert base64.b64decode(url.split(",")[1]) == (directory / (recording.stem + ".mp3")).read_bytes()
    prompts = [call["input"][0]["content"][-1]["text"] for call in client.requests]
    assert "===== gpt-transcribe" not in prompts[0]
    assert all(t.run_id in p for t in runs for p in prompts[1:])
    assert "two voices" in prompts[1] and READING in prompts[2]
    assert (directory / "corrected.txt").read_text(encoding="utf-8") == CORRECTED
    assert "Good day" in (directory / "corrections.diff").read_text(encoding="utf-8")
    assert (directory / "review.html").is_file()
    report = json.loads((directory / "raw-review.json").read_text(encoding="utf-8"))
    assert report["gpt-transcribe"]["segments"] == 0
    assert "long_intervals_seconds" not in report["gpt-transcribe"]
    assert report["gpt-6.3-astra[audio]"]["speakers"] == {"A": 2, "B": 1}


def test_timing_checks_surface_gaps_and_loops_without_deleting_speech():
    turns = parse_turns("[0:01] A: Hello.\n[0:22] B: um um um um um\n[0:24] A: Bye.", 48)
    findings = timing_checks(turns, 48)
    assert findings["long_intervals_seconds"] == [[1, 22], [24, 48]]
    assert findings["repeated_phrase_lines"] == [2]
    assert turns[1].text == "um um um um um"


def test_bad_proofread_is_rejected_and_retry_reuses_finished_phases(recording):
    args = options(recording)
    directory = args.out / recording.stem
    with pytest.raises(ValueError, match="speaker|timestamp"):
        run_audio_review(Client([READING, READING, READING.replace("B:", "C:")]), args)
    assert not (directory / "corrected.txt").exists()
    assert (directory / "consensus.txt").read_text(encoding="utf-8") == READING
    assert len(load_raw(directory / "raw.json")) == 6
    retry = Client([CORRECTED])
    assert run_audio_review(retry, args) == CORRECTED
    assert not retry.speech and len(retry.requests) == 1
    with pytest.raises(ValueError, match="--out"):
        run_audio_review(retry, options(recording, "--prompt", "changed"))
    recording.write_bytes(b"other audio")
    with pytest.raises(ValueError, match="--out"):
        run_audio_review(retry, args)


def test_interrupted_speech_and_bad_direct_reading(recording):
    args = options(recording, "--no-merge", "--no-correct")
    client = Client([])
    def fail(file, **kwargs):
        if client.speech:
            raise TimeoutError
        return client.stt(file, **kwargs)
    client.audio.transcriptions.create = fail
    with pytest.raises(TimeoutError):
        run_audio_review(client, args)
    directory = args.out / recording.stem
    assert len(load_raw(directory / "raw.json")) == 1
    retry = Client(["malformed"])
    with pytest.raises(ValueError):
        run_audio_review(retry, args)
    assert len(retry.speech) == 4
    assert (directory / "audio-reading.txt").read_text(encoding="utf-8") == "malformed"
    assert len(load_raw(directory / "raw.json")) == 5


def test_from_raw_does_not_repeat_saved_models(recording):
    args = options(recording)
    run_audio_review(Client([READING, READING, CORRECTED]), args)
    raw = args.out / recording.stem / "raw.json"
    other = options(recording, "--out", str(recording.parent / "second"), "--from-raw", str(raw))
    client = Client([READING, CORRECTED])
    assert run_audio_review(client, other) == CORRECTED
    assert not client.speech and len(client.requests) == 2
    # Never turn an external JSON run identifier into a path outside the output folder.
    raw.write_text(json.dumps([{"run_id": "../../escape", "segments": [], "text": "test"}]))
    with pytest.raises(ValueError):
        load_raw(raw)


def test_from_raw_adds_only_missing_hint_passes(recording):
    """Choose languages after inspecting the automatic results, without paying for them twice."""
    imported = recording.parent / "raw.json"
    imported.write_text(json.dumps([{"run_id": model, "text": "Hi.", "segments": []}
                                    for model in ["gpt-transcribe", "whisper-1", "gpt-4o-transcribe-diarize"]]))
    args = options(recording, "--from-raw", str(imported))
    client = Client([READING, READING, CORRECTED])
    run_audio_review(client, args)
    assert [r["model"] for r in client.speech] == ["gpt-transcribe", "whisper-1"]
    assert client.speech[0]["languages"] == ["cs", "sk", "en"] and client.speech[1]["language"] == "sk"
    assert len(load_raw(args.out / recording.stem / "raw.json")) == 6


@pytest.mark.parametrize("text", ["", "comment", "[0:61] A: bad", "[0:05] A: late",
                                  "[0:02] A: a\n[0:01] B: b", "[0:00] A: "])
def test_reject_invalid_turns(text):
    with pytest.raises(ValueError):
        parse_turns(text, 4)


def test_long_input_fails_before_paid_calls(recording, monkeypatch):
    monkeypatch.setattr("transcribe_consensus.audio_review.duration_seconds", lambda _: 1201)
    client = Client([])
    with pytest.raises(ValueError, match="20 minutes"):
        run_audio_review(client, options(recording))
    assert not client.speech and not client.requests


def test_sdk_serializes_inline_audio_and_rejects_truncation():
    """Intercept the real SDK's serialized request locally, including response status handling."""
    def handle(request):
        body = json.loads(request.content)
        assert body["input"][0]["content"][1]["audio_url"] == "data:audio/mpeg;base64,YWJj"
        assert body["store"] is False
        message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "partial"}]}
        return httpx2.Response(200, json={"status": "incomplete", "output": [message]})

    transport = httpx2.MockTransport(handle)
    with (
        OpenAI(api_key="offline", http_client=httpx2.Client(transport=transport)) as client,
        pytest.raises(ValueError, match="incomplete"),
    ):
        ask(client, "test", AUDIO_MODEL, "Listen", "Transcribe", [("Audio", "audio/mpeg", b"abc")])


def test_prompt_only_has_distinct_run_id_and_no_legacy_models(recording):
    args = options(recording, "--languages", "", "--whisper-languages", "", "--models", "gpt-transcribe")
    client = Client([READING, READING, CORRECTED])
    run_audio_review(client, args)
    runs = load_raw(args.out / recording.stem / "raw.json")
    assert [r.run_id for r in runs] == ["gpt-transcribe", "gpt-transcribe[prompt]", "gpt-6.3-astra[audio]"]
    assert [c.get("prompt") for c in client.speech] == [None, "spelling"]
