"""Model discovery must not forward configuration values or raw provider errors to the terminal."""
import runpy
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest


def test_model_list_prints_only_relevant_names(monkeypatch, capsys):
    checker = Path(__file__).parents[1] / "scripts" / "check_models.py"
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    models = [SimpleNamespace(id=name) for name in ("whisper-1", "gpt-transcribe", "unrelated")]
    monkeypatch.setattr(openai, "OpenAI", lambda: SimpleNamespace(models=SimpleNamespace(list=lambda: models)))
    runpy.run_path(str(checker), run_name="__main__")
    assert capsys.readouterr().out.splitlines() == ["gpt-transcribe", "whisper-1"]

    def reject():
        raise openai.OpenAIError("private error details")

    monkeypatch.setattr(openai, "OpenAI", reject)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(checker), run_name="__main__")
    assert "private error details" not in str(exc.value)
    assert "private error details" not in capsys.readouterr().err
