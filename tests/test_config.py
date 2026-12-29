from types import SimpleNamespace

import gradio as gr
import pytest
from pydantic import ValidationError

import app
from paperqa.config import Settings, settings


def load_settings():
    return Settings(_env_file=None)  # ignore the developer's own .env


def test_environment_variable_overrides_a_default(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "500")

    assert load_settings().chunk_size == 500


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("CHUNK_SIZE", "abc", "chunk_size"),
        ("CHUNK_OVERLAP", "1000", "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"),
        ("MMR_FETCH_K", "2", "MMR_FETCH_K must be at least MMR_K"),
        ("MMR_LAMBDA", "1.5", "mmr_lambda"),
    ],
)
def test_bad_value_is_rejected_with_a_message_naming_it(
    monkeypatch, name, value, message
):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError, match=message):
        load_settings()


def test_too_many_files_are_rejected_before_any_is_read(monkeypatch):
    monkeypatch.setattr(app, "load_papers", lambda paths: pytest.fail("read a file"))
    files = [SimpleNamespace(name=f"{i}.pdf") for i in range(settings.max_files + 1)]

    with pytest.raises(gr.Error, match=f"limit is {settings.max_files}"):
        app.upload_papers(files, None)


def test_errors_do_not_print_the_api_key(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("GOOGLE_API_KEY=secret\nCHUNK_OVERLAP=2000\n")

    with pytest.raises(ValidationError) as error:
        Settings(_env_file=env_file)

    assert "secret" not in str(error.value)
