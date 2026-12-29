from types import SimpleNamespace

import gradio as gr
import pytest

import app
from paperqa.config import settings


def test_gradio_is_told_to_delete_old_uploads():
    _, max_age = app.demo.delete_cache

    assert max_age == settings.session_ttl_seconds


def test_loading_files_that_were_deleted_asks_for_them_again(tmp_path):
    deleted = SimpleNamespace(name=str(tmp_path / "gone.pdf"))

    with pytest.raises(gr.Error, match="expired"):
        app.upload_papers([deleted], None, progress=lambda *args, **kwargs: None)
