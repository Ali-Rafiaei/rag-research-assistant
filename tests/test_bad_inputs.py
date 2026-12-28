from types import SimpleNamespace

import gradio as gr
import pytest
from langchain_core.documents import Document
from pypdf import PdfWriter

import app
from paperqa import generate
from paperqa.generate import answer_with_citations, get_client
from paperqa.index import build_vectorstore


def make_chunk(text, **metadata):
    return Document(page_content=text, metadata=metadata)


def no_progress(*args, **kwargs):
    pass


@pytest.fixture
def scanned_pdf(tmp_path):
    # A blank page behaves like a scan: the page exists but has no text to extract.
    path = tmp_path / "scan.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(path)
    return SimpleNamespace(name=str(path))


@pytest.fixture
def fake_gemini(monkeypatch):
    """Replaces Gemini. Records the prompt it gets and returns `reply`."""
    fake = SimpleNamespace(reply="An answer.", prompt=None)

    def generate_content(model, contents):
        fake.prompt = contents
        return SimpleNamespace(text=fake.reply)

    models = SimpleNamespace(generate_content=generate_content)
    monkeypatch.setattr(generate, "get_client", lambda: SimpleNamespace(models=models))
    return fake


def test_chunk_without_a_page_is_cited_by_filename_only(fake_gemini):
    store = build_vectorstore([make_chunk("Some text", source_name="a.pdf")])

    answer_with_citations("What is this?", store)

    assert "[a.pdf]:\nSome text" in fake_gemini.prompt


def test_page_numbers_in_citations_start_at_one(fake_gemini):
    store = build_vectorstore([make_chunk("Some text", source_name="a.pdf", page=0)])

    answer_with_citations("What is this?", store)

    assert "[a.pdf, p.1]:\nSome text" in fake_gemini.prompt


def test_empty_model_reply_gives_a_message(fake_gemini):
    fake_gemini.reply = None
    store = build_vectorstore([make_chunk("Some text", source_name="a.pdf", page=0)])

    answer = answer_with_citations("What is this?", store)

    assert "no answer" in answer


def test_scanned_pdf_gives_a_clear_error_and_keeps_the_old_papers(scanned_pdf):
    old_store = build_vectorstore([make_chunk("Old", source_name="old.pdf", page=0)])

    with pytest.raises(gr.Error, match="scan.pdf.*scanned"):
        app.upload_papers([scanned_pdf], old_store, progress=no_progress)

    assert len(old_store.similarity_search("Old", k=1)) == 1


def test_scanned_pdf_among_readable_ones_is_named_in_the_status(
    monkeypatch, scanned_pdf
):
    readable = [make_chunk("Text", source_name="good.pdf", page=0)]
    monkeypatch.setattr(app, "load_papers", lambda paths: readable)

    _, status, *_ = app.upload_papers(
        [SimpleNamespace(name="good.pdf"), scanned_pdf], None, progress=no_progress
    )

    assert "Loaded 1 chunks from good.pdf" in status
    assert "Skipped scan.pdf" in status


def test_missing_api_key_error_names_the_setting(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        get_client()
