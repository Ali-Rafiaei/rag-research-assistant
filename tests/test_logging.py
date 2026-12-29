import logging
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import app
from paperqa import generate
from paperqa.index import build_vectorstore
from paperqa.log import log_request, log_time


@pytest.fixture(autouse=True)
def capture_info(caplog):
    caplog.set_level(logging.INFO, logger="paperqa")


@pytest.fixture
def store():
    metadata = {"source_name": "private.pdf", "page": 0}
    return build_vectorstore([Document(page_content="Paper text", metadata=metadata)])


def use_gemini(monkeypatch, generate_content):
    models = SimpleNamespace(generate_content=generate_content)
    monkeypatch.setattr(generate, "get_client", lambda: SimpleNamespace(models=models))


def test_a_question_logs_each_stage_with_one_id_and_nothing_private(
    monkeypatch, caplog, store
):
    use_gemini(monkeypatch, lambda **kwargs: SimpleNamespace(text="Secret answer"))

    app.ask_question("Secret question?", store)

    assert [r.getMessage().split()[0] for r in caplog.records] == [
        "retrieve",
        "generate",
        "question",
    ]
    assert len({r.request_id for r in caplog.records}) == 1
    for private in ("Secret", "private.pdf", "Paper text"):
        assert private not in caplog.text


def test_a_crash_is_logged_with_its_id_and_traceback(monkeypatch, caplog, store):
    def fail(**kwargs):
        raise ConnectionError("Gemini is down")

    use_gemini(monkeypatch, fail)

    with pytest.raises(ConnectionError):
        app.ask_question("Question?", store)

    crash = caplog.records[-1]
    assert crash.levelname == "ERROR"
    assert crash.exc_info[0] is ConnectionError
    assert crash.request_id == caplog.records[0].request_id != "-"


def test_requests_running_at_the_same_time_keep_their_own_ids(caplog):
    both_running = Barrier(2, timeout=5)

    @log_request("request")
    def handle(name):
        with log_time(name):
            both_running.wait()
        both_running.wait()

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(handle, ["a", "b"]))

    ids = {r.getMessage()[0]: r.request_id for r in caplog.records[:2]}
    assert ids["a"] != ids["b"]
    assert {r.request_id for r in caplog.records[2:]} == set(ids.values())
