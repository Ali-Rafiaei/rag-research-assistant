import chromadb
from langchain_core.documents import Document

import app
from paperqa.index import build_vectorstore, delete_vectorstore


def make_chunk(text, source_name):
    return Document(page_content=text, metadata={"source_name": source_name, "page": 0})


def test_one_session_cannot_retrieve_another_sessions_chunks():
    # Two visitors upload different papers to the same running app.
    build_vectorstore(
        [make_chunk("Alice's paper is about pose estimation.", "alice.pdf")]
    )
    store_b = build_vectorstore(
        [make_chunk("Bob's paper is about protein folding.", "bob.pdf")]
    )

    # Bob asks about Alice's topic: the question most likely to expose a leak.
    results = store_b.similarity_search("pose estimation", k=10)

    sources = {doc.metadata["source_name"] for doc in results}
    assert sources == {"bob.pdf"}


def collection_names():
    return {c.name for c in chromadb.Client().list_collections()}


def test_deleting_a_store_removes_only_its_own_collection():
    store_a = build_vectorstore([make_chunk("Paper A", "a.pdf")])
    store_b = build_vectorstore([make_chunk("Paper B", "b.pdf")])
    name_a = store_a._collection.name

    delete_vectorstore(store_a)

    assert name_a not in collection_names()
    assert len(store_b.similarity_search("Paper", k=10)) == 1


def test_uploading_again_deletes_the_previous_collection(monkeypatch):
    monkeypatch.setattr(
        app, "load_papers", lambda paths: [make_chunk("New", "new.pdf")]
    )
    old_store = build_vectorstore([make_chunk("Old", "old.pdf")])
    old_name = old_store._collection.name

    class UploadedFile:
        name = "new.pdf"

    new_store, *_ = app.upload_papers(
        [UploadedFile()], old_store, progress=lambda *args, **kwargs: None
    )

    assert old_name not in collection_names()
    assert new_store._collection.name in collection_names()
