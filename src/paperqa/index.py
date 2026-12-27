import uuid
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from paperqa.config import EMBED_MODEL


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Load the embedding model on first use, then reuse it."""
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
    )


def build_vectorstore(chunks: list) -> Chroma:
    # All in-memory Chroma stores in one process share a database, and LangChain's
    # default collection name is a constant, so each store needs its own name.
    vectorstore = Chroma.from_documents(
        chunks, get_embeddings(), collection_name=f"session-{uuid.uuid4()}"
    )
    return vectorstore


def delete_vectorstore(vectorstore: Chroma | None) -> None:
    if vectorstore is not None:
        vectorstore.delete_collection()
