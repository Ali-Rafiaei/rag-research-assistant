import os
from functools import lru_cache

from google import genai
from langchain_chroma import Chroma

from paperqa.config import settings
from paperqa.log import log_time
from paperqa.retrieve import retrieve

EMPTY_REPLY_MESSAGE = (
    "The model returned no answer. Please try rephrasing your question."
)


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    """Connect to Gemini on first use, then reuse the client."""
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to the .env file locally, "
            "or to the Space's secrets on Hugging Face."
        )
    return genai.Client(api_key=api_key)


def citation_label(metadata: dict) -> str:
    source = metadata.get("source_name", "Unknown")
    page = metadata.get("page")
    if page is None:
        return f"[{source}]"
    # Pages are stored counting from 0; readers count from 1.
    return f"[{source}, p.{page + 1}]"


def answer_with_citations(
    question: str,
    vectorstore: Chroma,
) -> str:
    with log_time("retrieve") as details:
        docs = retrieve(question, vectorstore)
        details["chunks"] = len(docs)

    context_parts = []
    for doc in docs:
        context_parts.append(f"{citation_label(doc.metadata)}:\n{doc.page_content}")
    context = "\n\n".join(context_parts)

    prompt = (
        "You are a research assistant. Answer the question using only the provided context. "
        "After each claim, cite the source in brackets using the format [filename, p.X].\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\nAnswer:"
    )

    with log_time("generate") as details:
        details["model"] = settings.generation_model
        response = get_client().models.generate_content(
            model=settings.generation_model,
            contents=prompt,
        )

    # response.text is None when Gemini returns no text, e.g. a blocked reply.
    return response.text or EMPTY_REPLY_MESSAGE
