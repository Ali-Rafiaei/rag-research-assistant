import os
import uuid

from dotenv import load_dotenv
from google import genai
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
EMBED_MODEL = "all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
)
EMPTY_REPLY_MESSAGE = "The model returned no answer. Please try rephrasing your question."


def create_client() -> genai.Client:
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Add it to the .env file locally, "
            "or to the Space's secrets on Hugging Face."
        )
    return genai.Client(api_key=api_key)


client = create_client()


def drop_references(pages: list) -> list:
    for i, page in enumerate(pages):
        lines = page.page_content.split("\n")
        for j, line in enumerate(lines):
            if line.strip().lower() in ["references", "bibliography"]:
                # Drop all lines from this point onwards
                kept_text = "\n".join(lines[:j])
                if kept_text:
                    page.page_content = kept_text
                    # Return pages up to and including this one
                    return pages[: i + 1]
                # Return pages up to this one if no text is kept
                return pages[:i]  # Return all pages if no references section is found
    return pages


def load_papers(pdf_paths: list[str]) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_chunks = []

    for path in pdf_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        loader = PyPDFLoader(path)
        pages = loader.load()
        pages = drop_references(pages)
        chunks = splitter.split_documents(pages)

        # Adding source metadata to each chunk
        for chunk in chunks:
            chunk.metadata["source_name"] = os.path.basename(path)

        all_chunks.extend(chunks)

    return all_chunks


def build_vectorstore(chunks: list) -> Chroma:
    # All in-memory Chroma stores in one process share a database, and LangChain's
    # default collection name is a constant, so each store needs its own name.
    vectorstore = Chroma.from_documents(
        chunks, embeddings, collection_name=f"session-{uuid.uuid4()}"
    )
    return vectorstore


def delete_vectorstore(vectorstore: Chroma | None) -> None:
    if vectorstore is not None:
        vectorstore.delete_collection()


def citation_label(metadata: dict) -> str:
    source = metadata.get("source_name", "Unknown")
    page = metadata.get("page")
    if page is None:
        return f"[{source}]"
    # PyPDFLoader counts pages from 0; readers count from 1.
    return f"[{source}, p.{page + 1}]"


def answer_with_citations(
    question: str,
    vectorstore: Chroma,
) -> str:
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5},
    )
    retrived_docs = retriever.invoke(question)
    anchor_docs = vectorstore.similarity_search(question, k=10, filter={"page": 0})
    docs = anchor_docs + retrived_docs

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

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    # response.text is None when Gemini returns no text, e.g. a blocked reply.
    return response.text or EMPTY_REPLY_MESSAGE


if __name__ == "__main__":
    chunks = load_papers(["./test_pdfs/zs6d.pdf", "./test_pdfs/foundpose.pdf"])
    vectorstore = build_vectorstore(chunks)
    print(
        answer_with_citations("How do these two papers' methods differ?", vectorstore)
    )
