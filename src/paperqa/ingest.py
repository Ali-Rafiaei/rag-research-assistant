import os

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from paperqa.config import settings


def load_pages(path: str) -> list[Document]:
    """Read a PDF into one Document per page. Page numbers start at 0."""
    return [
        Document(
            page_content=page.extract_text().strip(),
            metadata={"source": path, "page": number},
        )
        for number, page in enumerate(PdfReader(path).pages)
    ]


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
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    all_chunks = []

    for path in pdf_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        pages = load_pages(path)
        pages = drop_references(pages)
        chunks = splitter.split_documents(pages)

        # Adding source metadata to each chunk
        for chunk in chunks:
            chunk.metadata["source_name"] = os.path.basename(path)

        all_chunks.extend(chunks)

    return all_chunks
