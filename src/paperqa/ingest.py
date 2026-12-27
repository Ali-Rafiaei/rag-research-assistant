import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from paperqa.config import CHUNK_OVERLAP, CHUNK_SIZE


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
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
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
