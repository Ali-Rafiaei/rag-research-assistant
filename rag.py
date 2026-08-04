import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_papers(pdf_paths: list[str]) -> list:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    all_chunks = []

    for path in pdf_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        loader = PyPDFLoader(path)
        pages = loader.load()
        chunks = splitter.split_documents(pages)

        # Adding source metadata to each chunk
        for chunk in chunks:
            chunk.metadata["source_name"] = os.path.basename(path)

        all_chunks.extend(chunks)

    return all_chunks
