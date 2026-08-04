import os

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBED_MODEL = "all-MinLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)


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
    vectorstore = Chroma.from_documents(chunks, embeddings)
    return vectorstore


if __name__ == "__main__":
    chunks = load_papers(["./test_pdfs/zs6d.pdf"])
    vectorstore = build_vectorstore(chunks)

    results = vectorstore.similarity_search(
        "What is the main contribution of this paper?", k=5
    )
    for r in results:
        print("-----------")
        print("Source:", r.metadata["source_name"], ":")
        print(r.metadata["page"], "-", r.page_content)
        print("-----------")
