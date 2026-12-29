from langchain_chroma import Chroma

from paperqa.config import settings


def retrieve(question: str, vectorstore: Chroma) -> list:
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": settings.mmr_k,
            "fetch_k": settings.mmr_fetch_k,
            "lambda_mult": settings.mmr_lambda,
        },
    )
    mmr_docs = retriever.invoke(question)
    anchor_docs = vectorstore.similarity_search(
        question, k=settings.anchor_k, filter={"page": 0}
    )
    return anchor_docs + mmr_docs
