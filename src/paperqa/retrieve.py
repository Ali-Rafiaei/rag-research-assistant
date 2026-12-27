from langchain_chroma import Chroma

from paperqa.config import ANCHOR_K, MMR_FETCH_K, MMR_K, MMR_LAMBDA


def retrieve(question: str, vectorstore: Chroma) -> list:
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": MMR_K, "fetch_k": MMR_FETCH_K, "lambda_mult": MMR_LAMBDA},
    )
    mmr_docs = retriever.invoke(question)
    anchor_docs = vectorstore.similarity_search(
        question, k=ANCHOR_K, filter={"page": 0}
    )
    return anchor_docs + mmr_docs
