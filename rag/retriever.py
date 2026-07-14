"""检索器：基于向量库的相似度检索。"""
from langchain_chroma import Chroma

from rag.vectorstore import get_vectorstore
from config import TOP_K


def get_retriever(k: int = None):
    """返回 retriever 对象，供 RAG Chain 使用。"""
    if k is None:
        k = TOP_K
    vs: Chroma = get_vectorstore()
    return vs.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
