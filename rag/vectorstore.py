"""向量库操作：Chroma 本地持久化，支持增/查/删/统计。"""
from langchain_chroma import Chroma

from rag.embeddings import get_embeddings
from config import CHROMA_DIR

COLLECTION_NAME = "knowledge_base"


def get_vectorstore() -> Chroma:
    """获取（或创建）持久化的 Chroma 向量库实例。"""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DIR,
    )


def add_documents(docs: list) -> None:
    """将切分后的文档块写入向量库。"""
    if not docs:
        return
    vs = get_vectorstore()
    vs.add_documents(docs)


def search(query: str, k: int = None):
    """语义检索，返回 (文档, 相似度) 列表。"""
    from config import TOP_K
    if k is None:
        k = TOP_K
    vs = get_vectorstore()
    return vs.similarity_search_with_relevance_scores(query, k=k)


def count() -> int:
    """返回向量库中文档块数量。"""
    try:
        vs = get_vectorstore()
        return vs._collection.count()
    except Exception:
        return 0


def clear() -> None:
    """删除整个 collection（清空知识库）。"""
    vs = get_vectorstore()
    try:
        vs.delete_collection()
    except Exception:
        pass
