"""文本切分：RecursiveCharacterTextSplitter，chunk_size=512，overlap≈20%。"""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_SIZE, CHUNK_OVERLAP


def get_splitter() -> RecursiveCharacterTextSplitter:
    """构建切分器，分隔符兼顾中文标点，保证切分在自然语义边界。"""
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        length_function=len,
    )


def split_documents(docs: list) -> list:
    """将 Document 列表切分为更小的块。"""
    return get_splitter().split_documents(docs)
