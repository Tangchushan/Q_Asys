"""文档加载与清洗：支持 TXT / Markdown / PDF。"""
import os
import re

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.documents import Document

from config import DATA_DIR

# 支持的文件后缀
SUPPORTED_EXTS = {".txt", ".md", ".pdf"}


def clean_text(text: str) -> str:
    """清洗文本：合并多余空行、去除行尾空白。"""
    if not text:
        return ""
    # 合并 3 个及以上换行为 2 个
    text = re.sub(r"\n{3,}", "\n\n", text)
    # 去除每行尾部空白
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


def load_file(file_path: str) -> list[Document]:
    """加载单个文件，返回 Document 列表（已清洗）。"""
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"不支持的文件格式: {ext}，仅支持 {SUPPORTED_EXTS}")

    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    else:  # .txt / .md 都按文本加载
        loader = TextLoader(file_path, encoding="utf-8")

    docs = loader.load()
    file_name = os.path.basename(file_path)
    for d in docs:
        d.page_content = clean_text(d.page_content)
        d.metadata["source"] = file_name
    return docs


def load_all() -> list[Document]:
    """加载 DATA_DIR 下所有支持格式的文档。"""
    all_docs: list[Document] = []
    if not os.path.isdir(DATA_DIR):
        return all_docs
    for fname in sorted(os.listdir(DATA_DIR)):
        if os.path.splitext(fname)[1].lower() in SUPPORTED_EXTS:
            try:
                all_docs.extend(load_file(os.path.join(DATA_DIR, fname)))
            except Exception as e:  # 单个文件出错不影响其它
                print(f"[警告] 加载 {fname} 失败: {e}")
    return all_docs
