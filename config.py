"""全局配置：路径、模型、切分与检索参数。可通过 .env 覆盖。"""
import os
from dotenv import load_dotenv

load_dotenv()

# ---- 路径 ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "docs")          # 知识源文档目录
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")           # 向量库持久化目录

# ---- 模型 ----
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")  # 默认改为3b
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")  # 嵌入模型
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# ---- 文本切分 ----
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))           # 每块最大字符数
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))    # 块间重叠(≈20%)

# ---- 检索 ----
TOP_K = int(os.getenv("TOP_K", "5"))                       # 检索返回的文本块数量

# 确保目录存在
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)
