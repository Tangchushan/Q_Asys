"""FastAPI 服务：把 RAG 问答封装为 HTTP 接口，含健康检查与日志。"""
import os
import logging
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage

from config import DATA_DIR
from rag.loader import load_file, load_all, SUPPORTED_EXTS
from rag.splitter import split_documents
from rag.vectorstore import add_documents, count, clear as clear_vectorstore
from rag.chain import answer

# ---- 日志配置 ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag-api")

app = FastAPI(title="本地知识库智能问答 API", version="1.0.0")


# ============ 数据模型 ============
class ChatRequest(BaseModel):
    question: str
    history: Optional[list[dict]] = None  # [{"role":"user","content":"..."}, ...]


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


# ============ 接口 ============
@app.get("/health")
def health():
    """健康检查：服务状态 + 知识库规模。"""
    return {"status": "ok", "chunks": count()}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """问答接口：输入问题，返回答案与来源文件。"""
    logger.info("收到问题: %s", req.question)

    # 转换历史
    history = None
    if req.history:
        history = []
        for m in req.history:
            if m["role"] == "user":
                history.append(HumanMessage(content=m["content"]))
            else:
                history.append(AIMessage(content=m["content"]))

    try:
        ans, docs = answer(req.question, history=history)
    except Exception as e:
        logger.exception("问答失败")
        raise HTTPException(status_code=500, detail=f"问答失败：{e}")

    # 去重来源
    sources = list({d.metadata.get("source", "未知") for d in docs})
    logger.info("返回答案(长度=%d), 来源=%s", len(ans), sources)
    return ChatResponse(answer=ans, sources=sources)


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    """上传文档并自动入库。"""
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTS:
        raise HTTPException(status_code=400, detail=f"不支持的格式: {ext}")

    save_path = os.path.join(DATA_DIR, file.filename)
    with open(save_path, "wb") as f:
        f.write(await file.read())

    docs = load_file(save_path)
    chunks = split_documents(docs)
    add_documents(chunks)
    logger.info("入库: %s, 块数=%d", file.filename, len(chunks))
    return {"filename": file.filename, "chunks": len(chunks), "total": count()}


@app.get("/documents")
def documents():
    """查看已入库文档（按文件名）与总块数。"""
    files = []
    if os.path.isdir(DATA_DIR):
        files = [f for f in os.listdir(DATA_DIR)
                 if os.path.splitext(f)[1].lower() in SUPPORTED_EXTS]
    return {"total_chunks": count(), "files": files}


@app.delete("/documents")
def clear_docs():
    """清空知识库。"""
    clear_vectorstore()
    logger.info("知识库已清空")
    return {"status": "cleared"}


@app.post("/rebuild")
def rebuild():
    """从 data/docs 目录全量重建知识库。"""
    clear_vectorstore()
    docs = load_all()
    chunks = split_documents(docs)
    add_documents(chunks)
    logger.info("重建完成, 块数=%d", len(chunks))
    return {"chunks": len(chunks)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
