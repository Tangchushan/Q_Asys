"""Streamlit 交互界面：文档上传 / 知识库管理 / 流式问答。"""
import os

import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from config import DATA_DIR
from rag.loader import load_file, SUPPORTED_EXTS
from rag.splitter import split_documents
from rag.vectorstore import add_documents, count, clear as clear_vectorstore
from rag.chain import answer_stream

st.set_page_config(page_title="本地知识库问答", page_icon="📚", layout="wide")
st.title("📚 本地知识库智能问答系统")
st.caption("基于开源大模型 + RAG，全部本地运行，数据不出本机。")

# ---- 初始化会话状态 ----
if "messages" not in st.session_state:
    st.session_state.messages = []  # 存放 HumanMessage / AIMessage


# ============ 侧边栏：知识库管理 ============
with st.sidebar:
    st.header("🛠 知识库管理")

    # 当前知识库统计
    try:
        n = count()
        st.metric("已入库文本块数量", n)
    except Exception:
        st.metric("已入库文本块数量", "N/A")

    st.divider()

    # 文档上传
    uploaded_files = st.file_uploader(
        "上传知识文档",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files and st.button("📥 处理并入库", use_container_width=True):
        with st.spinner("正在加载、切分并向量化…"):
            total_chunks = 0
            for uf in uploaded_files:
                save_path = os.path.join(DATA_DIR, uf.name)
                with open(save_path, "wb") as f:
                    f.write(uf.getvalue())
                docs = load_file(save_path)
                chunks = split_documents(docs)
                add_documents(chunks)
                total_chunks += len(chunks)
                st.success(f"已入库：{uf.name}（{len(chunks)} 块）")
            st.info(f"本次共入库 {total_chunks} 个文本块。")
        st.rerun()

    st.divider()

    # 从 data/docs 重建知识库
    if st.button("♻️ 从本地文件夹重建", use_container_width=True):
        from rag.loader import load_all
        with st.spinner("重建中…"):
            clear_vectorstore()
            docs = load_all()
            chunks = split_documents(docs)
            add_documents(chunks)
            st.success(f"重建完成，共 {len(chunks)} 块。")
        st.rerun()

    # 清空
    if st.button("🗑 清空知识库", use_container_width=True):
        clear_vectorstore()
        st.session_state.messages = []
        st.success("已清空知识库与对话历史。")
        st.rerun()

    st.divider()
    st.markdown("**支持的格式**：TXT / Markdown / PDF")
    st.markdown(f"**文档目录**：`{DATA_DIR}`")


# ============ 主区：对话 ============
# 渲染历史
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# 输入框
if question := st.chat_input("请输入你的问题…"):
    # 展示用户消息
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append(HumanMessage(content=question))

    # 流式回答
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""
        source_docs = None
        try:
            for chunk, docs in answer_stream(question, history=st.session_state.messages[:-1]):
                full_answer += chunk
                placeholder.markdown(full_answer + "▌")
                if docs is not None:
                    source_docs = docs
            placeholder.markdown(full_answer)
        except Exception as e:
            full_answer = f"⚠️ 回答出错：{e}\n\n请确认 Ollama 已启动且已拉取模型。"
            placeholder.markdown(full_answer)

        # 展示来源
        if source_docs:
            with st.expander("📎 参考来源", expanded=False):
                seen = set()
                for d in source_docs:
                    src = d.metadata.get("source", "未知")
                    if src in seen:
                        continue
                    seen.add(src)
                    st.markdown(f"- **{src}**")

    st.session_state.messages.append(AIMessage(content=full_answer))
