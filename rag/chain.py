"""RAG 核心链：检索 → 拼接上下文 → 提示 → 大模型生成，支持流式与多轮。"""
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser

from rag.retriever import get_retriever
from rag.prompts import SYSTEM_PROMPT
from config import LLM_MODEL, OLLAMA_BASE_URL, TOP_K


def get_llm() -> ChatOllama:
    """本地大模型（经 Ollama），低温度减少随机性。"""
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
    )


def format_docs(docs) -> str:
    """把检索到的文档块拼接为上下文字符串，标注来源。"""
    chunks = []
    for d in docs:
        source = d.metadata.get("source", "未知")
        chunks.append(f"【来源：{source}】\n{d.page_content}")
    return "\n\n".join(chunks)


def retrieve(question: str, k: int = None):
    """检索与问题最相关的文本块。"""
    if k is None:
        k = TOP_K
    retriever = get_retriever(k)
    return retriever.invoke(question)


def answer(question: str, history: Optional[list[BaseMessage]] = None, k: int = None):
    """非流式问答：返回 (答案文本, 来源文档列表)。"""
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    docs = retrieve(question, k)
    context = format_docs(docs)
    llm = get_llm()

    messages = [("system", SYSTEM_PROMPT.format(context=context))]
    if history:
        messages.append(MessagesPlaceholder(variable_name="history"))
    messages.append(("human", "{question}"))

    prompt = ChatPromptTemplate.from_messages(messages)
    chain = prompt | llm | StrOutputParser()
    ans = chain.invoke({"question": question, "history": history or []})
    return ans, docs


def answer_stream(question: str, history: Optional[list[BaseMessage]] = None, k: int = None):
    """流式问答：逐 token yield (chunk_text, source_docs)。
    来源文档在首个 chunk 一并返回（之后为 None）。"""
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

    docs = retrieve(question, k)
    context = format_docs(docs)
    llm = get_llm()

    messages = [("system", SYSTEM_PROMPT.format(context=context))]
    if history:
        messages.append(MessagesPlaceholder(variable_name="history"))
    messages.append(("human", "{question}"))

    prompt = ChatPromptTemplate.from_messages(messages)
    chain = prompt | llm | StrOutputParser()

    first = True
    for chunk in chain.stream({"question": question, "history": history or []}):
        yield chunk, (docs if first else None)
        first = False
