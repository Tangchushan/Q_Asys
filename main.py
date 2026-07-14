"""命令行快速测试：建库 → 提问 → 打印答案与来源。"""
from rag.loader import load_all
from rag.splitter import split_documents
from rag.vectorstore import add_documents, count
from rag.chain import answer


def build():
    """从 data/docs 全量构建知识库。"""
    docs = load_all()
    if not docs:
        print("⚠️ data/docs 目录下没有可加载的文档。")
        return 0
    chunks = split_documents(docs)
    add_documents(chunks)
    print(f"✅ 已入库 {len(chunks)} 个文本块（来自 {len(docs)} 个文档段）。")
    return len(chunks)


def main():
    print("=== 本地知识库问答系统（CLI 测试） ===")
    if count() == 0:
        build()

    print("\n输入问题进行问答，输入 q 退出。\n")
    history = []
    while True:
        q = input("🙋 你：").strip()
        if not q:
            continue
        if q.lower() in ("q", "quit", "exit"):
            print("再见！")
            break
        try:
            from langchain_core.messages import HumanMessage, AIMessage
            ans, docs = answer(q, history=history)
            print(f"\n🤖 答：{ans}")
            sources = list({d.metadata.get("source", "未知") for d in docs})
            print(f"📎 来源：{sources}\n")
            history.append(HumanMessage(content=q))
            history.append(AIMessage(content=ans))
        except Exception as e:
            print(f"\n⚠️ 出错：{e}\n请确认 Ollama 已启动并已拉取模型（ollama pull qwen2.5:7b bge-m3）。\n")


if __name__ == "__main__":
    main()
