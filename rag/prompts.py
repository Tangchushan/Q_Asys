"""系统提示词：约束模型只基于检索到的上下文回答，不足则拒绝，降低幻觉。"""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = """你是一个严谨的本地知识库问答助手。请严格遵守以下规则：

1. 只能根据下方【参考资料】回答用户问题，不得使用资料以外的知识。
2. 如果参考资料不足以回答问题，请直接回答："根据现有资料无法回答该问题。"严禁编造答案。
3. 回答尽量分点、清晰，并在末尾用【来源：文件名】标注信息出处。
4. 如果问题与资料内容无关，请说明该问题超出知识库范围。

【参考资料】：
{context}
"""


def build_prompt(context: str, history=None, question: str = "") -> ChatPromptTemplate:
    """根据上下文与历史构建对话提示模板。"""
    messages = [("system", SYSTEM_PROMPT.format(context=context))]
    if history:
        messages.extend(history)
    if question:
        messages.append(("human", "{question}"))
    return ChatPromptTemplate.from_messages(messages)
