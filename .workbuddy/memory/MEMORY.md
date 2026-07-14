# 项目长期记忆 - 本地知识库智能问答系统（RAG）

## 项目概述
用户正在搭建"基于开源大模型的本地知识库智能问答系统"（RAG 系统），全部本地化运行，数据不出本机。
- 周期：2026.05 - 2026.07
- 核心：文档加载清洗 → 切分(512/overlap20%) → bge-m3 向量化 → Chroma 向量库 → Qwen(经 Ollama) 生成回答
- 前端：Streamlit Web UI（上传/对话/流式输出）
- 服务：FastAPI 封装问答接口（健康检查/日志）
- 用户 OS：Windows（Ollama 原生支持，CLI 建议用 WSL2）

## 技术栈
Python, LangChain, Chroma, Ollama+Qwen, bge-m3, Streamlit, FastAPI

## 约定
- 知识源文档放 `data/docs/`，向量库持久化到 `chroma_db/`
- 私有文档=源材料（非预写问答对），系统运行时实时检索+生成
- 示例测试文档：`data/docs/星河科技员工手册.md`（公司手册，含考勤/请假/差旅/报销/福利等，便于测试问答）

## 进展
- 2026-07-13：完成方案讲解（架构/环境/步骤/坑点），生成示例测试文档
