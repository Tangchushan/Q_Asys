# 本地知识库智能问答系统（RAG）

基于开源大模型的本地知识库智能问答系统，全部本地运行，数据不出本机。

## 功能特性
- 文档处理：支持 TXT / Markdown / PDF，自动加载清洗、按 512 字切块
- 向量检索：bge-m3 嵌入 + Chroma 本地向量库，毫秒级语义检索
- 智能问答：Qwen（经 Ollama）基于检索上下文生成答案，约束只答资料内问题，降低幻觉
- 交互界面：Streamlit Web UI，支持文档上传、动态入库、流式输出、多轮对话
- API 服务：FastAPI 封装问答/上传/健康检查接口，含日志

## 技术栈
Python · LangChain · Chroma · Ollama(Qwen) · bge-m3 · Streamlit · FastAPI

## 目录结构
```
.
├── config.py              # 全局配置（模型/路径/切分/检索参数）
├── main.py                # 命令行测试入口
├── app.py                 # Streamlit Web 界面
├── api.py                 # FastAPI 服务
├── requirements.txt       # 依赖
├── .env.example           # 环境变量示例
├── rag/                   # RAG 核心模块
│   ├── loader.py          # 文档加载与清洗
│   ├── splitter.py        # 文本切分
│   ├── embeddings.py      # 嵌入模型(bge-m3)
│   ├── vectorstore.py     # Chroma 向量库
│   ├── retriever.py       # 检索器
│   ├── prompts.py         # 系统提示词
│   └── chain.py           # RAG 链组装
├── data/docs/             # 知识源文档目录
└── chroma_db/             # 向量库持久化目录（自动生成）
```

## 环境准备

### 1. 安装 Ollama 并拉取模型
去 https://ollama.com/download 下载 Windows 版安装并启动，然后：
```powershell
ollama pull qwen2.5:7b    # 问答大模型
ollama pull bge-m3        # 嵌入模型
```
> 内存 < 16GB 可改用 `qwen2.5:3b`（在 `.env` 中改 `LLM_MODEL`）。

### 2. 创建虚拟环境并安装依赖
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. 配置环境变量（可选）
```bash
copy .env.example .env
# 按需修改 .env 中的模型名、参数
```

## 使用方式

### 方式一：Web 界面（推荐）
```bash
streamlit run app.py
```
浏览器打开后：
1. 侧边栏上传文档 → 点「处理并入库」
2. 主区输入问题，享受流式回答

### 方式二：命令行测试
```bash
python main.py
```
首次运行会自动从 `data/docs` 建库，之后进入问答循环。

### 方式三：API 服务
```bash
uvicorn api:app --reload
# 或: python api.py
```
接口：
- `GET  /health` 健康检查
- `POST /chat` 问答（body: `{"question":"..."}`）
- `POST /upload` 上传文档入库
- `GET  /documents` 查看已入库文档
- `DELETE /documents` 清空知识库
- `POST /rebuild` 从 data/docs 全量重建

API 调用示例：
```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d "{\"question\":\"出差住宿报销标准是多少？\"}"
```

## 测试文档
`data/docs/星河科技员工手册.md` 为内置示例，可用它快速验证问答效果，例如问：
- 出差住宿报销标准是多少？
- 金额超过 2 万元的报销谁来审批？
- 员工每年有多少天年假？

## 常见问题
- **回答报错/连接失败**：确认 Ollama 已启动（任务栏有图标），且已 pull 对应模型。
- **中文 PDF 乱码**：扫描版 PDF 无文字层，需先做 OCR；文本版 PDF 用 pypdf 即可。
- **入库很慢**：首次嵌入需加载模型，后续会更快；低配机器可换 `bge-small-zh`。
- **Chroma 占用冲突**：不要同时让 Streamlit 和 FastAPI 操作同一个 chroma_db。
