# 基于 LangChain 与 FastAPI 的 RAG 知识库问答 API 服务

本项目实现了一个基于检索增强生成（RAG）的本地知识库问答系统，并提供标准的 RESTful API 接口。系统从本地 TXT 文档中检索相关内容，结合大模型能力生成回答，支持同步问答与 SSE 流式输出，有效缓解了大模型的“幻觉”问题。

## 🛠️ 技术栈

- 编程语言: Python 3.12
- 后端框架: FastAPI, Uvicorn, Pydantic
- 大模型框架: LangChain
- 向量数据库: ChromaDB
- 文本嵌入模型: HuggingFace Embeddings (all-MiniLM-L6-v2)
- 大模型 API: 第三方 DeepSeek 兼容接口
- 前端交互 (旧版): Streamlit

## 🚀 核心功能

1. 文档解析与向量化: 本地 TXT 文档加载、递归切分（Text Splitter），使用本地模型进行 Embedding 向量化存入 Chroma 数据库。
2. 检索增强生成 (RAG): 基于相似度检索出的上下文，结合云端大模型进行精准的问答生成。
3. API 化重构: 剥离原有 Streamlit UI 代码，使用 FastAPI 提供标准接口，Pydantic 进行请求/响应校验。
4. SSE 流式输出: 基于 StreamingResponse 实现 Server-Sent Events，实现打字机式的流式返回，显著降低首字延迟。
5. 异步防阻塞: 针对 LangChain 同步链调用，使用 run_in_threadpool 放入线程池处理，避免阻塞 FastAPI 事件循环。
6. 环境安全: 使用 python-dotenv 隐藏敏感配置，防止 API Key 泄露。

## 📁 项目文件结构

├── main.py          # FastAPI 路由与接口定义
├── schemas.py       # Pydantic 请求/响应数据模型
├── rag_core.py      # RAG 核心逻辑（剥离 UI，含普通调用与流式生成器）
├── app.py           # 旧版 Streamlit 交互界面（保留备查）
├── test_api.py      # API 连通性测试（验证第三方大模型通道）
├── test_rag.py      # 命令行版 RAG 测试（验证切分、检索与生成完整链路）
├── knowledge.txt    # 本地知识库文档
├── README.md
└── .env             # 环境变量（需自行配置）

## 💻 本地运行指南

1. 安装所需依赖包
pip install fastapi uvicorn openai langchain langchain-community langchain-chroma chromadb sentence-transformers langchain-openai python-dotenv

2. 配置环境变量
在项目根目录下创建 .env 文件并填入配置：
MY_API_KEY=你的_API_KEY
MY_BASE_URL=你的_BASE_URL
MY_MODEL=你的_模型名称

3. 启动 API 服务
uvicorn main:app --reload
启动后，访问 <http://127.0.0.1:8000/docs> 即可在 Swagger UI 中进行接口测试。

- POST /query: 普通同步问答接口
- POST /query/stream: SSE 流式问答接口

## 🕳️ 踩坑与排雷记录

- 检索召回失败: 初期切分粒度过细，且检索参数 k=1，导致大模型无法获取足够上下文而拒答。通过调整 chunk_size，并将检索参数 k 改为 3，成功解决上下文缺失问题。
- 环境依赖冲突: 在安装 LangChain 和 Chroma 时，底层 protobuf 版本与 googleapis 发生冲突导致运行报错。通过强制重装指定版本 pip install protobuf==6.33.5 --force-reinstall --no-deps 成功解决依赖地狱。
- 网络下载超时: 下载 HuggingFace 向量模型时国内网络超时，通过在代码中配置环境变量 HF_ENDPOINT="<https://hf-mirror.com>" 走国内镜像源成功解决。
- API 调用限制: 大模型 API 限制调用次数，通过配置环境变量 OPENAI_API_KEY 和 OPENAI_BASE_URL，使用第三方兼容接口 DeepSeek 成功绕过限制。
- 同步阻塞问题: 重构为 FastAPI 后，由于原 RAG 逻辑为同步执行，直接放在 async def 路由中会卡死事件循环。引入 fastapi.concurrency.run_in_threadpool 进行异步改造解决。
