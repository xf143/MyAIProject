# 基于 LangChain 的本地知识库 RAG 问答系统 (Web版)

本项目实现了一个基于检索增强生成（RAG）的本地知识库问答系统。用户可以通过 Web 界面输入问题，系统会从本地 TXT 文档中检索相关内容，并结合大模型能力生成准确回答，有效缓解了大模型的“幻觉”问题。

## 🛠️ 技术栈

- **编程语言**: Python 3.12
- **大模型框架**: LangChain
- **向量数据库**: ChromaDB
- **文本嵌入模型**: HuggingFace Embeddings (`all-MiniLM-L6-v2`)
- **大模型 API**: 第三方 DeepSeek 兼容接口
- **Web 框架**: Streamlit

## 🚀 核心功能

1. **文档解析与向量化**: 实现了本地 TXT 文档的加载、递归切分（Text Splitter），并使用本地模型进行 Embedding 向量化存入 Chroma 数据库。
2. **检索增强生成 (RAG)**: 基于相似度检索出的上下文，结合云端大模型进行精准的问答生成。
3. **可视化交互界面**: 使用 Streamlit 构建了直观的 Web 对话界面。
4. **环境安全**: 使用 `python-dotenv` 隐藏敏感配置，防止 API Key 泄露至代码库。

## 📁 项目文件结构

为了展示完整的开发验证过程，项目包含了三个主要脚本：

- `test_api.py`：最基础的 API 连通性测试脚本，用于验证第三方大模型通道是否正常。
- `test_rag.py`：命令行版本的 RAG 核心逻辑测试，用于验证文本切分、向量化检索与大模型生成的完整链路。
- `app.py`：最终的 Web 封装版，基于 Streamlit 实现了可交互的可视化界面。

## 💻 本地运行指南

**1. 安装所需依赖包**
请在终端中执行以下命令（确保已激活对应的 Python 环境）：

```bash
pip install openai langchain langchain-community langchain-chroma chromadb sentence-transformers langchain-openai streamlit python-dotenv
```

**2. 配置环境变量**
在项目根目录下创建一个名为 `.env` 的文件，填入你的真实配置信息（注意不要加引号和空格）：

```env
MY_API_KEY=你的_API_KEY
MY_BASE_URL=你的_BASE_URL
MY_MODEL=你的_模型名称(如 deepseek-v4-pro-0813)
```

**3. 启动 Web 服务**
在终端中运行以下命令，浏览器将自动打开页面：

```bash
streamlit run app.py
```

## 🕳️ 踩坑与排雷记录（工程优化过程）

- **检索召回失败**: 初期切分粒度过细，且检索参数 `k=1`，导致大模型无法获取足够上下文而拒答。通过调整 `chunk_size`，并将检索参数 `k` 改为 3，成功解决上下文缺失问题。
- **环境依赖冲突**: 在安装 Streamlit 和 LangChain 时，底层 `protobuf` 版本与 `googleapis` 发生冲突导致运行报错。通过强制重装指定版本 `pip install protobuf==6.33.5 --force-reinstall --no-deps` 成功解决依赖地狱。
- **网络下载超时**: 下载 HuggingFace 向量模型时国内网络超时，通过在代码中配置环境变量 `HF_ENDPOINT="https://hf-mirror.com"` 走国内镜像源成功解决。
- **大模型 API 限制**: 大模型 API 限制调用次数，通过在代码中配置环境变量 `OPENAI_API_KEY` 和 `OPENAI_BASE_URL`，使用第三方兼容接口 DeepSeek 成功绕过限制。

## 📝 项目结构

```bash
├── app.py
├── README.md
├── knowledge.txt
├── test_api.py
└── test_rag.py
```

## 📝 注意事项

- 请确保在使用前已正确配置 `.env` 文件中的 API Key 和模型名称。
- 本项目仅供学习和研究使用，请勿用于商业目的。
