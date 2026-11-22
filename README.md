# 基于 LangChain 与 FastAPI 的 RAG 知识库问答 API 服务

本项目实现了一个基于检索增强生成（RAG）的本地知识库问答系统，并提供标准的 RESTful API 接口。系统从本地 TXT 文档中检索相关内容，结合大模型能力生成回答，支持同步问答与 SSE 流式输出，有效缓解了大模型的“幻觉”问题。

除功能实现外，项目还包含一套**可复现的检索质量评测**和**响应延迟实测脚本**，用数据而不是直觉决定切分参数，也用来验证流式输出到底带来了多少收益。

## 🛠️ 技术栈

- 编程语言: Python 3.12
- 后端框架: FastAPI, Uvicorn, Pydantic v2
- 大模型框架: LangChain
- 向量数据库: ChromaDB
- 文本嵌入模型: HuggingFace Embeddings (all-MiniLM-L6-v2，384 维)
- 大模型 API: OpenAI 兼容协议（本次实测使用上海人工智能实验室「书生·浦语」discovery API 的 DeepSeek 系列模型）；换成 DeepSeek / OpenAI / 本地 vLLM 等任意兼容服务只需改 `.env` 三个变量，不改代码
- 前端交互 (旧版): Streamlit

## 🚀 核心功能

1. **文档解析与向量化**: 本地 TXT 文档加载、递归切分（Text Splitter），使用本地模型进行 Embedding 向量化存入 Chroma 数据库。
2. **检索增强生成 (RAG)**: 基于相似度检索出的上下文，结合云端大模型进行精准的问答生成。
3. **API 化重构**: 剥离原有 Streamlit UI 代码，使用 FastAPI 提供标准接口，Pydantic 进行请求/响应校验。
4. **SSE 流式输出**: 基于 StreamingResponse 实现 Server-Sent Events，实现打字机式的流式返回，显著降低用户看到首字的等待时间。
5. **异步防阻塞**: 针对 LangChain 同步链调用，使用 `run_in_threadpool` 放入线程池处理，避免阻塞 FastAPI 事件循环。
6. **检索质量评测**: 12 题标准问答集 + 对比实验，量化 `chunk_size` 与 `top-k` 对召回率的影响，切分参数由评测结果选出而非凭感觉。
7. **接口回归测试**: 基于 pytest + FastAPI TestClient，桩替换 LLM 与嵌入模型，零成本秒级完成，覆盖两个接口的成功路径与参数校验路径。
8. **浏览器端演示页**: `/demo` 用 `fetch` + `ReadableStream` 消费 SSE 帧并逐帧渲染，同时实时显示首字延迟与总耗时。
9. **环境安全**: 使用 python-dotenv 隐藏敏感配置，防止 API Key 泄露；提供 `.env.example` 模板并锁定依赖版本。

## 📁 项目文件结构

```text
├── main.py              # FastAPI 路由与接口定义（/、/query、/query/stream、/demo）
├── schemas.py           # Pydantic 请求/响应数据模型（含输入长度校验）
├── rag_core.py          # RAG 核心逻辑（剥离 UI，含普通调用与流式生成器）
├── static/demo.html     # 浏览器端流式演示页（fetch + ReadableStream 消费 SSE）
├── evaluate.py          # 检索质量评测脚本（只跑检索链路，零 API 成本）
├── eval_questions.json  # 12 题标准问答集（含 gold_key 标注）
├── bench_latency.py     # 响应延迟实测脚本（同步 vs 流式，真实调用）
├── knowledge.txt        # 本地知识库文档（约 30 行）
├── tests/               # pytest 接口回归测试（桩替换，秒级完成）
├── app.py               # 旧版 Streamlit 交互界面（保留备查）
├── notes/               # 学习期脚本（API 调用练习、RAG 流程练习）
├── requirements.txt     # 锁定版本的依赖清单
├── .env.example         # 环境变量模板（不含真实密钥）
├── README.md
└── .env                 # 环境变量（已被 .gitignore 忽略）
```

## 💻 本地运行指南

1. 安装依赖
```bash
pip install -r requirements.txt
```

2. 配置环境变量
```bash
cp .env.example .env     # 然后填入 MY_API_KEY / MY_BASE_URL / MY_MODEL
```

3. 启动 API 服务
```bash
uvicorn main:app --reload
```

启动后可用：

| 地址 | 用途 |
|---|---|
| <http://127.0.0.1:8000/> | 服务信息与接口索引 |
| <http://127.0.0.1:8000/demo> | **浏览器端演示页（流式打字机 + 同步/流式对比 + 实时首字延迟）** |
| <http://127.0.0.1:8000/docs> | Swagger UI 接口文档 |
| <http://127.0.0.1:8000/redoc> | ReDoc 接口文档 |

**`/demo` 演示页**：页面顶部有「流式 / 同步」切换开关，同一个问题可以当场对比——
选「同步」界面会空白约 45 秒后整段出现，选「流式」约 6 秒开始逐字输出，
底部实时显示首字延迟、总耗时与已收帧数。

接口清单：

- `POST /query`: 普通同步问答接口
- `POST /query/stream`: SSE 流式问答接口

> 💡 **Swagger UI 会对 `text/event-stream` 做缓冲**，在 `/docs` 里点流式接口只能看到一次性返回的全部帧，
> **看不到逐字效果**。要演示打字机请用 `/demo`——它用 `fetch` + `ReadableStream` 消费 SSE 帧并逐帧渲染。

4. 可选：跑评测、测试与性能实测
```bash
pytest -q               # 接口回归测试，桩替换，零成本秒级完成
python evaluate.py      # 检索质量评测，不消耗 API 额度
python bench_latency.py # 延迟实测，会真实调用大模型（每次 4 次调用）
```

> 测试与评测分层的思路：`pytest` 用桩替换 LLM 和嵌入模型，因此**快、稳定、离线、免费**，只验证接口契约；真实链路的召回质量和响应延迟则由 `evaluate.py` / `bench_latency.py` 两个独立脚本量化。两者互相补充，覆盖了不同层面的风险。

---

## 📊 检索质量评测

评测集：`eval_questions.json`，12 道题，每题标注了答案应命中的关键词（`gold_key`）。
判定规则：检索结果前 k 个片段中任一片段包含该关键词即算命中（这是**偏宽松**的标准，真实命中率只会更低）。

```bash
python evaluate.py
```

| chunk_size | chunk_overlap | chunk 数 | hit@1 | hit@3 | hit@5 |
|---|---|---|---|---|---|
| 50 | 10 | 49 | 4/12 | 7/12 | 9/12 |
| 100 | 20 | 26 | 6/12 | 9/12 | 10/12 |
| 200 | 40 | 11 | 5/12 | 8/12 | 9/12 |
| **500** | **100** | **5** | 5/12 | **10/12** | **12/12** |

**结论**：最终采用 `chunk_size=500 / chunk_overlap=100 / top-k=3`，命中率从原配置的 58% 提升到 83%。

> ⚠️ **这个结论的适用边界**：当前语料只有约 30 行，500 字切分后总共只剩 5 个 chunk，召回率因此偏高——本质上接近于「把全文都塞进上下文」。语料规模上去后必须重跑评测再定参数，不能直接外推。这也是评测脚本保留在仓库里的原因：参数是要持续复验的，不是调一次就一劳永逸。

---

## ⏱️ 响应延迟实测

```bash
python bench_latency.py
```

| 场景 | 答案字数 | sync_total（完整返回） | ttft（流式首字） | 用户等待缩短 |
|---|---|---|---|---|
| 短回答（事实问答） | 99 | 1.82s | 1.13s | 0.70s |
| 长回答（要求展开说明） | 2636 | 45.35s | **6.12s** | **39.23s** |

**结论**：流式输出不改变模型生成内容的总耗时，它降低的是「用户看到第一个字」的等待时间，**收益与答案长度强相关**：

- 长回答场景：用户等待从 45.35s 降到 6.12s，**缩短 86%**
- 短回答场景：只缩短 0.70s，几乎感知不到

也就是说，「用了 SSE 所以体验更好」是个需要条件的说法——**答案越长、模型越慢，收益越明显**。短问答场景下流式基本是白做。

**冷启动耗时：约 27s**（多次实测 27-39s），构成拆解：

| 阶段 | 耗时 | 说明 |
|---|---|---|
| HuggingFace Hub 联网校验 | ~9s | 模型已缓存后仍会联网检查版本；设 `HF_HUB_OFFLINE=1` 可省掉 |
| sentence-transformers 模型加载 | ~15s | torch 载入 103 组权重 + 预热推理 |
| 切分 + 向量化 + 建库 | ~2s | 当前语料仅 5 个 chunk |

这三块都是「本地模型 + 内存向量库」的固有成本。生产上的解法是持久化向量库 + 预热加载，或直接把嵌入服务独立部署。

---

## 🕳️ 踩坑与排雷记录

- **检索召回失败**: 初期切分粒度过细（chunk_size=50），且检索参数 k=1，导致大模型无法获取足够上下文而拒答。先把 k 改为 3 解决，后来用 `evaluate.py` 量化对比后进一步把 chunk_size 调到 500，命中率从 58% 提升到 83%。
- **环境依赖冲突**: 在安装 LangChain 和 Chroma 时，底层 protobuf 版本与 googleapis 发生冲突导致运行报错。通过强制重装指定版本 `pip install protobuf==6.33.5 --force-reinstall --no-deps` 成功解决依赖地狱。
- **网络下载超时**: 下载 HuggingFace 向量模型时国内网络超时，通过在代码中配置环境变量 `HF_ENDPOINT="https://hf-mirror.com"` 走国内镜像源成功解决。
- **API 调用限制**: 大模型 API 有调用次数与模型下线两种限制。通过配置 `OPENAI_API_KEY` 和 `OPENAI_BASE_URL` 使用 OpenAI 兼容协议的第三方服务接入。
- **同步阻塞问题**: 重构为 FastAPI 后，由于原 RAG 逻辑为同步执行，直接放在 `async def` 路由中会卡死事件循环。引入 `fastapi.concurrency.run_in_threadpool` 进行异步改造解决。
- **模型被平台下线（2026-11-13）**: 原来配置的 `deepseek-v4-pro-0813` 被服务商下线，接口直接返回 `404 model_disabled`，服务完全不可用。已切换到平台推荐的 `deepseek-v4.1-flash-1017`。**教训：外部模型服务随时可能下线，模型名必须走配置项、绝不硬编码在代码里**；另外 `.env` 里的模型名过期时，报错信息里其实直接给了建议型号。
- **chromadb 匿名遥测导致启动卡死**: `Chroma.from_documents` 默认会在建库时尝试出站联网，在弱网/离线环境下服务启动会长时间挂起（表现为进程 CPU 占用为 0、连接停在 SYN_SENT）。通过 `client_settings=chromadb.config.Settings(anonymized_telemetry=False)` 关闭。
- **pytest 误收集学习脚本**: 早期的 `test_api.py` / `test_rag.py` 是学习期脚本，调用写在模块顶层。pytest 默认收集 `test_*.py`，导入它们时会真实下载模型并发起付费 API 请求，最后还以 exit code 5（no tests collected）报错。已把这两个脚本迁到 `notes/` 并重命名，pytest 不再误伤。
- **chromadb 同进程集合累积**: `chromadb` 底层用的是 `SharedSystemClient`，同一进程内多次 `from_documents` 会复用同一个内存库，而默认集合名固定是 `langchain`，导致文档被**累加**进去、评测结果被污染。评测脚本为每组配置指定独立 `collection_name` 隔离。

---

## ⚠️ 已知局限与后续计划

这一节是刻意写的——列出自己知道但还没解决的问题，比假装没有更有说服力。

- **语料规模太小**: 仅约 30 行，评测结论与语料规模强相关，需扩到真实规模的文档后重测。
- **嵌入模型是英文导向的**: `all-MiniLM-L6-v2` 主要针对英文训练，中文语义检索效果打折。换成 `paraphrase-multilingual-MiniLM` 或 `BAAI/bge-small-zh` 是明确的改进方向。
- **向量库为内存态**: `persist_directory` 默认为 `None`，每次启动重建索引；持久化后冷启动可大幅缩短。
- **评测判定偏乐观**: 命中判定是「关键词包含」，没有做语义级判定，也没有区分「召回正确」和「生成正确」。
- **尚未面向公网加固**: 没有鉴权、限流、调用超时与重试、请求日志。部署到公网前必须补上。
- **模型选择未做效果对比**: 目前只验证了一个模型，没有在不同模型之间做答案质量与延迟的横向对比。

## 📝 学习期脚本

`notes/` 下是我在学习大模型 API 调用和 RAG 全链路时的练习脚本，与本服务没有代码依赖关系，保留是为了记录学习轨迹。详见 [`notes/README.md`](notes/README.md)。
