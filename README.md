基于 LangChain 的本地知识库 RAG 问答系统 (Web版)

技术栈：Python, LangChain, ChromaDB, HuggingFace Embeddings, LLM API, Streamlit

项目描述：实现了本地 TXT 文档的加载、切分与向量化，存入 Chroma 向量数据库。结合云端大模型进行检索增强生成（RAG），有效避免了模型幻觉。最终通过 Streamlit 构建了可视化 Web 交互界面。

踩坑与优化：

初期因切分粒度与检索参数 k=1 导致召回失败，调整 k=3 成功解决上下文缺失。
解决了多依赖包（protobuf）之间的版本冲突，保证环境稳定运行。
