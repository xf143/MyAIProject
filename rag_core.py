import os
import chromadb
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("MY_API_KEY", "")
os.environ["OPENAI_BASE_URL"] = os.getenv("MY_BASE_URL", "")
MY_MODEL = os.getenv("MY_MODEL", "")

def load_rag():
    llm = ChatOpenAI(model=MY_MODEL, temperature=0)
    loader = TextLoader("knowledge.txt", encoding="utf-8")
    docs = loader.load()
    # 切分参数由 evaluate.py 的检索评测选出（12 题标准问答集）：
    #   chunk_size=50  -> hit@3 = 7/12 (58%)
    #   chunk_size=100 -> hit@3 = 9/12 (75%)
    #   chunk_size=200 -> hit@3 = 8/12 (67%)
    #   chunk_size=500 -> hit@3 = 10/12 (83%)  <- 采用
    # 注意：当前语料仅约 30 行，500 字切分后总共只有 5 个 chunk，
    # 召回率因此偏高；语料规模上去后需要重新跑评测再定参数。
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    splits = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    # 关闭 chromadb 的匿名遥测：默认会在建库时尝试出站联网，
    # 在弱网/离线环境下会把服务启动卡住（实测表现为 CPU 占用为 0 的长时间挂起）
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        client_settings=chromadb.config.Settings(anonymized_telemetry=False),
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_template("""根据以下上下文回答问题:
{context}
问题: {question}
""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

# 模块加载时初始化一次
rag_chain = load_rag()

def get_answer(question: str) -> str:
    response = rag_chain.invoke(question)
    return str(response.content)

from typing import AsyncIterator

async def stream_answer(question: str) -> AsyncIterator[str]:
    async for chunk in rag_chain.astream(question):
        yield str(chunk.content)
