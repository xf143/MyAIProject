import streamlit as st
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# 设置国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from dotenv import load_dotenv
from openai import OpenAI

# 1. 加载 .env 文件
load_dotenv()

# 2. 从环境变量中获取
# 加个空字符串 "" 作为保底默认值
MY_API_KEY = os.getenv("MY_API_KEY", "")
MY_BASE_URL = os.getenv("MY_BASE_URL", "")
MY_MODEL = os.getenv("MY_MODEL", "")
# 3. 塞给客户端
os.environ["OPENAI_API_KEY"] = MY_API_KEY
os.environ["OPENAI_BASE_URL"] = MY_BASE_URL

# --- 网页界面的标题 ---
st.title("🎓 我的第一个 RAG 知识库助手")
st.write("这是一个基于 LangChain 和本地知识库开发的问答系统。")

# 用缓存加载模型，防止每次问答都重新加载导致变慢
@st.cache_resource
def load_rag():
    llm = ChatOpenAI(model=MY_MODEL, temperature=0)
    # 读取本地文本
    loader = TextLoader("knowledge.txt", encoding="utf-8")
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=10)
    splits = text_splitter.split_documents(docs)

    # 向量化
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)

    # 检索器：k=3，在召回率与上下文噪声之间取平衡
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_template("""
    根据以下上下文回答问题：
    {context}
    问题：{question}
    """)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

# 加载 RAG 链
with st.spinner("正在加载本地向量数据库，请稍候..."):
    rag_chain = load_rag()

# --- 网页交互部分 ---
question = st.text_input("请输入你的问题：", "山东大学的位置在哪？")

if st.button("发送"):
    if question:
        with st.spinner("AI 正在思考中..."):
            response = rag_chain.invoke(question)
            st.success(f"**回答：** {response.content}")
