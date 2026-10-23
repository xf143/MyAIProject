import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# ========== 替换成你的信息 ==========
MY_API_KEY = "sk-30f237a8abd1e161dcc07c4c6585c543e2720999a58c094acc8d571188cd11aa"
MY_BASE_URL = "https://discovery-api.intern-ai.org.cn/v1"
MY_MODEL = "deepseek-v4-pro-0813"
# ====================================

os.environ["OPENAI_API_KEY"] = MY_API_KEY
os.environ["OPENAI_BASE_URL"] = MY_BASE_URL
llm = ChatOpenAI(model=MY_MODEL, temperature=0)


# 1. 加载并切分文档
loader = TextLoader("knowledge.txt", encoding="utf-8")
docs = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=50, chunk_overlap=10)
splits = text_splitter.split_documents(docs)

# 2. 向量化并存入数据库
print("正在下载向量模型并构建数据库，第一次运行会比较慢，请稍候...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)

# 3. 构建检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 4. 组装 RAG 流程
prompt = ChatPromptTemplate.from_template("""
根据以下上下文回答问题：
{context}

问题：{question}
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# 5. 提问测试
question = "山东大学的位置在哪？"
print(f"\n提问: {question}")
response = rag_chain.invoke(question)
print(f"回答: {response.content}")
