"""检索质量评测：只跑「切分 → 向量化 → 检索」链路，不调用大模型，因此零 API 成本。

用法（在项目根目录执行）：
    python evaluate.py

输出：
    - chunk_size / chunk 数 / hit@1 / hit@3 / hit@5 的对比表
    - 未命中题目清单（用于定位是切分问题还是嵌入模型问题）

命中判定：检索结果的前 k 个片段中，任一片段包含题目标注的 gold_key 关键词即算命中。
这是最宽松的判定标准，真实命中率只会比它更低，所以表里的数字是乐观估计。

两个实现细节（都是踩过的坑）：
1. 嵌入模型实例全局复用一次。各组配置必须用**同一个模型实例**，
   否则向量空间不一致，跨配置的命中率不可比；同时也省掉每组重复初始化模型的十几秒。
2. 每组配置使用**独立的 collection_name**。chromadb 底层用的是 SharedSystemClient，
   同一进程内多次建库会复用同一个内存库，默认集合名固定是 "langchain"，
   直接 from_documents 会把上一组的文档**累加**进去，导致结果被污染。
"""

import json
import os

# 国内直连 huggingface.co 会超时，先切镜像（与 rag_core.py 保持一致）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def _model_is_cached() -> bool:
    """模型已经在本地缓存时，跳过 hub 的联网元数据校验（约省 9 秒）。"""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        marker = os.path.join(
            HF_HUB_CACHE, "models--sentence-transformers--all-MiniLM-L6-v2"
        )
        return os.path.isdir(marker)
    except Exception:
        return False


if _model_is_cached():
    os.environ["HF_HUB_OFFLINE"] = "1"

import chromadb
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# 路径基于脚本所在目录解析，从任何工作目录执行都能跑
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWLEDGE_PATH = os.path.join(BASE_DIR, "knowledge.txt")
QUESTIONS_PATH = os.path.join(BASE_DIR, "eval_questions.json")

CHUNK_SIZES = [50, 100, 200, 500]
TOP_KS = [1, 3, 5]
MAX_K = max(TOP_KS)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# 嵌入模型实例全局复用一次
_embeddings = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return _embeddings


def load_questions():
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        return json.load(f)


def build_vectorstore(chunk_size: int, chunk_overlap: int):
    loader = TextLoader(KNOWLEDGE_PATH, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    splits = splitter.split_documents(docs)
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=get_embeddings(),
        collection_name=f"eval_chunk_{chunk_size}",  # 隔离各组配置，避免集合累积
        client_settings=chromadb.config.Settings(anonymized_telemetry=False),
    )
    return vectorstore, len(splits)


def evaluate_config(chunk_size: int, questions: list) -> dict:
    chunk_overlap = max(1, chunk_size // 5)
    vectorstore, n_chunks = build_vectorstore(chunk_size, chunk_overlap)
    retriever = vectorstore.as_retriever(search_kwargs={"k": MAX_K})

    hits = {k: 0 for k in TOP_KS}
    missed = []

    for q in questions:
        retrieved = retriever.invoke(q["question"])
        texts = [d.page_content for d in retrieved]
        for k in TOP_KS:
            if any(q["gold_key"] in t for t in texts[:k]):
                hits[k] += 1
        if not any(q["gold_key"] in t for t in texts[:MAX_K]):
            missed.append(q)

    total = len(questions)
    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "n_chunks": n_chunks,
        "hits": hits,
        "total": total,
        "missed": missed,
    }


def main():
    questions = load_questions()
    print(f"评测集：{len(questions)} 道题 | 嵌入模型：{EMBEDDING_MODEL}")
    print(f"chunk_size 取值：{CHUNK_SIZES} | 统计的 top-k：{TOP_KS}\n")

    results = []
    for cs in CHUNK_SIZES:
        r = evaluate_config(cs, questions)
        results.append(r)
        h = r["hits"]
        print(f"  chunk_size={cs:<4} overlap={r['chunk_overlap']:<3} "
              f"chunks={r['n_chunks']:<3} "
              f"hit@1={h[1]:>2}/{r['total']} "
              f"hit@3={h[3]:>2}/{r['total']} "
              f"hit@5={h[5]:>2}/{r['total']}")

    best = max(results, key=lambda r: (r["hits"][3], r["hits"][5]))
    print("\n=== 结果表（Markdown，可直接贴进 README）===")
    print("| chunk_size | chunk_overlap | chunk 数 | hit@1 | hit@3 | hit@5 |")
    print("|---|---|---|---|---|---|")
    for r in results:
        h = r["hits"]
        print(f"| {r['chunk_size']} | {r['chunk_overlap']} | {r['n_chunks']} | "
              f"{h[1]}/{r['total']} | {h[3]}/{r['total']} | {h[5]}/{r['total']} |")

    print(f"\n最佳配置：chunk_size={best['chunk_size']}, "
          f"overlap={best['chunk_overlap']}, hit@3={best['hits'][3]}/{best['total']}")

    if best["missed"]:
        print("\n=== 未命中题目（top-5 内没找到 gold_key）===")
        for q in best["missed"]:
            print(f"  [{q['category']}] {q['question']}  (gold: {q['gold_key']})")
    else:
        print("\n全部题目命中。")


if __name__ == "__main__":
    main()
