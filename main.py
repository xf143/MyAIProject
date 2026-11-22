"""FastAPI 应用层：对外提供 RAG 知识库问答接口。

两个问答端点共用 rag_core 里的同一条检索链路：
- POST /query        同步问答，等大模型全部生成完一次性返回
- POST /query/stream SSE 流式问答，边生成边逐帧推送

流式接口之所以能复用同步接口的全部逻辑，是因为 LangChain 的同一条管道
既支持 invoke()（一次性）也支持 astream()（逐块），差别只在出口。
"""

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse

from rag_core import get_answer, stream_answer
from schemas import QueryRequest, QueryResponse

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="RAG 知识库问答 API",
    description=(
        "基于 LangChain + Chroma 的检索增强生成后端服务："
        "从本地知识库检索与问题最相关的资料，交给大模型基于资料生成答案，"
        "支持同步问答与基于 SSE 的流式输出。"
    ),
    version="0.1.0",
)


@app.get("/", tags=["RAG"], summary="服务信息与接口索引")
async def root():
    """根路径：给访问者一个入口指引，避免打开根路径只看到 404。"""
    return {
        "service": "RAG 知识库问答 API",
        "description": "基于 LangChain + Chroma 的检索增强生成后端服务",
        "endpoints": {
            "POST /query": "同步问答接口",
            "POST /query/stream": "SSE 流式问答接口",
            "GET /demo": "浏览器端流式演示页面",
            "GET /docs": "Swagger UI 接口文档",
            "GET /redoc": "ReDoc 接口文档",
        },
    }


@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["RAG"],
    summary="同步问答接口",
    description="检索知识库中与问题最相关的 3 段资料，交给大模型生成答案后一次性返回。",
)
async def query(req: QueryRequest):
    # rag_core 是同步阻塞的，放进线程池防卡死
    ans = await run_in_threadpool(get_answer, req.question)
    return QueryResponse(answer=ans)


@app.post(
    "/query/stream",
    tags=["RAG"],
    summary="SSE 流式问答接口",
    description=(
        "检索链路与同步接口完全相同，区别只在出口：逐帧推送 "
        '`data: {"text": ...}`，以 `data: [DONE]` 结束。'
    ),
)
async def query_stream(req: QueryRequest):
    async def event_generator():
        async for token in stream_answer(req.question):
            yield f"data: {json.dumps({'text': token}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get(
    "/demo",
    tags=["RAG"],
    summary="浏览器端流式演示页面",
    description=(
        "一个最小前端：用 fetch + ReadableStream 消费 SSE 帧，展示逐字输出效果。"
        "Swagger UI 会对 text/event-stream 做缓冲，无法呈现增量效果，所以单独提供这个页面。"
    ),
)
async def demo():
    return FileResponse(STATIC_DIR / "demo.html")
