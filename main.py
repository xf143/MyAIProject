from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from schemas import QueryRequest, QueryResponse
from rag_core import get_answer
from fastapi.responses import StreamingResponse
from rag_core import get_answer, stream_answer
import json

app = FastAPI()

@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    # rag_core 是同步阻塞的，放进线程池防卡死
    ans = await run_in_threadpool(get_answer, req.question)
    return QueryResponse(answer=ans)

@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    async def event_generator():
        async for token in stream_answer(req.question):
            yield f"data: {json.dumps({'text': token}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(event_generator(), media_type="text/event-stream")
