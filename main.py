from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from schemas import QueryRequest, QueryResponse
from rag_core import get_answer

app = FastAPI()

@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    # rag_core 是同步阻塞的，放进线程池防卡死
    ans = await run_in_threadpool(get_answer, req.question)
    return QueryResponse(answer=ans)
