from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool
import time

from .answer import ask_rag

app = FastAPI(title="RAG Assistant API")


class ChatRequest(BaseModel):
    question: str
    history: list | None = None  # [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    top_k: int = 5
    use_rerank: bool = False


class QueryResponse(BaseModel):
    answer: str
    verified: bool
    latency_ms: int
    citations: list
    rewritten_query: str | None = None
    timing: dict | None = None


@app.post("/query", response_model=QueryResponse)
async def query_rag(req: ChatRequest):
    start = time.time()
    try:
        # ask_rag 是同步阻塞的（检索/生成），放到线程池里跑，避免卡死整个事件循环
        ans, results, info = await run_in_threadpool(
            ask_rag,
            query=req.question,
            top_k=req.top_k,
            use_rerank=req.use_rerank,
            history=req.history or [],
        )
        citations = [{"chunk_id": r["chunk_id"], "source": r["source"]} for r in results]
        latency = int((time.time() - start) * 1000)
        return QueryResponse(
            answer=ans,
            verified=info.get("verified", False),
            latency_ms=latency,
            citations=citations,
            rewritten_query=info.get("rewritten_query", req.question),
            timing=info.get("timing"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": True}
