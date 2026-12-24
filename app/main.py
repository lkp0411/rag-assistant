from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import time

from .answer import ask_rag

app = FastAPI(title="RAG Assistant API")


class ChatRequest(BaseModel):
    question: str
    history: list = []  # [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    top_k: int = 5
    use_rerank: bool = False


class QueryResponse(BaseModel):
    answer: str
    verified: bool
    latency_ms: int
    citations: list
    rewritten_query: str = None
    timing: dict = None


@app.post("/query", response_model=QueryResponse)
async def query_rag(req: ChatRequest):
    start = time.time()
    try:
        ans, results, info = ask_rag(
            query=req.question,
            top_k=req.top_k,
            use_rerank=req.use_rerank,
            history=req.history,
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
