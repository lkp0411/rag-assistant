from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import time

# 导入你的核心 ask_rag
from .answer import ask_rag, tok, model
from .rewrite import rewrite_query

app = FastAPI(title="RAG Assistant API")

# 改写数据结构，支持历史记录
class ChatRequest(BaseModel):
    question: str
    history: list = [] # 形如 [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    top_k: int = 5

class QueryResponse(BaseModel):
    answer: str
    verified: bool
    latency_ms: int
    citations: list
    rewritten_query: str = None # 返回改写后的问题，方便调试

@app.post("/query",response_model=QueryResponse)
#如果有人走到 /query 这个窗口，并且用 POST 的方式递进来一张纸条，你就执行下面这个函数来接待他
async def query_rag(req:ChatRequest):
    start = time.time()
    try:
        # 1. 查询改写
        rewritten = req.question
        if req.history:
            rewritten = rewrite_query(req.history,req.question,tok,model)
        
        # 2. 走 RAG 核心逻辑
        ans,results,info = ask_rag(rewritten,top_k=req.top_k)

        # 检索到的资料，提取出关键信息，打包成列表
        citations = [{"chunk_id":r["chunk_id"],"source":r["source"]} for r in results]

        latency = int((time.time() - start) * 1000)

        return QueryResponse(
            answer = ans,
            verified=info.get("verified",False),
            latency_ms=latency,
            citations=citations,
            rewritten_query=rewritten # 把改写后的问题也返回去
        )
    except Exception as e:
        # 如果厨房失火了（比如模型没显存了），不让顾客看到一堆红字乱码
        # 而是返回一个标准的 500 错误，并说明原因
        raise HTTPException(status_code=500,detail=str(e))


@app.get("/health")
def health_check():
    return{"status":"ok","model_loaded":True}