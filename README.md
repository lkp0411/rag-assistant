# RAG Assistant

本地 RAG 问答系统：BGE 向量检索 + FAISS + Qwen2.5 生成，支持 heading 切分、bge-reranker 精排、多轮 Query Rewrite、JSON 结构化输出 + 数字级 groundedness 校验，以及 FastAPI `/query` 服务化与 llama.cpp 本地部署。

## 架构

1. **Ingest**：heading 切分文档 → BGE 向量化 → FAISS IndexFlatIP（35 篇文档 / 380 chunk，索引约 760 KB）
2. **Retrieve**：FAISS top10 粗排 → bge-reranker-base 精排取 top5（可关闭）
3. **Rewrite**：多轮对话用 Qwen 改写指代问题（带最近 4 条历史，实测均值 188ms）
4. **Answer**：JSON 结构化输出 + 四步交叉校验 + 数字级 groundedness 校验；检索低分（top1<0.5）强制拒答
5. **Serve**：FastAPI `/query`、`/health`；返回 `timing`（rewrite / retrieve / generate / verify / total）

## 部署方式（两种后端）

`answer.py` 通过环境变量 `RAG_BACKEND` 切换生成后端：

| 后端 | 环境变量 | 说明 |
|---|---|---|
| local（默认） | `RAG_BACKEND=local` | 进程内 transformers 加载 Qwen2.5-1.5B（约占 2.9GB 显存） |
| http | `RAG_BACKEND=http` + `LLAMA_ALIAS=qwen2.5-3b-q4` | 走 llama.cpp `llama-server` 的 OpenAI 兼容接口（`/v1/chat/completions`），API 进程不加载 LLM |

llama.cpp 启动（3B GGUF Q4_K_M，长 prompt 需 `-c 16384`）：

```powershell
deploy\llama\llama-server.exe -m models\gguf\qwen2.5-3b-instruct-q4_k_m.gguf `
  --host 127.0.0.1 --port 8080 -ngl 99 -c 16384 --alias qwen2.5-3b-q4 -np 4
```

然后启动 API（同样带上 `RAG_BACKEND` / `LLAMA_ALIAS`）：

```powershell
$env:RAG_BACKEND="http"; $env:LLAMA_ALIAS="qwen2.5-3b-q4"
uvicorn app.main:app --port 8000
```

## 评测结果

30 题评测集（10 单段 / 10 跨段 / 10 无答案）：

| 指标 | 1.5B | 3B |
|---|---|---|
| 无答案拒答率 | 80% | 100% |
| JSON 校验通过率 | 60% | 95% |
| 可验证率 | 15% | 95% |
| 30 题耗时 | 67s | 103s |

- **Rerank**：跨段首位命中 90%→100%，Recall@2 80%→90%，gold 平均排名 1.75→1.55；30 题耗时 70s→113s（+60%）。
- **Prompt 后置 + 代码拦截**：拒答率 10%→90%，可答题引用率 0%→15%。
- **扩容到 380 chunk**：Recall@3 95%、Recall@5 100%，与 33 chunk 持平；单次检索平均 10.5ms。
- **阈值扫描（top1 < t 强制拒答）**：t=0.50 正确拒答 70% / 误拒 0%；t=0.58 → 90% / 10%；t=0.60 → 100% / 10%。
- **端到端（3B HTTP 后端，稳态）**：total 0.5–0.8s，其中 generate 0.36–0.64s（76%–81%）、retrieve 115–135ms（19%–24%）。
- **llama.cpp 参数扫描（Q4_K_M，短 prompt 基准）**：`-c 4096 -np 4` 并发 1/2/4/8 = 108/169/254/239 tok/s；`-np 8` = 107/179/251/338 tok/s、P95(8) 4.14→2.89s、TTFT P95 1701→163ms；`-c 8192` 无吞吐收益且显存 +146MiB。
- **量化对比（闭卷 10 题）**：Q4_K_M 4.3GB，Q8_0 5.4GB；同 GPU 下 Q4 约快 1.4×。

> 完整实验记录（含失败案例、口径与复现脚本）见 [`eval/eval_report.md`](eval/eval_report.md) 与 [`bench_result.md`](bench_result.md)。

## 运行

```powershell
pip install -r requirements.txt

# 模型放 models/（.gitignore 已排除）
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir ./models/Qwen2.5-1.5B-Instruct
modelscope download --model BAAI/bge-small-zh-v1.5 --local_dir ./models/bge-small-zh-v1.5
modelscope download --model BAAI/bge-reranker-base --include "*.json" "*.txt" "model.safetensors" --local_dir ./models/bge-reranker-base
# 可选：3B GGUF（用于 http 后端）
modelscope download --model Qwen/Qwen2.5-3B-Instruct-GGUF --include "*q4_k_m*" --local_dir ./models/gguf

python -m app.ingest            # 从 docs/ 重建 index/
uvicorn app.main:app --port 8000
```

调用：

```powershell
curl -X POST http://127.0.0.1:8000/query -H "Content-Type: application/json" `
     -d '{"question":"2025年中国新能源汽车出口量是多少？","top_k":3,"use_rerank":true}'
```

模型路径默认读仓库 `models/`，也可用环境变量 `QWEN_MODEL` / `BGE_MODEL` / `RERANKER_MODEL` 指向任意目录。

部署评测脚本（`deploy/`）：

```powershell
python deploy\benchmark.py            # 并发 1/2/4/8 吞吐（需 llama-server 8080）
python deploy\quality_check.py        # 闭卷 10 题质量对比
python deploy\scan_params.py          # 参数扫描 A–F → bench_<组>.json
python deploy\rewrite_timing.py       # 多轮改写耗时
```

## 目录结构

```text
rag-assistant/
  app/
    main.py        # FastAPI 入口：/query /health（含 timing）
    answer.py      # 生成后端切换 + Prompt + JSON 四步校验 + 数字校验 + 拒答兜底 + 多轮改写
    retrieve.py    # BGE + FAISS 检索 + CrossEncoder rerank
    verify.py      # 数字级 groundedness
    ingest.py      # 建索引
    chunking.py    # fixed / paragraph / heading 切分
  eval/
    eval_manual.py      # 30 题人工评测（可验证率等）
    eval_abc.py         # A/B/C 对比实验
    threshold_scan.py   # 拒答阈值扫描
    rag_evalset.jsonl   # 30 题（33 chunk 版 gold）
    rag_evalset_v2.jsonl# 30 题（380 chunk 版 gold）
    eval_report.md      # 评测报告 §1–§9
  deploy/
    benchmark.py        # 并发基准（streaming，测 TTFT/TPOT/P95）
    quality_check.py    # 闭卷质量对比
    scan_params.py      # llama.cpp 参数扫描
    rewrite_timing.py   # 多轮改写耗时
    make_picture_b.py   # A/B 并发-吞吐图
    bench_*.json / scan_results.json / bench_curve*.png
  docs/            # 知识库文档（35 篇）
  index/           # FAISS 索引（不提交）
  models/          # 模型权重（含 deploy/llama/，不提交）
  bench_result.md  # 模型/部署/端到端/参数扫描完整记录
```

## 设计要点

- **防幻觉三层**：规则放 user 末尾 + few-shot；检索低分（top1 < 0.5）强制拒答；答案里的数字抽出来后回 `used` 对应原文做子串校验（抓出「700万」「十七%」）。
- **引用校验**：JSON 中 `used` 必须落在资料编号范围；正文 `[n]` 必须 ⊆ `used`；不合法打标/拦截。
- **跨段题口径**：必须同时命中多个 gold，所以用「首位命中 / Recall@2 / 平均排名」评估，而不是 Recall@1。
- **短 prompt vs RAG 长 prompt**：benchmark 的 10 题短问题（~15 token）与 RAG 2000+ token prompt 不是同一口径；`-c 4096 -np 8` 仅适用于短输出，RAG 默认 `-c 16384 -np 4`。

## 已知限制

- 1.5B 引用遵循弱：JSON 通过 60%、可验证率 15%（同口径 3B 为 95%）。
- 「十五五」第三章「主要目标」整章被 heading 切成一个 chunk，7% / 5.5% 被稀释，单段题 #5 的 gold 掉到第 4；可加「按——条目切 / 最大块长」兜底。
- Rerank 使 30 题耗时 +60%；延迟敏感场景可关闭 rerank 只用向量 top5。
- 多轮改写会让每次请求多一次生成（均值 188ms）。
- 仅 Windows + 8GB 显卡验证过；未上 vLLM（Linux/WSL2 限制 + Blackwell 兼容风险）。
