# RAG 本地知识库问答助手 (rag-assistant)

基于 Qwen2.5-1.5B-Instruct 与 BAAI/bge 向量模型搭建的本地检索增强生成（RAG）系统。
支持带引用溯源、防幻觉拒答，并配有完整的自动化评测与优化对比方案。

## 🛠️ 技术栈

- **生成模型**：Qwen2.5-1.5B-Instruct
- **向量模型**：BAAI/bge-small-zh-v1.5（512 维）
- **精排模型**：BAAI/bge-reranker-base（Cross-Encoder）
- **向量检索**：FAISS `IndexFlatIP`（内积，向量已归一化）
- **评测指标**：Recall@k、拒答率、引用合规率

## 🏗️ 系统架构（流程）

1. **Ingest（建库）**：解析 `docs/` 下的 Markdown/TXT，按 `Heading` 结构切块（chunk），
   用 BGE 编码成向量，写入 FAISS，同时产出 `metadata.jsonl`（全局 chunk_id，可溯源）。
2. **Retrieve（召回）**：Query 加 BGE 指令前缀转成向量，FAISS 粗排召回 Top 10。
3. **Rerank（精排）**：Cross-Encoder 对 10 个候选重新打分，取 Top k。
4. **Answer（生成）**：把资料 + 强制规则 + 示例放进 **user 消息末尾**，调用 Qwen 生成带
   `[n]` 引用的答案，再用 Python 正则做三道拦截（低分强制拒答 / 无引用打标 / 伪造引用打标）。

## 🚀 怎么运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载模型到 models/ 目录（约 1.3GB）
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir ./models/Qwen2.5-1.5B-Instruct
modelscope download --model BAAI/bge-small-zh-v1.5 --local_dir ./models/bge-small-zh-v1.5
modelscope download --model BAAI/bge-reranker-base --local_dir ./models/bge-reranker-base

# 3. 建库
python ingest.py

# 4. 提问
python cli.py "早期AI为什么会停滞？"
python cli.py "十五五规划关于新能源是怎么说的？" --top_k 5 --rerank
```

模型路径支持环境变量覆盖：`QWEN_MODEL`、`BGE_MODEL`、`RERANKER_MODEL`。

## 📊 核心评测数据（详见 [eval_report.md](eval_report.md)）

30 题测试集（单段 10 / 跨段 10 / 无答案 10），所有数字都是本机实跑：

| 优化阶段 | 拒答率（无答案 10 题） | 引用合规率（可答 20 题） | 单段 R@1 | 跨段 R@3 |
|---|---|---|---|---|
| 基线版（规则在 system） | 10% (1/10) | 0% (0/20) | 90% | 90% |
| 优化版（规则后置 + Rerank） | **100% (10/10)** | 10–15% | **100%** | **100%** |

> 说明：跨段题「Recall@1」要求两个 gold 同时进第 1 名，物理上恒为 0，本表用 R@3；
> 引用合规率仍是最大短板（模型常不写 `[n]` 或编号对不上），报告第 6 节有逐题证据。

## 📌 已知不足与下一步

- **引用合规率低**：目前靠 prompt + 正则拦截，下一步在 few-shot 中补「带 `[n]`」的正例，
  或用小模型做引用对齐；
- **拒答阈值敏感**：0.5 的向量分兜底在 rerank 前后会横跳，需要 dev 集扫阈值曲线；
- **多轮对话**：当前只支持单轮，下一步引入历史对话的 Query Rewrite；
- **文档格式**：目前只支持 Markdown / TXT，后续支持 PDF 与 Word 解析。

## 📄 目录结构

```
rag-assistant/
├── cli.py             # 命令行入口
├── answer.py          # Prompt 拼装 + 生成 + 引用拦截
├── retrieve.py        # FAISS 检索 + BGE 精排
├── ingest.py          # 建库
├── day2_chunking.py   # Heading 切分
├── docs/              # 知识库文档
├── eval_report.md     # 评测报告（含 A/B/C 调优对比）
├── rag_evalset.jsonl  # 30 题评测集（gold_chunk_ids）
└── requirements.txt
```
