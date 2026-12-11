import os
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from retrieve import retrieve  # 复用检索函数

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _first_existing(*paths):
    for p in paths:
        if p and os.path.isdir(p):
            return p
    return paths[-1]


# 模型路径：环境变量 QWEN_MODEL > 仓库内 models/ > 本地 week_3 旧路径
model_path = _first_existing(
    os.environ.get("QWEN_MODEL"),
    os.path.join(BASE_DIR, "models", "Qwen2.5-1.5B-Instruct"),
    os.path.join(BASE_DIR, "..", "week_3", "models", "qwen1.5b"),
)
REFUSAL = "根据现有资料，无法确定。"

print("正在加载 Qwen 模型...")
tok = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto", device_map="auto")


def _build_context(results):
    parts = []
    for i, res in enumerate(results):
        parts.append(f"[{i+1}] 来源：{res['source']}\n内容：{res['text']}")
    return "\n\n".join(parts)


def ask_rag(query, top_k=5, use_rerank=False):
    """返回 (answer, results, info)。

    info 里记录：是否拒答、被哪条拦截规则命中、引用编号、top1 向量分、拦截前原文。
    """
    # 1. 检索
    results = retrieve(query, top_k=top_k, use_rerank=use_rerank)
    context = _build_context(results)

    # 2. 🔥 药方 1：系统设定最短，规则+资料+示例全放 User（越靠近问题越容易听）
    system_prompt = "你是一个严谨的文档问答助手。"

    user_content = f"""请严格根据以下资料回答我的问题。

【资料】
{context}

【强制规则】
1. 资料能回答时必须回答，禁止拒答。
2. 每句结尾必须标注 [编号]，编号是资料块序号（1~5）。
3. 只有资料完全无法回答时，才输出：“{REFUSAL}”
4. 禁止使用资料以外的知识。
5. 直接输出答案，不要写“回答：”。

【示例1：资料能回答】
资料：[1] 苹果是红色的，而且很甜。
问题：苹果是什么颜色？
回答：苹果是红色的[1]。

【示例2：资料不能回答】
资料：[1] 苹果是红色的，而且很甜。
问题：香蕉是什么颜色？
回答：根据现有资料，无法确定。

问题：{query}
回答："""

    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    raw_answer = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    # 3. 🔥 药方 2：代码无死角拦截
    answer = raw_answer
    intercepts = []

    # 拦截 1：检索置信度极低 → 强制拒答
    # 用向量相似度（vec_score，0~1）判断；开启 rerank 后 score 是交叉编码器概率，不能拿来比 0.5
    top_score = results[0].get("vec_score", results[0]["score"]) if results else 0.0
    if len(results) == 0 or top_score < 0.5:
        if "无法确定" not in answer:
            answer = "（系统拦截：检索置信度极低，强制拒答）" + REFUSAL
            intercepts.append("low_score")

    # 拦截 2：有答案但没有合规引用 [n] → 打标
    citations = [int(c) for c in re.findall(r"\[(\d+)\]", answer)]
    if "无法确定" not in answer:
        valid = [c for c in citations if 1 <= c <= len(results)]
        if not valid:
            answer = "（系统拦截：生成内容缺乏有效引用）" + answer
            intercepts.append("no_citation")

    # 拦截 3：引用编号越界（只给 2 段资料却引用 [5]）
    for c in citations:
        if c > len(results):
            answer = "（系统拦截：模型伪造引用来源）" + answer
            intercepts.append("fake_citation")
            break

    info = {
        "refused": "无法确定" in answer,
        "intercepts": intercepts,
        "citations": citations,
        "valid_citation": bool([c for c in citations if 1 <= c <= len(results)]),
        "top_score": float(top_score),
        "raw_answer": raw_answer,
    }
    return answer, results, info


if __name__ == "__main__":
    question = "专家系统为什么会崩溃？"
    ans, sources, info = ask_rag(question)

    print(f"\n👤 提问: {question}")
    print(f"🤖 回答: {ans}")
    print(f"\n标记: {info}")
    print("\n--- 引用原文溯源 ---")
    for i, s in enumerate(sources):
        print(f"[{i+1}] 来自 {s['source']} (相似度 {s['score']:.4f})")
