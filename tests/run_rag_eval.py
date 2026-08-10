"""RAG 自动化评测脚本 —— 得到大脑检索 + DeepSeek 生成 + ragas_eval 打分。

数据流：
  test_queries.json → 得到大脑 recall API → contexts
                    → DeepSeek API → answer
                    → ragas_eval → 4指标基线

用法:
  PYTHONPATH=src python3 tests/run_rag_eval.py
"""
import json
import os
import sys
import time
import argparse
import requests
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_eval.ragas_eval import evaluate, RAGSample

# 读 .env
CONFIG = {}
env_path = Path(__file__).resolve().parents[1] / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            CONFIG[k.strip()] = v.strip()

DDND_API_KEY = CONFIG.get("DDND_API_KEY", "")
DDND_CLIENT_ID = CONFIG.get("DDND_CLIENT_ID", "")
DEEPSEEK_API_KEY = CONFIG.get("DEEPSEEK_API_KEY", "")
DDND_TOPIC_ID = "YM9DBm2Y"
DDND_RECALL_URL = "https://openapi.biji.com/open/api/v1/resource/recall/knowledge"
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"

def recall_from_ddnd(query: str, top_k: int = 8):
    """调得到大脑检索接口，返回 contexts 列表。"""
    headers = {
        "Authorization": DDND_API_KEY,
        "X-Client-ID": DDND_CLIENT_ID,
        "Content-Type": "application/json",
    }
    body = {"topic_id": DDND_TOPIC_ID, "query": query, "top_k": top_k}
    resp = requests.post(DDND_RECALL_URL, json=body, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    results = data.get("data", {}).get("results", [])
    contexts = [r["content"] for r in results if r.get("content")]
    return contexts


def generate_answer(query: str, contexts: list[str]) -> str:
    """调 DeepSeek API 基于检索上下文生成回答。"""
    ctx_text = "\n\n".join(contexts)
    prompt = (
        f"根据以下参考资料回答用户问题。如果资料中没有相关信息，请如实说你不知道，不要编造。\n\n"
        f"参考资料：\n{ctx_text}\n\n"
        f"用户问题：{query}\n\n"
        f"回答："
    )
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    body = {
        #"model": "deepseek-v4-pro",
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 512,
        "temperature": 0.0,
    }
    resp = requests.post(DEEPSEEK_CHAT_URL, json=body, headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    print(f"  [模型确认] API返回 model = {data.get('model')}  (请求用的 deepseek-chat)")
    return data["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description='RAG 评测流水线')
    parser.add_argument('--limit', type=int, default=None,
                        help='只跑前 N 条查询（默认全部）')
    parser.add_argument('--output', type=str, default=None,
                        help='评测结果保存路径 (JSON)')
    parser.add_argument('--runs', type=int, default=1,
                        help='重复评测 N 轮，输出均值±标准差（默认1轮）')
    parser.add_argument('--semantic', action='store_true',
                        help='启用语义相似度版 answer_relevancy（需 sentence-transformers）')
    args = parser.parse_args()

    # 语义模式：替换 answer_relevancy 为 sentence-transformers 版
    if args.semantic:
        import os
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        from sentence_transformers import SentenceTransformer
        _sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
        import my_math.ragas_eval as _rag_ev

        def _relevancy_semantic(answer, question):
            emb_q = _sbert_model.encode(question)
            emb_a = _sbert_model.encode(answer)
            dot = float(emb_q @ emb_a)
            nq = float(sum(emb_q ** 2) ** 0.5)
            na = float(sum(emb_a ** 2) ** 0.5)
            return dot / (nq * na) if nq and na else 0.0

        _rag_ev.answer_relevancy = _relevancy_semantic
        print(f'[语义模式] answer_relevancy 已切换为 sentence-transformers')

    queries_path = Path(__file__).resolve().parents[1] / "data" / "test_queries.json"
    with open(queries_path) as f:
        queries = json.load(f)

    if args.limit:
        queries = queries[:args.limit]

    samples = []
    total = len(queries)

    runs = args.runs
    print(f"开始评测：{total} 条查询 × {runs} 轮")
    print(f"检索：得到大脑  topic_id={DDND_TOPIC_ID}")
    print(f"生成：DeepSeek  deepseek-chat")
    print("-" * 60)

    # 结构: [run][qid][metric_name] = score
    all_scores = []

    for run in range(runs):
        print(f"\n===== 第 {run+1}/{runs} 轮 =====")
        samples = []
        for i, q in enumerate(queries):
            question = q["input"]
            ground_truth = q["expected_output"]

            print(f"[{i+1}/{total}] {question[:50]}...", end=" ")

            try:
                contexts = recall_from_ddnd(question, top_k=5)
            except Exception as e:
                print(f"❌检索失败", end=" ")
                contexts = []

            try:
                answer = generate_answer(question, contexts) if contexts else "无法检索到相关信息。"
            except Exception as e:
                print(f"❌生成失败", end=" ")
                answer = f"生成出错: {e}"

            sample = RAGSample(
                question=question,
                contexts=contexts,
                answer=answer,
                ground_truth=ground_truth,
            )
            samples.append(sample)
            print(f"(ctx={len(contexts)},ans={len(answer)}字)")
            time.sleep(0.5)

        result = evaluate(samples)
        # 收集本轮的逐条分数
        run_scores = []
        for scores in result.per_sample:
            run_scores.append({
                "faithfulness": scores.faithfulness,
                "answer_relevancy": scores.answer_relevancy,
                "context_recall": scores.context_recall,
                "context_precision": scores.context_precision,
            })
        all_scores.append(run_scores)

    # ===== 统计输出 =====
    n = len(queries)
    metric_names = ["faithfulness", "answer_relevancy", "context_recall", "context_precision"]

    print("\n" + "=" * 70)
    print(f" 多轮评测统计（{runs} 轮 × {n} 条）")
    print("=" * 70)

    # 每指标: 全局均值±std
    print(f"\n {'指标':<20} {'均值':>8} {'±std':>8} {'波动率':>8}")
    print("-" * 50)
    import statistics as st
    for m in metric_names:
        all_vals = [run_scores[i][m] for run_scores in all_scores for i in range(n)]
        mean = st.mean(all_vals)
        sd = st.stdev(all_vals) if len(all_vals) > 1 else 0.0
        pct = (sd / mean) if mean else 0
        print(f" {m:<20} {mean:8.3f} {sd:8.3f} {pct:8.1%}")

    # 逐条跨轮波动最大的 query
    print(f"\n {'QID':<5} {'问题':<30} {'recall波动(范围)':<20} {'faith波动(范围)':<20}")
    print("-" * 80)
    per_q_std = []
    for i in range(n):
        rec_vals = [all_scores[run][i]["context_recall"] for run in range(runs)]
        fai_vals = [all_scores[run][i]["faithfulness"] for run in range(runs)]
        r_std = st.stdev(rec_vals) if runs > 1 else 0
        f_std = st.stdev(fai_vals) if runs > 1 else 0
        per_q_std.append((i, r_std + f_std, rec_vals, fai_vals))

    per_q_std.sort(key=lambda x: -x[1])
    for qid, _, rec_vals, fai_vals in per_q_std[:8]:
        q = queries[qid]["input"]
        r_min, r_max = min(rec_vals), max(rec_vals)
        f_min, f_max = min(fai_vals), max(fai_vals)
        print(f" Q{qid+1:<4} {q[:28]:<30} {r_min:.2f}~{r_max:.2f} {'':10} {f_min:.2f}~{f_max:.2f}")

    # 保留单轮原始数据输出（用最后一轮）
    if args.output:
        last_samples = samples  # 最后一轮的 samples
        last_scores = all_scores[-1]
        results_data = []
        for i, sample in enumerate(last_samples):
            scores = last_scores[i]
            results_data.append({
                "qid": i + 1,
                "question": sample.question,
                "ground_truth": sample.ground_truth,
                "contexts": sample.contexts,
                "answer": sample.answer,
                "scores": scores,
            })
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存(最后一轮): {out_path}")


if __name__ == "__main__":
    main()
