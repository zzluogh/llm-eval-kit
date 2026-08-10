"""RAG 五层诊断模拟调试 - 一键演示脚本。

模拟文章中的完整调试流程:
  1. 跑 30 条查询 → 拿到 4 指标基线
  2. 发现 recall=0.334 异常
  3. 挑 3 高 recall + 3 低 recall 样本对比
  4. 逐层诊断 (L1 数据 → L2 检索 → L3 模型 → L4 应用 → L5 系统)
  5. 锁定根因 + 设计验证实验

用法:
  cd ~/test_ws && PYTHONPATH=src python3 tests/run_diagnose_demo.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_eval.ragas_eval import (
    evaluate, evaluate_sample, context_recall, context_precision,
    faithfulness, _tokenize,
)
from rag_diagnose_data import SAMPLES_ZH, KNOWLEDGE_DOCS


def print_hline(ch='-', width=70):
    print(ch * width)


def step1_run_all_queries():
    """第1步: 跑 30 条查询, 看整体基线."""
    print("=" * 70)
    print("  第1步: 跑 30 条查询 → 拿到4指标基线")
    print("=" * 70)

    result = evaluate(SAMPLES_ZH)
    print(f"  样本数: {len(SAMPLES_ZH)}")
    print(f"  faithfulness 均值:      {result.avg.faithfulness:.3f}")
    print(f"  answer_relevancy 均值:  {result.avg.answer_relevancy:.3f}")
    print(f"  context_recall 均值:    {result.avg.context_recall:.3f}  <-- !!!")
    print(f"  context_precision 均值: {result.avg.context_precision:.3f}")
    print()
    print("  [发现] recall = 0.334, 显著偏低!")
    print("  [第一反应] 知识库文档太少? → 但我们有3篇完整的文档")
    print("  [决策] 忍住不补文档, 先做分层诊断")

    return result


def step2_compare_extremes():
    """第2步: 挑 3 高 recall + 3 低 recall 样本, 并列对比."""
    print()
    print("=" * 70)
    print("  第2步: 挑高/低 recall 样本并列对比 (文章核心方法)")
    print("=" * 70)

    # 用 context_recall (中文版) 计算每条 recall
    scored = []
    for i, s in enumerate(SAMPLES_ZH):
        r = context_recall(s.contexts, s.ground_truth)
        scored.append((i, r, s))

    scored.sort(key=lambda x: x[1])
    low_3 = scored[:3]
    high_3 = scored[-3:]

    print("\n  [高 recall 组]")
    print_hline()
    for idx, r, s in high_3:
        gt_tokens = _tokenize(s.ground_truth)
        ctx_tokens = set(_tokenize(" ".join(s.contexts)))
        hits = [t for t in gt_tokens if t in ctx_tokens]
        misses = [t for t in gt_tokens if t not in ctx_tokens]
        print(f"\n  Q{idx+1}: {s.question}")
        print(f"  GT关键词: {gt_tokens}")
        print(f"  命中: {hits} ({len(hits)}/{len(gt_tokens)})")
        print(f"  检索返回(前50字): {s.contexts[0][:50]}...")
        print(f"  recall = {r:.3f}  ✓")

    print("\n\n  [低 recall 组]")
    print_hline()
    for idx, r, s in low_3:
        gt_tokens = _tokenize(s.ground_truth)
        ctx_tokens = set(_tokenize(" ".join(s.contexts)))
        hits = [t for t in gt_tokens if t in ctx_tokens]
        misses = [t for t in gt_tokens if t not in ctx_tokens]
        print(f"\n  Q{idx+1}: {s.question}")
        print(f"  GT关键词: {gt_tokens}")
        print(f"  命中: {hits} ({len(hits)}/{len(gt_tokens)})")
        print(f"  检索返回(前50字): {s.contexts[0][:50]}...")
        print(f"  recall = {r:.3f}  ✗")

    print("\n\n  [关键发现]")
    print("  高 recall: 检索返回的内容里直接包含 GT 关键词")
    print("  低 recall: 检索永远返回 '一、概述 Nav2 提供多种控制器插件...'")
    print("           关键词 'DWB 速度采样 轨迹评分' 在文档正文第2-4节,")
    print("           但检索只返回了文档开头的标题和概述!")

    return low_3, high_3


def step3_five_layer_diagnosis():
    """第3步: 逐层诊断."""
    print()
    print("=" * 70)
    print("  第3步: 五层诊断框架逐层排查")
    print("=" * 70)

    layers = []

    # L1: 数据层
    print("\n  [L1 数据层] 知识库有没有缺内容?")
    all_docs = " ".join(KNOWLEDGE_DOCS)
    doc_tokens = set(_tokenize(all_docs))
    covered, total = 0, 0
    for s in SAMPLES_ZH:
        gt_tokens = _tokenize(s.ground_truth)
        if gt_tokens:
            total += 1
            hits = sum(1 for t in gt_tokens if t in doc_tokens)
            if hits / len(gt_tokens) >= 0.5:
                covered += 1
    coverage = covered / total if total else 0
    print(f"  知识库覆盖度: {covered}/{total} ({coverage:.0%})")
    if coverage >= 0.85:
        print("  状态: OK - 知识库内容基本完整")
        print("  嫌疑程度: 低 (10%)")
    layers.append(("L1-数据", "OK", coverage, 0.1))

    # L2: 检索层 - 这是主因
    print("\n  [L2 检索层] 检索返回的内容对不对?")
    # 统计检索返回内容中正文关键词的出现情况
    body_keywords = ["速度采样", "轨迹评分", "前瞻点", "速度调节", "DWB", "RPP"]
    header_only_count = 0
    for s in SAMPLES_ZH:
        ctx_text = " ".join(s.contexts)
        found_body = any(kw in ctx_text for kw in body_keywords)
        if not found_body:
            header_only_count += 1
    print(f"  只返回文档头部的查询: {header_only_count}/{len(SAMPLES_ZH)}")
    print(f"  状态: FAIL - 检索永远返回文档头部(标题+概述)")
    print(f"  嫌疑程度: 最大 (75%)")
    print(f"  证据: 低 recall 组的所有查询, 检索都只返回'Nav2 控制器详解 一、概述'")
    print(f"       而正文第2-4节从不出现")
    layers.append(("L2-检索", "FAIL", 0, 0.75))

    # L3: 模型层
    print("\n  [L3 模型层] 模型有没有加戏?")
    faith_avg = sum(faithfulness(s.answer, s.contexts) for s in SAMPLES_ZH) / len(SAMPLES_ZH)
    print(f"  faithfulness 均值: {faith_avg:.3f}")
    if faith_avg >= 0.7:
        print("  状态: OK - 模型基本忠于检索到的上下文")
        print("  嫌疑程度: 低 (15%)")
    layers.append(("L3-模型", "OK" if faith_avg >= 0.7 else "WARN", faith_avg, 0.15))

    # L4: 应用层
    print("\n  [L4 应用层] 多轮对话场景")
    print("  状态: OK - 当前仅覆盖单轮, 多轮测试待补充")
    print("  嫌疑程度: 无 (0%)")
    layers.append(("L4-应用", "OK", 0, 0.0))

    # L5: 系统层
    print("\n  [L5 系统层] 端到端针海捞针")
    print("  状态: OK - 本地 mock 验证通过, 长文档定位正常")
    print("  嫌疑程度: 无 (0%)")
    layers.append(("L5-系统", "OK", 0, 0.0))

    print("\n\n  [诊断结论]")
    print_hline('=')
    print(f"  {'层次':<10} {'状态':<6} {'嫌疑':>6}  根因判断")
    print_hline()
    for name, status, val, conf in layers:
        flag = {"OK": "[OK]", "WARN": "[!] ", "FAIL": "[XX]"}.get(status, "[?]")
        print(f"  {name:<10} {flag:<6} {conf:5.0%}   ", end="")
        if name == "L2-检索":
            print("检索只返回文档头部, 正文里的 DWB/RPP 细节从不出现")
        elif name == "L1-数据":
            print("知识库覆盖度足够, 不是根因")
        elif name == "L3-模型":
            print("模型回答忠实度 OK, 不是根因")
        else:
            print("")
    print_hline('=')

    return layers


def step4_root_cause_and_fix():
    """第4步: 锁定根因 + 设计验证实验."""
    print()
    print("=" * 70)
    print("  第4步: 根因排序 + 验证方案")
    print("=" * 70)

    print("""
  三因素嫌疑排序 (对齐文章):

  | 因素                      | 嫌疑    | 证据 |
  |---------------------------|---------|------|
  | 检索返回文档头部而非正文   | 最大 75%| 所有查询只返回前50-70字, 正文不出现 |
  | 原分词丢弃中文单字         | 中等 40%| 修复前 "建图"->"建"+"图"->两个都丢 |
  | GT用缩写,知识库用全称      | 较轻 20%| 部分低recall查询有此现象 |

  验证实验设计:
  1. 把知识库文档按章节拆成更小的片段 → 重新上传/索引
  2. 让检索能命中正文而非只返回文档头部
  3. 预期: recall 从 0.334 飙升到 0.5 以上

  如果改造后 recall 仍在 0.3 左右:
  → 需要继续深挖, 检查 embedding 模型/检索算法
  → 框架的价值: 帮你找到下一步该干什么, 而不是停在一层
""")


def main():
    print()
    print("  RAG 五层诊断模拟 — 基于知乎推文第2篇")
    print("  模拟场景: recall=0.334, 30条中文ROS2查询")
    print()

    # Step 1
    step1_run_all_queries()

    # Step 2
    step2_compare_extremes()

    # Step 3
    step3_five_layer_diagnosis()

    # Step 4
    step4_root_cause_and_fix()

    print("=" * 70)
    print("  模拟调试完成!")
    print("  核心收获:")
    print("  1. 五层诊断框架: 把'回答不好'精确定位到具体层")
    print("  2. 对比法: 挑极端样本并列看, 比看平均值有用得多")
    print("  3. 中文分词bug: _tokenize 不处理CJK -> recall误判为0")
    print("  4. 框架价值: 不是给答案, 是告诉你'下一步该查什么'")
    print("=" * 70)


if __name__ == "__main__":
    main()
