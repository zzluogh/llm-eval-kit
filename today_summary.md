# 2026-08-28 工作记录

## 今日完成

### 1. Layer 2端到端评测
- 用得到大脑+DeepSeek跑10条query
- 发现answer_relevancy偏低（0.290）
- 加system prompt限制生成行为
- faithfulness从0.571提升到1.000（+75%）
- answer_relevancy从0.290提升到0.328（+14%）

### 2. Layer 1工具调用优化
- 优化system prompt，明确参数格式
- Tool选择：100%正确
- 参数提取：从60%提升到100%（+40%）

### 3. 模型对比
- V4 Flash和V4 Pro表现几乎一样
- 结论：V4 Flash够用

### 4. 自动化评测流程
- 合并RAG评测和工具选择
- 自动调用+检索+生成+诊断+打分
- 跑全部30条query

### 5. 30条query评测结果
- faithfulness: 1.000（+75%）
- answer_relevancy: 0.331（+14%）
- context_recall: 0.802
- context_precision: 1.000（+13%）
- param_accuracy: 100%（+40%）

### 6. 诊断结果
- hallucination: 4次（Q13, Q24, Q28, Q29）
- irrelevant_context: 1次（Q13）
- slow_step: 60次（API调用时间）

## 待办事项
- 分析4个有问题的query（Q13, Q24, Q28, Q29）
- 提交代码到git
- 记录优化结果到RAG优化记录_完整链路.md
- GitHub Action集成（可选）

## 关键文件
- /tmp/auto_eval_30.py: 自动化评测脚本
- /tmp/eval_result_30.json: 30条query评测结果
- /home/ubuntu/llm-eval-kit/src/llm_eval/model_adapters.py: deepseek_predict函数（已优化）

## System Prompt内容

### 1. 工具调用prompt（Layer 1优化）


### 2. 回答生成prompt（Layer 2优化）


### 3. 效果对比

| Prompt版本 | faithfulness | answer_relevancy |
|-----------|-------------|------------------|
| 无system prompt | 0.571 | 0.290 |
| 有system prompt | 1.000 | 0.331 |

### 4. 关键发现
- system prompt是最有效的优化手段
- 限制生成范围可以大幅提高faithfulness
- V4 Flash和V4 Pro表现几乎一样
