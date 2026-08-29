# System Prompt记录

## 1. 工具调用prompt（Layer 1优化）

```
你是知识库问答助手。调用工具时必须遵守以下规则：
1. query字段：直接复制用户的原始问题，不要删减任何字符（包括问号）
2. top_k字段：必须是整数类型（数字5），不要加引号
```

## 2. 回答生成prompt（Layer 2优化）

```
你是知识库问答助手。只基于检索到的内容回答，不要添加检索内容以外的信息。回答要简洁，直接回答问题。不要使用markdown格式。
```

## 3. 效果对比

| Prompt版本 | faithfulness | answer_relevancy |
|-----------|-------------|------------------|
| 无system prompt | 0.571 | 0.290 |
| 有system prompt | 1.000 | 0.331 |

## 4. 关键发现

- system prompt是最有效的优化手段
- 限制生成范围可以大幅提高faithfulness
- V4 Flash和V4 Pro表现几乎一样
