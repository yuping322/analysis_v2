# 08_llm_bridge — LLM 输出桥接因子

**大白话**：把 ChatGPT 这类大模型的"看法"变成选股信号。让它看新闻、读财报，然后给每只股票打个分。
- llm_event_score_bridge：大模型读新闻后对每只股票的事件冲击评分
- llm_summary_code_bridge：大模型直接写代码算因子，结果拿来用

## 插件列表

### llm_event_score_bridge — LLM 事件冲击桥接

从 `data_cache/llm_events/event_scores.csv` 读取外部 LLM 计算的事件冲击评分（date, symbol, score），宽表化后对齐 panel 日期/股票 → `cs_rank`。

### llm_summary_code_bridge — LLM 摘要/代码因子桥接

从 `data_cache/llm_code_factors.csv` 读取 LLM 输出的因子值，逻辑同上：读 CSV → pivot → 对齐 → rank。

## 设计说明

这两个插件是 **CSV 桥接器**——它们不做任何数值计算，核心逻辑只有三行：`read_csv` → `pivot_table` → `cs_rank`。因子值由外部 LLM（如 GPT、Claude）离线生成后落地为 CSV，桥接器将其灌入因子流水线，使之与计算型因子享受相同的排名、回测和评估流程。

## 为什么 expression 做不了

因子值由外部 LLM 计算（需大模型推理），不在 Python 进程内完成。表达式引擎只能表达纯代数运算，无法调用外部 API 或读取异步生成的 CSV 结果。
