# Archived Scripts

这些脚本是重复的评估实现，已被归档。

## 替代方案

请使用 CLI 命令或统一 API 替代：

- 因子评估: `analysis-v2 eval run` 或 `analysis_v2.api.quick_eval()`
- 市场评估: `analysis-v2 assess-run` 或 `analysis_v2.api.run_assessment()`
- 因子计算: `analysis-v2 factor pool` 或 `analysis_v2.factor_batch.FactorBatchEngine`

## 归档原因

见 AGENTS.md "Scripts 现状分析" 章节:
- comprehensive_factor_eval_v1~v7: 同一逻辑复制 7 次，每次重新实现全套 IC/IR/分组收益
- framework_evaluate_v2~v6: 同一逻辑复制 5 次

查看: `cat AGENTS.md | grep -A 50 "### 3. 模式分类"`
