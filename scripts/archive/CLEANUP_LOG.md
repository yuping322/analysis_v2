# 脚本清理记录

## 2026-07-06 清理

### 已删除（scripts/debug/）
共 155 个 .py 文件。按 AGENTS.md "临时调试脚本 → scripts/debug/ → 完成后删除" 规则清理。

### 已 DEPRECATE（scripts/archive/）
13 个 v1-v7 / framework 系列。每个文件头部已加 DEPRECATED 块。

替代方案：
- `analysis-v2 eval comprehensive --factor X --mode all`
- `analysis_v2.api.evaluate_factors()`
- `FactorCache.get() + FactorEval.ic()`

### 保留观察
scripts/research/fusion/agents/ 48 个 fusion 脚本（已正确使用 FactorCache + FactorEval）。
