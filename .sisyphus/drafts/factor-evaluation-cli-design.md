# Draft: CLI Evaluate 子命令设计

> 正在记录设计讨论内容，用于后续生成完整方案。

## 当前状态

- `cli.py` 有 `list`/`cache`/`api`/`series` 四个子命令，**没有 `evaluate`**
- `run_factor_evaluation.py` 是独立脚本，每次手动运行
- 评估库 (`analysis_v2/evaluation/`) 功能完整但只能通过 Python API 调用
- 数据已就绪：`data_cache/factors/` (939个parquet, 2022-2026) + `data_cache/market_data/`

## 已知问题

1. 现有脚本只采样了 **44个早期因子**，最新文件有 **1194个因子列**
2. 无持久化输出目录管理
3. 无筛选/过滤能力
4. 无 HTML 可视化报告
