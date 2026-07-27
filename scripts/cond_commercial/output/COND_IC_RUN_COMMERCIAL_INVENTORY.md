# Commercial Data Inventory — 对应 cond_ic_run/DATA_INVENTORY.md

生成: 2026-07-27 11:18:30

## 1. 数据规模

| 指标 | 商业 | 本地 (cond_ic_run 原版对照) |
|---|---|---|
| 总文件 | 3677 (factors_YYYYMMDD.parquet × 年分区) | (本地 FactorCache 单一 schema) |
| 唯一因子列 | 2356 | 108 (cond_ic 原列表) |
| 时间窗 | 2017~2026-07-21 | 2024~2026 |
| cov ≥ 0.5 高覆盖因子 | 34 | 39 (原) |
| cov < 0.1 低覆盖因子 | 1229 | 67 (原) |
| 商业独有 | 954 | (本地没这概念) |
| 本地共有 | 1402 | - |

## 2. 因子可用性 (商业独有 + cov ≥ 0.3)

| 因子 | 类别 | coverage | NaN 比例 |
|---|---|---|---|
| `DELTA_CATURN` | other | 0.71 | 0.51 |
| `DELTA_MARGIN` | fundamental | 0.71 | 0.51 |
| `DELTA_TURN` | other | 0.71 | 0.51 |
| `DEPI` | other | 0.71 | 0.51 |
| `EQ_OFFSER` | other | 0.71 | 0.51 |
| `M_SCORE` | fundamental | 0.71 | 0.51 |
| `ROA1` | fundamental | 0.71 | 0.51 |
| `ROA2` | fundamental | 0.71 | 0.51 |
| `AQI` | other | 0.64 | 0.52 |
| `TATA` | other | 0.64 | 0.65 |
| `ACCRUAL` | fundamental | 0.43 | 0.31 |
| `DELTA_LEVER` | other | 0.43 | 0.32 |
| `DLTA_LIQUID` | other | 0.43 | 0.32 |
| `PBRATIO` | valuation | 0.43 | 0.32 |
| `LVGI` | other | 0.40 | 0.67 |
| `export_yoy` | other | 0.35 | 0.09 |
| `import_yoy` | other | 0.35 | 0.09 |
| `F_SCORE` | fundamental | 0.31 | 0.41 |

## 3. 已知问题 (与原版 DATA_INVENTORY.md 平行)

- 商业数据 schema 跨文件不稳定 (2024 内有 23 种不同列数)
- 早期 2017-2023 只有 33-35 列基础因子
- 2025 出现回归到 36 列(疑似数据丢失)
- 近期 2026 扩张至 1004+ 列(包含全套 alpha101/191)
- commercial_loader.py 已加容错 (缺列文件静默跳过)

## 4. 复跑命令

```bash
# 1. 重新盘点
uv run python3 scripts/cond_commercial/inspect_catalog.py

# 2. 财务 IC (复用 cond_ic/explorer_financial.py 的逻辑)
uv run python3 scripts/cond_commercial/explore_financial_fast.py

# 3. 商业独有 + alpha IC (复用 cond_ic/explorer_v2.py 的 slicer 逻辑)
uv run python3 scripts/cond_commercial/explore_ic_fast.py

# 4. 三套脚本逻辑整合 driver
uv run python3 scripts/cond_commercial/run_existing_scripts.py
```
