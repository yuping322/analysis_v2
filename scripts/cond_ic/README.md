# Conditional IC Explorer (v3 + 财务特化 + 2D 切片)

通用条件 IC 探索框架。覆盖三个原本分散的脚本集:
- `cond_ic/`        通用条件 IC 探索 (v1/v2/Robust/Validator/Report/Patterns)
- `cond_fundamental/` 财务基本面因子特化 (**已并入本目录**)
- `cond_ic_run/`    一次性数据盘点 (**已废弃, 内容已被 cond_diag 覆盖**)

> 重构于 2026-07-27。`scripts/cond_fundamental/` 和 `scripts/cond_ic_run/`
> 已删除;代码并入本目录,工具函数抽到 `_common.py`,跨目录 `sys.path` 注入
> 全部改为 sibling import。详见 `output/_CHANGELOG.md`(可选)。

## 目标

四类信号同时挖:

| 信号类 | 含义 | 判据 |
|---|---|---|
| A. 全局信号 | 全市场稳定 IC | p<0.05 且 |IR|>0.3 |
| B. 条件信号 | 在某维度切片上突变 | FDR q<0.05, α≥0.05 |
| C. 抗周期信号 | 任意滚动小窗口都稳定 | 多窗口一致性 ≥ 阈值 |
| D. 周期失效信号 | 部分窗口强、其它弱 | 跨窗口 IC 离散度大 |

## 模块

```
scripts/cond_ic/
├── _common.py             # 公共工具: bh_fdr_qvalues, cs_ic_pair, compute_ic_series,
│                          #            ic_summary, monotonicity
├── _scaffold.py           # S0 数据加载 demo
├── robust_score.py        # S1 抗周期评分
├── slicers.py             # S2 切片器 (51 维度: Quantile / Threshold / Categorical / Cross / MarketState / Calendar)
├── explorer.py            # S3/S5 条件 IC 扫描 (108 因子 × 8 维, 已稳定, 不引 _common)
├── explorer_v2.py         # S9 (4-A) 4 维精简 + 时间窗口 IC 扫描
├── explorer_financial.py  # 财务因子特化 (原 cond_fundamental/explorer_financial.py)
├── cross_slice.py         # 2D 交叉切片 (合并 analyze + extended, --mode {analyze|extended|both})
├── range_analysis.py      # 57 因子 10 分位分组收益 + 单调性
├── validators.py          # S4 验证: FDR / Bootstrap / 稳定性 / OOS
├── report.py              # S6 报告+可视化
├── select_stocks.py       # S7 选股 pipeline
├── generate_patterns.py   # 联合 v1+v2+robust_score 产出结构化规律
├── discover_patterns.py   # 模式发现 (热力图 / 稳定 / 长短 Top)
└── configs/               # 预过滤 CSV
```

## 数据窗口

- 全程: 2024-01-01 ~ 2026-07-31 (2.5y)
- IS:    2024-01-01 ~ 2025-12-31 (2y)
- OOS:   2026-01-01 ~ 2026-07-31 (6m)

## 执行顺序

```bash
# S0 脚手架
uv run python3 scripts/cond_ic/_scaffold.py

# S1 抗周期评分 (抽样验证)
uv run python3 scripts/cond_ic/robust_score.py --sample 30

# S3 小规模端到端
uv run python3 scripts/cond_ic/explorer.py --factors 10 --dims 3

# S5 全库
uv run python3 scripts/cond_ic/explorer.py --factors auto --dims all

# S9 4 维精简 + 时间窗口
uv run python3 scripts/cond_ic/explorer_v2.py

# 财务因子特化 (原 cond_fundamental/explorer_financial.py)
uv run python3 scripts/cond_ic/explorer_financial.py --dims all

# 2D 交叉切片 (默认 both = analyze + extended)
uv run python3 scripts/cond_ic/cross_slice.py --mode both
uv run python3 scripts/cond_ic/cross_slice.py --mode analyze   # 1 组: cap×vol + 1D 对比
uv run python3 scripts/cond_ic/cross_slice.py --mode extended  # 4 组: cap×turn, pb×vol, cap×pb, vol×turn

# 10 分位分组 + 单调性
uv run python3 scripts/cond_ic/range_analysis.py

# S4 验证
uv run python3 scripts/cond_ic/validators.py \
    --in scripts/cond_ic/output/cond_ic_v1.csv \
    --out scripts/cond_ic/output/validators_v1.csv

# S6 报告
uv run python3 scripts/cond_ic/report.py

# S7 选股
uv run python3 scripts/cond_ic/select_stocks.py \
    --in scripts/cond_ic/output/cond_ic_v1_full.csv \
    --out-dir scripts/cond_ic/output/
```

## 复用设施

- `FactorCache.get_many()` / `.with_returns()` / `.load_market_panel()` / `.load_meta_panel()`
- `FactorEval.ic()` / `.significance()` / `.group_returns()`
- `_common.bh_fdr_qvalues` / `_common.cs_ic_pair` / `_common.compute_ic_series` / `_common.ic_summary` / `_common.monotonicity`

核心代码零改动。
