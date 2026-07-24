# Conditional IC Explorer (v3)

通用条件 IC 探索框架。在 `scripts/cond_ic/` 内实现，不修改核心代码。

## 目标

四类信号同时挖：

| 信号类 | 含义 | 判据 |
|---|---|---|
| A. 全局信号 | 全市场稳定 IC | p<0.05 且 |IR|>0.3 |
| B. 条件信号 | 在某维度切片上突变 | FDR q<0.05，α≥0.05 |
| C. 抗周期信号 | 任意滚动小窗口都稳定 | 多窗口一致性 ≥ 阈值 |
| D. 周期失效信号 | 部分窗口强、其它弱 | 跨窗口 IC 离散度大 |

## 模块

```
scripts/cond_ic/
├── _scaffold.py        # S0 数据加载 demo
├── robust_score.py     # S1 抗周期评分
├── slicers.py          # S2 切片器（51 维度）
├── explorer.py         # S3/S5 条件 IC 扫描
├── validator.py        # S4 验证：FDR/Bootstrap/稳定性/OOS
├── reporter.py         # S6 报告+可视化
└── configs/            # YAML 配置
```

## 数据窗口

- 全程：2024-01-01 ~ 2026-07-31（2.5y）
- IS：2024-01-01 ~ 2025-12-31（2y）
- OOS：2026-01-01 ~ 2026-07-31（6m）

## 执行顺序

```bash
# S0 脚手架
uv run python3 scripts/cond_ic/_scaffold.py

# S1 抗周期评分（抽样验证）
uv run python3 scripts/cond_ic/robust_score.py --sample 30

# S3 小规模端到端
uv run python3 scripts/cond_ic/explorer.py --factors 10 --dims 3

# S5 全库
uv run python3 scripts/cond_ic/explorer.py --factors auto --dims all

# S6 报告
uv run python3 scripts/cond_ic/reporter.py
```

## 复用设施

- `FactorCache.get_many()` / `.with_returns()` / `.load_market_panel()` / `.load_meta_panel()`
- `FactorEval.ic()` / `.significance()` / `.group_returns()`

核心代码零改动。
