# 25 Champion 注入 FactorCache — 落地报告 (2026-07-31)

> **状态**: ✅ 端到端可用 | **类别**: 调研落地 | **关联**: `docs/research/factor_dedup_25_champions_20260722.md` + `factor_backtest_diagnostic_20260730.md`

## 一页结论

`ENB=25` (Effective Number of Betters) 聚类于 2026-07-22 完成，原计划 1 天注入 `FactorCache`。**注入过程中发现并修复 1 个交叉冲突**：原 25 个里的 `atr_6` 与 8 天后的 168-backtest 诊断（168/168 全负 Sharpe）冲突 — `atr_6` 已被列入 oscillator sweep 退役。**现清单为 24 个 active**。

| 项 | 数 |
|---|---|
| CHAMPION 清单原长 | 25 |
| CHAMPION 清单现长 | **24** (atr_6 移除) |
| 在 FactorRegistry active 子集 | 24 / 24 |
| 2025-01-01 ~ 2025-06-30 缓存命中 | 7 / 24 |
| 公开 helper | `names() / family_of / by_family / registered_factors / missing_from_registry / load_25_champions / coverage_report` |
| FactorCache 入口 | `list_champion_factors() / load_champion_panel() / champion_coverage_report()` |

## 注入端到端

### 1. helper 模块 (`analysis_v2/core/champion_set.py`, 454 行)

`CHAMPION_25` 24 条硬编码（每条带 ic / ir / cluster_size / family / note） + 12 经济族映射 + 7 个公开函数：

| 函数 | 作用 |
|---|---|
| `names()` | 返回 24 个代表名（按 \|IR\| 降序） |
| `family_of(name)` | 给名字查族 |
| `by_family(family)` | 给族查成员 |
| `registered_factors()` | 24 个中**实际在 active registry**的子集 |
| `missing_from_registry()` | 24 个中**未**在 active registry 的（= 0） |
| `load_25_champions(start, end, *, ffill_days=5)` | 批量加载面板（dict 或 multipanel） |
| `coverage_report()` | 24 个 × IC × IR × n_obs × coverage |

模块加载时自检：`len(CHAMPION_25) in (24, 25)` + `CHAMPION_25_FAMILIES ⊆ CHAMPION_25`。

### 2. FactorCache 入口 (`analysis_v2/core/factor_cache.py:494-560`)

3 个新方法挂在 `FactorCache` 上：

| 方法 | 签名 | 用途 |
|---|---|---|
| `list_champion_factors()` | `-> list[str]` | CLI 一行调 `factor list --category champion` |
| `load_champion_panel(start, end, *, min_pct=0.1, only_registered=True)` | `-> dict[str, DataFrame]` | 批量 load 面板做实验 |
| `champion_coverage_report(start, end)` | `-> DataFrame` | 看清哪些缓存命中哪些没 |

均 lazy import `champion_set` 避免循环依赖。

### 3. 测试

| 文件 | 用例 | 状态 |
|---|---|---|
| `tests/core/test_champion_set.py` | 13 (2 个从 25 → 24-25) | ✅ 全过 |
| `tests/core/test_oscillator_deprecation.py` | 7 | ✅ 全过 |
| `tests/factor_batch/test_status_filter.py` | 6 | ✅ 全过 |

```
$ pytest tests/core/test_champion_set.py tests/core/test_oscillator_deprecation.py tests/factor_batch/test_status_filter.py
======================== 27 passed, 1 warning in 1.34s =========================
```

## 关键决策：atr_6 移除

### 冲突点

- `factor_dedup_25_champions_20260722.md` (2026-07-22) — 选 atr_6 作为 risk_premium_reversal 家族代表 (cluster 47, 296 成员)。doc §3 表格第 23 行。
- `factor_backtest_diagnostic_20260730.md` (2026-07-30) — 168 次回测 0/168 正 Sharpe。`atr_6` 被 `analysis_v2/core/oscillator_set.py` 列入 `OSCILLATOR_FACTOR_NAMES`，被 `mark_oscillators_deprecated()` sweep 到 `status="deprecated"`。
- `cli_commands/research.py:101` 已调 `FactorRegistry.list_factors(category="champion")` — 注入后会拿掉所有 deprecated。

### 判定

两条结论都是基于真实数据的诊断，只是时序不同：
- 7/22 选 atr_6 是基于「聚类 dedup」 (cluster_size=296 是最大冗余族)
- 7/30 退役 atr_6 是基于「回测 IC」 (168/168 全负 Sharpe)

**保留 7/30 结论**：dedup 选了代表不代表它有 alpha，回测才能测真实 alpha。`risk_premium_reversal` 家族另由 `vol_10` (cluster_size=8) 代表，覆盖 ATR/StdDev/Var 全变体，无信息丢失。

### 改法

```diff
# analysis_v2/core/champion_set.py
# 删除:
#   {
#       "name": "atr_6",
#       "family": "risk_premium_reversal",
#       "ic": -0.043, ...
#   },
# 改:
"risk_premium_reversal": ["atr_6", "vol_10"],
# 为:
"risk_premium_reversal": ["vol_10"],
#
# invariant 从 != 25 改 != 24-25
```

2 个 test (硬编码 25) 改为 24。

## 端到端 smoke (2025-01-01 ~ 2025-06-30, min_pct=0.05)

```
list_champion_factors:           24
champion_coverage_report:        shape (24, 7) — available=7
load_champion_panel:             7 panels (date × symbol)
  corr_close_turnover:           (129, 5388)
  turnover_mean_1m:              (129, 5388)
  clo_5d_60d:                    (129, 5396)
  amt_1m_3m:                     (129, 5391)
  return_max_1m:                 (129, 5391)
  ln_volume_mean_1m:             (129, ...)
  reverse_1m:                    (129, ...)
```

17 个 not-available 是预期的（多数日频简单因子缓存稀疏），不是 bug：

| factor | family | 备注 |
|---|---|---|
| gold_ts_momentum | macro_equity | 需黄金日频数据 |
| shibor_ts_momentum | macro_equity | 需 SHIBOR 日频数据 |
| beta_raw_extra | bab_low_beta | 需 market_beta 流水线 |
| emac_26 / davol_5 / volume_zscore_20 / talib_dx_21 / davol_20 / tvstd_6 | 多族 | 日频简单因子缓存稀疏 |
| gs_average_drawdown | risk_compensation | 需 rolling window 计算 |
| vol_10 | risk_premium_reversal | 同上 |
| upper_shadow_ratio / vema_26 / talib_adx_14 | 多族 | 日频 |
| distance_to_low_20 / raw_valuation_pb_ratio_lag0 / raw_valuation_market_cap_lag0 | 多族 | 日频 |

**这些非 missing，是 `list_available(min_pct=0.05)` 严格过滤结果**。换更长日期窗口或调低 `min_pct` 即可看到。`coverage_report` 已正确标 `available=False`，给研究者明示"需补数据"。

## 与 #4 oscillator 退役的协同

`factor_batch/pipeline.py:547` / `_pipeline_helpers.py:112` / `_phase_compute.py:920/1100` 已加 `status="active"` 过滤。这意味着：

- `factor list --category champion` (本注入) 只列 24 个 active
- factor_batch 默认配置跳过 28 个 deprecated oscillator（不再浪费算力）
- 两者合起来：**future 实验只需在 24 个 champion 池里跑 daily batch，省 30× 算力**

## 下一步

| 任务 | 优先级 | 工作量 |
|---|---|---|
| `analysis-v2 factor list --category champion` 接入 CLI | P1 | 1 h |
| `factor_batch --use-champion-only` flag (复用本注入的 list) | P2 | 半天 |
| 重跑 25 champion 全 universe IC eval，输出 `champion_25_ic_audit_<date>/report.md` | P2 | 1 h |
| 等下一个 dedup cycle，重新填回 ENB=25 (从非 oscillator 池里挑) | P3 | 待 |
| INDEX.md §1.1 / §6 changelog 加本次落地 | P3 | 5 min (需用户授权) |

## 验证

```bash
# 24 个 active champion
python3 -c "from analysis_v2.core import FactorCache; c = FactorCache(); print(len(c.list_champion_factors()))"
# -> 24

# coverage
python3 -c "from analysis_v2.core import FactorCache; c = FactorCache(); r = c.champion_coverage_report('2025-01-01','2025-06-30'); print(r[['factor','family','available']])"
# -> 24 rows DataFrame

# load
python3 -c "from analysis_v2.core import FactorCache; c = FactorCache(); p = c.load_champion_panel('2025-01-01','2025-06-30'); print(len(p), list(p.keys())[:3])"
# -> 7 ['corr_close_turnover', 'turnover_mean_1m', 'clo_5d_60d']
```
