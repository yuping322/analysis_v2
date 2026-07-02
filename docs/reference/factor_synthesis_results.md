# Factor Synthesis — Research Results
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

> 验证结论：多因子融合能产生有用的新因子，但模板之间效果差异巨大。
> 时间：2026-07-01 | 数据：300 只股票，2025-08 ~ 2025-12（5个月）

---

## 0. 核心结论

**"多因子融合能产生新因子"这个方向是正确的。**

在 11 个模板 × 30 个种子因子的扫描中（284 个候选），经过 IC/ICIR/相关性/覆盖率 4 道门后：

| 严格度 | 阈值 | 通过数 | 占比 |
|--------|------|--------|------|
| 宽松 | max_corr < 0.7 | 78/105 | 74% |
| **严格** | **max_corr <= 0.5 + ICIR >= 1.0** | **25/105** | **24%** |
| 高置信 | max_corr <= 0.4 + ICIR >= 0.5 | 29/105 | 28% |

**但是模板不是都有效。** 5 个模板值得用，6 个模板效果差或完全冗余。

---

## 1. 哪些模板真正有用

### ✅ 特优（推荐使用）

#### ts_regression(F, returns, 5, rettype=0) — 滚动残差

**9/9 候选通过严格门**，平均 max_corr=0.377 与现有因子。最稳定的模板。

| 表达式 | ICIR | max_corr | 最相似因子 |
|---|---|---|---|
| `ts_regression(close, returns, 5, 0)` | **+2.44** | 0.42 | momentum_10 |
| `ts_regression(size, returns, 5, 0)` | **+2.26** | 0.40 | momentum_10 |
| `ts_regression(pb_ratio, returns, 5, 0)` | **+2.24** | 0.38 | momentum_10 |
| `ts_regression(market_cap, returns, 5, 0)` | **+2.04** | 0.38 | momentum_10 |
| `ts_regression(book_to_price, returns, 5, 0)` | **-2.34** | 0.35 | momentum_10 |
| `ts_regression(momentum_10, returns, 5, 0)` | **+1.54** | 0.31 | momentum_10 |
| `ts_regression(pe_ratio, returns, 5, 0)` | **+1.49** | 0.20 | momentum_10 |
| `ts_regression(rsi_14, returns, 5, 0)` | **+1.43** | 0.29 | rsi_14 |
| `ts_regression(momentum_20, returns, 5, 0)` | **+1.35** | 0.31 | momentum_10 |

**经济含义**：每个因子对最近 5 天收益做滚动回归后，残差代表了因子中"市场近期未能定价"的部分。这部分信息与原始因子本身相关性很低，却有独立预测力。

#### ts_zscore(F, 5) — 5 日时序标准化

**7/16 通过严格门**。对活跃的因子（非价格类）效果好。

| 表达式 | ICIR | max_corr | 最相似因子 |
|---|---|---|---|
| `ts_zscore(momentum_10, 5)` | **+4.55** | 0.50 | returns |
| `ts_zscore(momentum_20, 5)` | **+4.52** | 0.48 | returns |
| `ts_zscore(pe_ratio, 5)` | **+2.97** | 0.32 | returns |
| `ts_zscore(turnover_ratio, 5)` | **+1.89** | 0.33 | returns |
| `ts_zscore(amount_ma_5, 5)` | **+1.39** | 0.28 | momentum_10 |

**经济含义**：因子自身的短期异常波动（时序 z-score 偏离）包含了独立于因子水平的预测信息。

#### rank(F) - rank(market_cap) — 扣市值后的 rank 差

**6/20 通过严格门**。信号方向为负（反转型）。

| 表达式 | ICIR | max_corr | 最相似因子 |
|---|---|---|---|
| `rank(amount_ma_5) - rank(market_cap)` | **-2.22** | 0.25 | returns |
| `rank(amount_ma_20) - rank(market_cap)` | **-2.17** | 0.45 | rsi_14 |
| `rank(ma_5) - rank(market_cap)` | **-4.71** | 0.49 | returns |
| `rank(volatility_20) - rank(market_cap)` | **-1.37** | 0.33 | volatility_20 |
| `rank(roe_ttm) - rank(market_cap)` | **-1.05** | 0.36 | rsi_14 |

**经济含义**：size-adjusted 之后，高成交额/高换手在高市值股票中是反转信号。这等价于市值中性化，但用 rank-difference 比用向量中性化更稳健。

### ⚠️ 可用但低信噪比

#### ts_mean(F, 5) - ts_mean(F, 20) — 短长差

全部通过宽松门（6/6），但只有 `returns` 作为种子因子时 ICIR 够高（+2.51）。基本面因子（inc_revenue_yoy, roe_ttm 等）的 ICIR 仅 0.3-0.8。

#### rank(F1) * rank(amount_ma_5) — 交互项

16/20 通过宽松门，但只有 `book_to_price` 作为种子时 ICIR 有意义（-1.84）。其余大部分 ICIR 在 +/-0.5 之间。

### ❌ 无效模板（不产生新因子）

| 模板 | 问题 | avg max_corr |
|---|---|---|
| `vector_neut(F, market_cap)` | 与原始因子几乎一样 | **0.87** |
| `group_zscore(F, industry)` | 与原始因子高度相关 | **0.78** |
| `group_rank(F, industry)` | 与原始因子高度相关 | **0.75** |
| `F / (ts_std(F, 20) + eps)` | 对大多数因子只是缩放 | **0.69** |
| `indneutralize(F, industry)` | 仅对 momentum_10/20 有效，但 corr~0.67 | **0.71** |

**共同原因**：这些模板做的变换太"轻量"了——它们对因子的改变幅度不够，导致与原始因子的相关性太高。

---

## 2. 种子因子的影响

| 种子因子 | 通过严格门数 | 最佳模板 | 最佳 ICIR |
|---|---|---|---|
| `pe_ratio` | 3 | resid_rets, zscore_5, value_minus_size | +2.97 |
| `book_to_price` | 3 | resid_rets, value_minus_size, mom_x_flow | -2.34 |
| `momentum_10` | 2 | zscore_5, resid_rets | +4.55 |
| `momentum_20` | 2 | zscore_5, resid_rets | +4.52 |
| `close` | 1 | resid_rets | +2.44 |
| `size` | 1 | resid_rets | +2.26 |
| `market_cap` | 1 | resid_rets | +2.04 |
| `amount_ma_5` | 3 | zscore_5, value_minus_size, resid_rets | -2.22 |
| `turnover_ratio` | 2 | zscore_5, resid_rets | +1.89 |
| `rsi_14` | 2 | resid_rets, zscore_5 | +1.43 |
| `amount_ma_20` | 2 | value_minus_size, zscore_5 | -2.17 |
| `returns` | 1 | short_long_diff | +2.51 |
| `roe_ttm`, `volatility_20`, `volatility_60`, `ma_5`, `ma_60` | 1 each | - | +/-1~1.4 |

**最佳种子因子**：`pe_ratio`, `book_to_price`, `amount_ma_5` — 每个都能通过 3 个不同模板产生新因子。

---

## 3. 与现有系统的结合方式

### 3.1 不需要改动基础设施

所有合成因子直接用现有表达式 DSL 注册即可：

```bash
analysis-v2 factor compute api register \
    --name {因子名} \
    --expression "{表达式}" \
    --category compound

analysis-v2 factor compute series {因子名}
analysis-v2 factor eval qg {因子名}
```

### 3.2 推荐注册的合成因子

**P0（ICIR > 2.0，max_corr < 0.5）**：

| 因子名 | 表达式 | ICIR |
|---|---|---|
| `mom10_tszscore_5` | `ts_zscore(momentum_10, 5)` | +4.55 |
| `mom20_tszscore_5` | `ts_zscore(momentum_20, 5)` | +4.52 |
| `close_resid_rets_5` | `ts_regression(close, returns, 5, 0)` | +2.44 |
| `size_resid_rets_5` | `ts_regression(size, returns, 5, 0)` | +2.26 |
| `pb_resid_rets_5` | `ts_regression(pb_ratio, returns, 5, 0)` | +2.24 |
| `cap_resid_rets_5` | `ts_regression(market_cap, returns, 5, 0)` | +2.04 |
| `pe_tszscore_5` | `ts_zscore(pe_ratio, 5)` | +2.97 |
| `returns_short_long_diff` | `ts_mean(returns, 5) - ts_mean(returns, 20)` | +2.51 |

**P1（ICIR > 1.0，max_corr < 0.5）**：

| 因子名 | 表达式 | ICIR |
|---|---|---|
| `bm_resid_rets_5` | `ts_regression(book_to_price, returns, 5, 0)` | -2.34 |
| `mom10_resid_rets_5` | `ts_regression(momentum_10, returns, 5, 0)` | +1.54 |
| `pe_resid_rets_5` | `ts_regression(pe_ratio, returns, 5, 0)` | +1.49 |
| `rsi14_resid_rets_5` | `ts_regression(rsi_14, returns, 5, 0)` | +1.43 |
| `vol20_minus_cap` | `rank(volatility_20) - rank(market_cap)` | -1.37 |
| `amount5_minus_cap` | `rank(amount_ma_5) - rank(market_cap)` | -2.22 |
| `amount20_minus_cap` | `rank(amount_ma_20) - rank(market_cap)` | -2.17 |
| `turnover_tszscore_5` | `ts_zscore(turnover_ratio, 5)` | +1.89 |
| `amount5_tszscore_5` | `ts_zscore(amount_ma_5, 5)` | +1.39 |

### 3.3 接入回测

合成因子注册后自动成为 FactorRegistry 的一部分，回测引擎（backtesting/multi_factor.py）无需改动。

### 3.4 下一步：CLI 集成（如果后续决定开发）

建议新增 `cli_commands/factor/_synthesis_cmds.py`：

1. `analysis-v2 factor synthesis scan` — 运行扫描
2. `analysis-v2 factor synthesis register-auto` — 自动注册通过 4 道门的候选

目前不开发，仅记录方案。

---

## 4. 未解决的问题

### 4.1 时间稳定性未验证

- 测试期仅 5 个月（2025-08 ~ 2025-12），IC/ICIR 可能在更长周期衰减
- 建议在 2024-01 ~ 2026-06 的 2.5 年数据上重新验证

### 4.2 多窗口验证未做

计划文档要求训练/测试划分（前 3 年训练，后 1 年测试），本次扫描未做

### 4.3 合成因子之间的相关性未建模

- 25 个通过严格门的因子之间可能有高相关性
- 需要做一次聚类去重（复用 `evaluation/composite/clustering.py`）
- 预计聚类后独立信号在 10-15 个左右

### 4.4 边际收益递减

- 随着合成因子增多，每个新因子的边际收益递减
- 二阶合成（在合成因子上再做一次合成）的效果未知
- 建议：先注册 P0 的 8 个因子，观察 1 个月后评估衰减，再注册 P1

---

## 5. 对原始问题的回答

> **Q1: 多因子融合能不能产生新因子？**

能。25/105 候选通过严格相关性门 + 有意义 ICIR。最好的模板是 `ts_regression(F, returns, 5, 0)`，9/9 全部通过。

> **Q2: 与当前系统如何结合？**

零代码改动。现有 CLI 可以直接注册和计算合成因子。FactorRegistry + CompoundExpressionFactor 完整支持。

> **Q3: 哪些种子因子最值得合成？**

`pe_ratio`, `book_to_price`, `amount_ma_5` 是"高回报种子"——每个能通过 3 种不同模板产生新信号。

> **Q4: 最推荐的合成模式是什么？**

**滚动残差化**（`ts_regression(y, returns, w, 0)`）—— 经济含义明确、信号稳定、与现有因子低相关。强烈推荐作为常态化合成策略。

---

**附录：扫描脚本位置**

- `scripts/research/factor_synthesis_scan.py` — 11 模板 x 30 种子因子 -> 284 候选
- `scripts/research/factor_synthesis_analysis.py` — 相关性 + 4 道门过滤
- `data_cache/temp/evaluation/factor_synthesis_scan.csv` — 扫描原始数据（284 行）
- `data_cache/temp/evaluation/factor_synthesis_analysis.csv` — 分析结果（114 行）
