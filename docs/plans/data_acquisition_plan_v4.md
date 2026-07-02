# 数据获取与因子开发方案 v4
> **状态**: 活跃 | **类别**: 计划 | **更新**: 2026-07-02

> 版本: v4.0 — 2026-07-01
> 基础: v3/v4/v5 评估（120–279 因子 × 4 维度 × 4425 股 × 196 天）+ 实际缓存扫描
> 数据窗口: 2025-09-01 → 2026-06-30
> 数据源: Tushare Pro + AKShare (东方财富)

---

## 一、v3 → v4 关键变化

| 项 | v3 说法 | v4 实际扫描 | 影响 |
|------|---------|-------------|------|
| 财务指标 `fina_indicator` | ❌ 缺失 P0 | ✅ **已就绪** (AKShare 19 列, 1996-2026) | Quality 28 因子可立即开发 |
| 财务三表 (income/balance/cashflow) | ❌ 缺失 P0 | ✅ **已就绪** (36+49+22 列) | DSRI/GMI/SGAI/ACCA 全可算 |
| `dividend` 事件 | ✅ 3609 个 ex_date | ⚠️ 实际为 `dividend_plan` 849 个 announce_date, cash_dividend NaN 多 | dividend_consistency_3y 需新拉 |
| `concept_list` | ✅ 486 概念 | ⚠️ 4 fetch_dates (2026-05-08 → 05-12), 碎片化 | 需补全历史 + 板块日线 |
| `concept_daily` 板块日线 | ❌ 缺失 P0 | ❌ **仍缺失** (concept_sentiment 仅 1 date) | concept_mom 仍需补 |

**最大变化**：v3 把已就绪的财务 4 表误标为 P0 缺失；v4 重新梳理后，**防御底仓的 Quality 维度可以直接进入因子开发**，无需等数据补齐。

---

## 二、v5 新增因子（共 6 个 builder，7+ 新因子）

[scripts/comprehensive_factor_eval_v5.py](/Users/fengzhi/Downloads/git2/analysis_v2/scripts/comprehensive_factor_eval_v5.py) 新增：

| 维度 | 因子 | Builder | 数据依赖 | 状态 |
|------|------|---------|----------|:----:|
| 1_防御 | `defense_composite_score` | `build_defense_composite` | 现有 Q+V+L+D rank | ✅ 写好 |
| 2_进攻 | `industry_l1_mom_20d/60d` | `build_industry_l1_momentum` | industry_daily + L1 映射 | ⚠️ dtype bug |
| 2_进攻 | `sector_volatility_20` | `build_sector_volatility` | industry_daily | ⚠️ dtype bug |
| 2_进攻 | `dt_composite` | `build_dt_composite` | dragon_tiger | ⚠️ schema 缺列 |
| 2_进攻 | `block_composite` | `build_block_composite` | block_trade | ⚠️ schema 缺列 |
| 4_题材 | `limit_consecutive_persistence` | `build_limit_consecutive_persistence` | limit_data (OHLCV) | ⚠️ fwd return 含 today |

**v5 4 个 bug 的修复**：

1. **limit_up_fwd_1d/3d/5d 信号泄漏** — fwd return 包含今天涨幅 (今日涨停 ≈ +10%)
   - 修法：`c.shift(-h) / c.shift(-1) - 1` 排除今日
2. **`defense_composite_score` 评估 NaN** — 4 子输入都存在，应可构造
   - 修法：检查 panel 对齐的 index / columns
3. **L1 行业动量 / 行业波动率 NaN** — `industry_code` dtype 不匹配
   - 修法：ind_daily 和 mapping 都 cast `str`
4. **dt_composite / block_composite NaN** — dt_full/bt_full 缺 `net_amount` / `buy_sell_ratio` 等列
   - 修法：先 `print(dt_full.columns)` 确认 schema

---

## 三、当前缓存状态（2026-07-01 实际扫描）

### 3.1 已就绪数据（可直接计算）

| 数据 | 路径 | 覆盖 | 最新 | 评估可用 |
|------|------|------|------|:----:|
| **stock_daily** (OHLCV) | `market_data/daily/stock_daily` | 5193d × 4400+ 股 | 2026-06-30 | ✅ |
| **stock_valuation** | `market_data/daily/stock_valuation` | 2056d | 2026-06-26 | ✅ |
| **index_daily** | `market_data/daily/index_daily` | 2039d | 2026-06-30 | ✅ |
| **finance_indicators** (19 列) | `market_data/quarterly/finance_indicators` | report_date 1996-2026 | 2026-03-31 | ✅ Quality 28 因子 |
| **financial_income** (36 列) | `market_data/quarterly/financial_income` | 同上 | 2026-03-31 | ✅ DSRI/GMI |
| **financial_balance** (49 列) | `market_data/quarterly/financial_balance` | 同上 | 2026-03-31 | ✅ ACCA |
| **financial_cashflow** (22 列) | `market_data/quarterly/financial_cashflow` | 同上 | 2026-03-31 | ✅ dividend_coverage |
| **industry** (L1=31, L2=129, L3=312) | `market_data/daily/industry` | 3000 股 | 2026-06-29 | ✅ industry_l1_mom |
| **industry_daily** (90 L3 行业) | `market_data/daily/industry_daily` | 1534d | 2026-05-07 | ✅ industry_mom_20d/60d |
| **block_trade** | `market_data/daily/block_trade` | 809d | 2026-06-18 | ✅ |
| **dragon_tiger** | `market_data/daily/dragon_tiger` | 886d | 2026-06-18 | ✅ |
| **north_money** (聚合) | `market_data/daily/north_money` | 2690d | 2026-06-18 | ✅ |
| **limit_data** (OHLCV 涨停日) | `market_data/daily/limit_data` | 746d | 2026-06-05 | ✅ limit_consecutive_persistence |
| **concept_list** (486 概念) | `market_data/meta/concept_list` | 4 fetch_dates | 2026-05-12 | ✅ 列表 |
| **concept_members** (碎片) | `temp/concept_members/gn_*.parquet` | 概念→成分 | 碎片 | ⚠️ 需重组 |
| **dividend_plan** (849 事件) | `market_data/event/dividend_plan` | 2004-2026 | 2026-04-30 | ⚠️ cash_dividend NaN 多 |

### 3.2 落后但可用（评估窗口内仍有数据）

| 数据 | 最新 | 落后 | 影响 | 优先级 |
|------|------|:---:|------|:---:|
| `industry_daily` | 2026-05-07 | 55d | industry_* 评估窗口截断 | P1 (可接受) |
| `north_holdings` | 2026-03-31 | 92d | north_hold_change NaN | P1 |
| `money_flow` | 2026-05-08 | 54d | mf_* 评估窗口截断 | P1 |
| `limit_up_pool/down_pool` | 2026-06-09 | 22d | 涨停池评估窗口截断 | P0 (近期可补) |

### 3.3 真正缺失（需补下载）

| 缺失 | 影响因子 | 维度 | 估算时间 | 优先级 |
|------|----------|------|----------|:---:|
| **concept_daily** 板块日线 | concept_mom_20d / concept_relative_strength | 短线题材 | ~10min | **P0** |
| **concept_member** 历史全量 | theme_sector_linkage | 短线题材 | ~30min | **P0** |
| `limit_up_pool/down_pool` 22d 增量 | limit_seal_rate 实时 | 短线题材 | ~5min | P0 |
| `dividend` ex_date 完整历史 | dividend_consistency_3y | 防御底仓 | 需调研 | P1 |
| `north_holdings` 92d 增量 | north_divergence 实时 | 进攻 Alpha | ~20min | P1 |
| `industry_daily` 55d 增量 | industry_mom 实时 | 进攻 Alpha | ~10min | P1 |
| `money_flow` 54d 增量 | mf_main_force 实时 | 进攻 Alpha | ~15min | P1 |

---

## 四、4 维度 × 数据源 × 因子矩阵（v4 更新）

### 4.1 防御底仓（Defense）— 65 因子

| 子维度 | 因子 | 数据源 | v3 状态 | v4 状态 |
|--------|------|--------|:----:|:----:|
| **Quality (好公司)** | profitability / roa_proxy / roe_proxy / accrual_proxy | stock_valuation + stock_daily | ✅ | ✅ |
| | quality_raw / quality_profitability | 同上 | ✅ | ✅ |
| | earnings_stability / return_on_risk_* | 同上 | ✅ | ✅ |
| | **ROAEBITTTM** | **finance_indicators** (roa) | ❌ v3 标缺 | ✅ **可立即开发** |
| | **ACCA** | **financial_income.net_profit - financial_cashflow.operating_cf** | ❌ | ✅ **可立即开发** |
| | **DSRI / GMI / SGAI** | **financial_income** (revenue, gross_margin) | ❌ | ✅ **可立即开发** |
| | **27 个 quality_*** | **finance_indicators** (roe, debt_to_asset, current_ratio, eps_yoy...) | ❌ | ✅ **可立即开发** |
| **Value (便宜)** | value_pe/pb/ps/pcf/peg_inv | stock_valuation | ✅ | ✅ |
| **LowVol (稳定)** | volatility_5/10/20/60/120 + inv | stock_daily | ✅ | ✅ |
| | max_dd / downside_risk / var_95 / cvar_95 / sharpe / calmar / beta | 同上 | ✅ | ✅ |
| | skew / kurtosis / tail_ratio / pain_index | 同上 | ✅ | ✅ |
| **Dividend (分红)** | dividend_yield (dv_ttm) | stock_valuation | ✅ | ✅ |
| | dividend_payout_ratio (dv_ratio) | 同上 | ✅ | ✅ |
| | dividend_ttm_event | dividend_plan (announce_date) | ✅ | ✅ |
| | **dividend_coverage** | **financial_cashflow.dividend_interest_cash / net_profit** | ❌ | ✅ **可立即开发** |
| | **dividend_stability_3y** | dividend_plan (announce_date) | ❌ | ⚠️ 需 ex_date 完整 |
| **Composite (合成)** | guotiao_div_lowvol / small_quality / small_value | 已有 | ✅ | ✅ |
| | **defense_composite_score** | Q+V+L+D rank 均值 | ❌ 因子缺 | ✅ v5 builder 就绪 |

### 4.2 进攻 Alpha（Trend + Information）— 33 因子

| 子维度 | 因子 | 数据源 | v3 状态 | v4 状态 |
|--------|------|--------|:----:|:----:|
| **价格动量** | price_5/10/20/60d / rank_* | stock_daily | ✅ | ✅ |
| | momentum_20/60d / trix / bbic | 同上 | ✅ | ✅ |
| **行业动量** | industry_mom_20d/60d (L3 90) | industry_daily | ✅ | ✅ |
| | industry_relative_strength / rotation | 同上 | ✅ | ✅ |
| | **industry_l1_mom_20d/60d (L1 31)** | industry + industry_daily | ❌ | ⚠️ v5 dtype bug |
| | **sector_volatility_20** | 同上 | ❌ | ⚠️ v5 dtype bug |
| **机构行为** | north_hold_ratio / north_momentum / north_divergence | north_holdings | ✅ | ✅ (92d 滞后) |
| **资金流** | mf_main_force / super_large / large / medium / small | money_flow | ⚠️ | ✅ (54d 滞后) |
| **龙虎榜** | dt_net_amount / buy_sell_ratio / strength | dragon_tiger | ✅ | ✅ |
| | **dt_composite** | 同上 | ❌ | ⚠️ v5 schema 缺列 |
| **大宗交易** | block_premium / block_volume / block_signal | block_trade | ✅ | ✅ |
| | **block_composite** | 同上 | ❌ | ⚠️ v5 schema 缺列 |
| **信息离散度** | vpin_5/10/20/60 / order_imbalance_* | stock_daily | ✅ | ✅ |
| **聪明钱** | smart_money_activity | money_flow | ✅ | ✅ |

### 4.3 小盘暴露（SMB）— 11 因子

| 因子 | 数据源 | v3 状态 | v4 状态 |
|------|--------|:----:|:----:|
| size (ln mcap) / size_inv / size_rank | stock_valuation.market_cap | ✅ | ✅ |
| mcap / inv_mcap / circ_mcap | 同上 | ✅ | ✅ |
| size_sq / size_cubed / size_non_linear | 同上 | ✅ | ✅ |
| micro_cap / small_lowvol / small_quality / small_value | 同上 | ✅ | ✅ |

**结论**：**完全覆盖**。SMB 维度无新需求。

### 4.4 短线题材（Sentiment）— 30 因子

| 子维度 | 因子 | 数据源 | v3 状态 | v4 状态 |
|--------|------|--------|:----:|:----:|
| **情绪指标** | AR_20d/60d / BR_20d/60d / PSY_12d/24d / VR_20d/60d / WVAD_* | stock_daily | ✅ | ✅ |
| **资金博弈** | OBV_slope_20d / force_index_20d / CMF_20 | 同上 | ✅ | ✅ |
| **K 线形态** | body_ratio / upper_shadow_ratio / close_location_value | 同上 | ✅ | ✅ |
| **题材连板** | limit_up_2d/3d/5d_streak | stock_daily (ret>9.5%) | ✅ | ✅ |
| | **limit_consecutive_persistence** | limit_data (OHLCV) | ❌ | ⚠️ v5 fwd bug |
| | limit_seal_rate / limit_repeat_strength | limit_up_pool | ✅ | ✅ |
| **概念热** | concept_heat (turnover) | stock_valuation | ✅ | ✅ |
| **散户情绪复合** | baker_wurgler_index | turnover + dv_ttm | ✅ | ✅ |
| | **concept_mom_20d** | concept_daily | ❌ 数据缺 | ❌ **仍缺 concept_daily** |
| | **theme_sector_linkage** | industry_mom × tr_rank | ✅ | ✅ |

---

## 五、开发顺序（基于 v4 实际可获得性）

### Phase 0：修复 v5 bug + 激活 Quality 因子（0.5d）

> 全部使用现有缓存，零数据成本

| 任务 | 数据 | 输出 |
|------|------|------|
| 修复 `limit_consecutive_persistence` fwd 包含 today | limit_data + stock_daily | 3 个 limit_up_fwd_*d |
| 修复 `industry_l1_momentum` dtype | industry + industry_daily | industry_l1_mom_20d/60d |
| 修复 `sector_volatility` dtype | industry_daily | sector_volatility_20 |
| 修复 `dt_composite` / `block_composite` schema 探测 | dragon_tiger / block_trade | dt_composite / block_composite |
| 验证 `defense_composite_score` panel 对齐 | Q+V+L+D 现有 rank | defense_composite_score |
| **激活 quality_* 28 因子** (使用 finance_indicators) | **新增** | ROAEBIT, ACCA, DSRI, GMI, SGAI 等 |
| **激活 dividend_coverage** (使用 financial_cashflow) | **新增** | dividend_coverage |

### Phase 1：补 4 个 P0 缺口（1-2d）

| 任务 | API | 时间 | 输出 |
|------|-----|------|------|
| 下载 `concept_daily` (486 概念 × 196d) | `ak.stock_board_concept_hist_em` | ~10min | concept_mom_20d |
| 重组 `concept_member` (从 temp → 标准位置) | `ak.stock_board_concept_cons_em` | ~30min | theme_sector_linkage 实时 |
| 补 `limit_up_pool/down_pool` 22d 增量 | `ak.stock_zt_pool_em` / `ak.stock_dt_pool_em` | ~5min | limit_seal_rate 实时 |
| 补 `industry_daily` 55d 增量 | `ak.stock_board_industry_hist_em` | ~10min | industry_mom 实时 |
| 补 `money_flow` 54d 增量 | `ak.stock_individual_fund_flow` | ~15min | mf_main_force 实时 |
| 补 `north_holdings` 92d 增量 | `pro.hk_hold` | ~20min | north_divergence 实时 |

**总耗时**: ~1.5h (单线程), ~45min (并行)

### Phase 2：Dividend 维度深化（3-5d）

| 任务 | API | 输出 |
|------|-----|------|
| 调研 cninfo 分红实施 (ex_date) | cninfo 公告 | dividend_consistency_3y |
| 调研 cninfo 财务比率 | cninfo | dividend_payout_stability |
| 拉股东人数 (Tushare) | `pro.stk_holdernum` | shareholder_concentration |
| 拉业绩预告 (Tushare) | `pro.forecast` | earnings_pre_announce |
| 拉机构持股 (Tushare) | `pro.stk_institution_holds` | institutional_holding_chg |

### Phase 3：复合得分 + 组合构建（1-2 周）

| 任务 | 输入 | 输出 |
|------|------|------|
| 4 维合成得分（defense/alpha/sentiment） | 各维 z-score rank | 组合选股 |
| 组合回测（4 个子组合 + 总组合） | 各维 top 30 / 30 / 30 / 30 | 净值曲线 |
| 风控（行业暴露 ≤ 20%，单股 ≤ 5%）| 行业映射 + mcap | 风险预算 |

---

## 六、风险与已知问题

| 风险 | 缓解 |
|------|------|
| Parquet schema 不一致 (date32 vs dictionary<string>) | 读时用 `ParquetFile.read_row_group` 绕过 dataset 合并；写入时统一 schema |
| Tushare token 限额 (5000/day) | 优先 top500 + AKShare fallback |
| `dividend_plan` 缺 ex_date | Phase 2 调研 cninfo |
| `industry_daily` 仅 90 行业 | L1 (31) + L3 (90)，L2 (129) 暂用映射 |
| v5 评估耗时 >5min | 拆分：先 core factors，再 composite |

---

## 七、验证

```bash
# 1. 跑 v5 评估（修复 bug 后）
uv run python scripts/comprehensive_factor_eval_v5.py 2>&1 | tee logs/v5_run.log

# 2. 校验数据新鲜度
uv run analysis-v2 data sync --dry-run

# 3. 关键因子监控
uv run python scripts/monitor_key_factors.py
```

### 验收标准

- [ ] v5 评估无异常退出，4 维因子数 ≥ 130
- [ ] Quality 子维度新增 ≥ 25 因子（使用 finance_indicators）
- [ ] `defense_composite_score` 有 IC5d
- [ ] `industry_l1_mom_20d/60d` 有 IC5d
- [ ] `limit_consecutive_persistence` 3 因子有 IC5d
- [ ] concept_daily 已下载，concept_mom_20d 因子可计算

---

## 八、版本与依赖

| 文档 | 关系 |
|------|------|
| [v3 数据方案](data_acquisition_plan_v3.md) | v4 替代 v3 |
| [v3 评估总结](four_dimensions_v3_eval_summary.md) | 279 因子基线 |
| [v4 评估总结](four_dimensions_v4_eval_summary.md) | 120 因子精简基线 |
| [factor_data_matrix](factor_data_matrix.md) | 因子×数据源映射 |
| [comprehensive_factor_eval_v5.py](../scripts/comprehensive_factor_eval_v5.py) | v5 评估脚本（带 4 bug 待修）|

---

## 九、版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| v1.0 | 2026-06-29 | 初版，4 维度设计 |
| v2.0 | 2026-06-30 | 加入 Phase 0/1/2 + AKShare API 调研 |
| v3.0 | 2026-07-01 | 基于 v4 评估（120 因子）+ 适配器审计；新增 Phase 0 零数据成本因子 |
| **v4.0** | **2026-07-01** | **修正 v3 财务数据状态（v3 误标缺失，v4 确认已就绪）；v5 新增 6 个 factor builder；新增 Phase 0 quality_* 28 因子激活路径；明确 P0 缺口仅 3 项（concept_daily / concept_member / 22d limit 增量）** |
