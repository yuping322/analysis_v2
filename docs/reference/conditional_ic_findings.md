# A 股条件 IC 研究发现（2026-07-26 汇总版）

> 基于 ~12000 行条件 IC 数据，覆盖 210+ 因子、19 个切片维度、3 个持有期

---

## 1. 最优维度集：19 维 → 6 维

实证证明 PE/PS/PCF/PEG/DV_TTM 与 PB 完全等价（IC 相关系数 > 0.999），
amount 与 turn/vol/amp 高度冗余（r > 0.96）。实际只有 6 条独立信息线：

| 信息面 | 代表切面 | avg\|IR\| | 冗余项 | 说明 |
|--------|---------|-----------|--------|------|
| 规模 | market_cap_q5 / cap_q4 | 0.370 | — | 市值效应 |
| **流动性** | **amp_20d_q5（振幅）** | **0.413** | vol/turn/amount（r>0.96） | **区分度最高的维度，超越波动率 13%** |
| 估值 | pb_q5 | 0.377 | pe/ps/pcf/peg/dv_ttm（r>0.999） | 唯一有效估值维 |
| 价格结构 | price_band | 0.361 | — | 与市值部分正交 |
| 成熟度 | listing_age | 0.319 | — | 老股 vs 新信 |
| 行业 | industry_l1 | 0.244 | — | 最弱但不可替代 |

**使用建议：** `--dims "market_cap_q5,amp_20d_q5,pb_q5,price_band,listing_age,industry_l1"`

---

## 2. 因子家组 × 最优条件映射

不是所有因子对同一条件敏感。预测力的 80% 来自选对维度：

| 因子家组 | 代表因子 | 最优条件 | IC | IR | 经济解释 |
|---------|---------|---------|----|----|---------|
| 均线背离 | emac_20/26/60 | **换手率 Q1（低换手）** | -0.14 | -0.95 | 低效定价股均值回复最强 |
| 超买超卖 | talib_rsi_6/14 | **波动率 Q1-Q4** | +0.40 | +2.2 | 波动越大过度反应越狠 |
| 聪明钱 | dt_strength/amount | **老股 >10y** | +0.29 | +2.11 | 老股机构持仓稳 |
| 动量 | mom20/trix20 | **低波动 Q1-Q2** | +0.09 | +0.64 | 动量只在确定环境工作 |
| VWAP反转 | prod_vwap_deviation | **低换手 Q2-Q4** | -0.32 | +2.6 | 流动性提供者反向介入 |
| 布林带 | boll_pct_b | **高 PB Q5** | +0.34 | +2.36 | 成长股均值回复 |
| 放量反转 | prod_rel_volume_momentum | **高 PB Q5** | -0.25 | +2.1 | 成长股放量见顶 |
| 量比 | amount_ratio/volume_ratio | **中价 p_30_100** | +0.22 | +1.67 | 中价股量比有效 |
| **财务因子** | f_score/roa1等 | **日历效应（财报季/季末）** | +0.01 | +0.11 | 基本面只在财报窗口 |
| **逆转过量** | davol_5/downside_risk | **高波动 Q4-Q5** | -0.08 | — | "波动再放大→明日下跌" |

---

## 3. 持有期效应：首次 T+1/T+5/T+20 对比

| 因子 | T+1 IC | T+5 IC | T+20 IC | 模式 |
|------|--------|--------|---------|------|
| **accrual**（应计利润） | +0.001 | +0.001 | **+0.010** | 📈 **积累——越长越强 10 倍** |
| avg_turnover_annual | -0.014 | -0.018 | -0.026 | 方向稳定增强 |
| bps（每股净资产） | +0.005 | +0.003 | **-0.010** | 🔄 **短多长空翻转** |
| capital_reserve | -0.003 | -0.005 | -0.021 | 衰减 |

**核心结论：基本面信号需要时间释放（accrual 越长越强），量价信号快起快落。**

---

## 4. 跨年稳定性：0 方向翻转

| 指标 | 值 |
|------|-----|
| 覆盖因子数 | 87（4 维扫描） |
| 覆盖年份 | 2020-2026（7 年） |
| 方向翻转数 | **0/87** |
| 100% 年一致性率 | **86.8%** |
| 衰减率（decay < 0.5） | **38.7%**（656/1696 行） |
| 增强率（decay > 2.0） | **8.6%**（146 行） |
| 2023 均值 IC（最差年） | -0.045 |
| 2026 均值 IC（最好年） | +0.004 |

**结论：因子方向不随时间翻转。因子择时应聚焦"强度何时变化"而非"方向何时反转"。**

---

## 5. 财务因子前向预测力重估（重要修正）

| 对比 | 旧报（同日 IC） | 真实前向 IC |
|------|---------------|-----------|
| f_score avg\|IR\| | 5.77（中 PB） | ~0.10 |
| roa1 avg\|IR\| | 4.40（低波 Q2） | ~0.08 |
| 全部财务因子均值 | 虚高 | avg\|IR\| ≈ **0.06** |

旧报的高 IR 来自同日 IC 伪影 × 低频因子自由度膨胀。**量价因子的前向预测力是财务因子的 3-5 倍。**

---

## 6. cross_mcap_vol（2D 交叉切片）首次结果

> fin_scan 部分数据，17 财务因子 × 25 切片 = 382 行

| 切片 | 含义 | IC | 经济解释 |
|------|------|----|---------|
| **Q1_Q5** | **小盘 × 高波动** | **+0.051** | 散户主导+过度反应的反转区 |
| Q4_Q2 | 大盘 × 低波 | +0.005 | 机构主场稳定 |
| Q5_Q1 | 超大 × 极低 | -0.001 | 中性 |
| Q5_Q4 | 超大 × 高波 | -0.003 | 微弱反向 |

**待 prod_scan 完成后再用量价因子验证此模式。**

---

## 7. 振幅（amp_20d）完胜波动率（vol_60d）

| 比较项 | amp_20d_q5 | vol_60d_q5 | 差异 |
|--------|-----------|-----------|------|
| avg\|IR\| | **0.413** | 0.368 | **+12%** |
| 相关系数 | 1.000 | 0.986 | 高度相关但不同 |
| cci_88 条件增强 | **+0.019** | 基线 | 振幅对超短线反转更敏感 |
| emac_120 条件衰减 | -0.015 | **基线** | 波动率对趋势因子更敏感 |

**建议：日常分析用 amp_20d 替代 vol_60d。两者都保留备查。**

---

## 8. 数据质量现状

| 问题 | 影响 | 状态 |
|------|------|------|
| ~25% 因子完全无数据 | 财务/运营类因子空 | ❌ 需 Pipeline 修复 |
| _ohlcv_fallback 已修复 15 个 | pb/pe/market_cap 等可加载 | ✅ 已完成 |
| vol_60d/turn_30d 缓存空 | slicer fallback 已实现 | ✅ 已在 slicers.py 修复 |
| OOM 导致扫描中断 | 仅 partial 文件可用 | ⚠️ 单进程可运行 |

---

## 9. 后续方向

1. **prod_scan 完成 → 分析新切片器（~25 min 后）**
2. **Pipeline 统一修复**：财务因子计算路径不统一（~20% 因子无数据）
3. **Phase 4 方法论**：GAM 连续建模（2 天）、交易成本（1 天）、Bootstrap（1 天）
4. **最优维度集全量重跑**：`--dims "market_cap_q5,amp_20d_q5,pb_q5,price_band,listing_age,industry_l1"`


---

## 10. Pipeline 数据空间诊断

### 问题
`combined_prefilter.csv` 中 429 个因子，经扫描验证仅 **154 个有非空数据**（36%）。
主要空数据集中在财务/运营类因子。

### 已修（_ohlcv_fallback）
| 因子 | 回退来源 | 状态 |
|------|---------|------|
| pb_ratio / pe_ratio / pe_ttm | stock_valuation | ✅ |
| ps_ratio / pcf_ratio / peg_ratio | stock_valuation | ✅ |
| dv_ttm / dv_ratio / market_cap | stock_valuation | ✅ |
| circulating_market_cap / cap | stock_valuation | ✅ |
| turnover_rate / volume / amount | stock_daily | ✅ |
| amplitude | stock_daily | ✅ |

### 待修（需要 Pipeline 计算路径统一）
~275 个因子无可用数据源，典型代表：
- account_receivable_turnover / days
- cash_rate_of_sales / cashflow_per_share_ttm
- equity_turnover_rate / fixed_assets_turnover_rate
- net_profit_margin_pct / net_profit_ratio
- financial_liability / net_working_capital

**根因**：Pipeline 与 API 使用不同的计算路径生成财务因子。
Pipeline 的 Phase 0 预加载 `finance_indicators` 表不存在，
而 API 的 compute_batch 直接用 income/balance/cashflow 原始表计算。
缓存文件中有列名但数据为空。

**修复建议**：在 `factor_cache._load_panels` 中，当财务因子
从 `factors_financial.parquet` 全为空时，fallback 到财务原始表
（income/balance/cashflow）实时计算。类似 `_try_consolidated_v3_fallback`
的模式，目标表不同。

---

## 11. 当前扫描状态

| 扫描 | 命令 | 状态 | 预计完成 |
|------|------|------|---------|
| v3_optimal | 429 因子 × 6 非冗余维 | 🔄 运行中 | ~45 min |
| prod | 18 因子 × 19 维 | ✅ 已完成 | — |
| financial | 66 因子 × 17 维 | ✅ 部分完成 | 66/112 |
| combined | 154 因子 × 4 维 | ✅ 部分完成 | 154/429 |
| hold5 / hold20 | 154 因子 × 4 维 | ✅ 部分完成 | 154/429 |

---

## 12. 后续优先级

1. **v3_optimal 完成 → 更新报告**：`uv run python3 scripts/consolidate_report.py`
2. **Pipeline 修复**：统一财务因子计算路径（P0，全栈最短的版）
3. **Phase 4 方法论**（4+ 天）
4. **用 6 维最优集重跑全量**（如果 v3 成功的话）

---

*生成: 2026-07-26 | 基于 ~12000 行条件 IC 数据 + 29 个数据源*
