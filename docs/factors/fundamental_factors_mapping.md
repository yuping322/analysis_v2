# 基本面因子 — 系统存量对照

> 分析日期: 2026-07-21
> 覆盖来源清单：
> - `factor_list.md`：估值(25)、盈利/质量(56)、成长(47)、盈利惊喜(3)、预期成长(3)、效率(26)、规模(4)、杠杆/风险(54)
> - `factor_list2.md`：基本面(153)、费用(9)、资产结构(32)
> 对照对象：当前 `FactorRegistry` 1320 个已注册因子（TA-Lib 关闭时的口径）。
> 重点类目：`financial`(112)、`quality`(88)、`guosheng`(53)、`growth`(7)、`valuation`(12)、`value`(1)、
> `compound`(5)、`defense_value`(8)、`barra`(20)、`events`(7)、`defense_dividend`/`portfolio_dividend`。

## 标记约定

| 标记 | 含义 |
|------|------|
| ✅ | 已有同名/等价因子，可直接使用 |
| ⚠️ | 部分覆盖：概念相近但口径/分母/剔非等有差异 |
| ❌ | 缺失，需新建 |
| 🔧 | 可用 Expression Engine / `custom_factor` 由已有分量快速组合 |

---

## 一页结论

- **估值(25)**：直接可用 ~13，部分/可组合 ~7，缺失 5（EV/EBITDA、EV/营收、股东收益率、托宾Q、周期调整PE/CAPE）。
- **盈利质量(56)**：系统 `quality`(88)+`financial`(112) 覆盖极好，直接可用 ~35，缺失多为"稳定性/长周期几何均值/学术评分"细分（EVA、C-Score、8年几何ROE/ROA 已部分有）。
- **成长(47)**：`guosheng` 的 `yoy_*` 系列 + `growth` 覆盖 YoY 主干，直接可用 ~22；缺失集中在"加速度、SUE、分析师一致预期成长、专利/员工"等。
- **效率(26)**：周转率主干齐全，直接可用 ~15；缺失为细分周转（合同负债/应收票据/商誉/投资性房产/无形资产周转）。
- **杠杆/风险(54)**：偿债+财务困境评分覆盖好（Altman/F/M/Beneish 全套齐），直接可用 ~30；缺失 O-Score、Campbell、KZ、或有负债等。
- **规模(4)**：完全覆盖。
- **费用(9)**：三费率主干齐，直接可用 ~6。
- **资产结构(32)**：占比类多数可由 `financial` 分量组合，直接可用 ~12，可组合 ~12。
- **总体缺口特征**：系统在"单点静态比率/YoY"上非常完整；缺的主要是 **(a) 学术困境/操纵评分的长尾**（O-Score/Campbell/KZ/CAPE/EVA/托宾Q）、**(b) 稳定性与长周期几何均值的时序统计**、**(c) 预期/分析师口径成长**、**(d) 专利/员工/ESG 类另类数据**。

---

## 1. 估值因子（factor_list.md，25）

| # | 因子 | 状态 | 系统对应 / 备注 |
|---|------|:---:|-----------------|
| 1 | 市盈率TTM | ✅ | `pe_ratio`(valuation)；`earnings_yield`(barra 为其倒数) |
| 2 | 市盈率剔非 | 🔧 | `adjusted_profit`/`adjusted_profit_to_total_profit` 已有扣非利润，`adjusted_profit / market_cap` 可组合 |
| 3 | 市净率 | ✅ | `pb_ratio`、`PBRATIO`(quality)、`book_to_price`(barra) |
| 4 | 市销率TTM | ✅ | `ps_ratio`；`sales_to_price_ratio`、`value_ps_inv`(倒数) |
| 5 | EV/EBITDA | ❌ | `ebitda`、`net_debt` 已有分量，但无 EV/EBITDA 比值因子；需组合 EV=市值+有息债-现金 |
| 6 | EV/营收 | ❌ | 见 list2 #131 `S/EV` 亦缺；分量齐可组合 |
| 7 | 股息率 | ✅ | `dividend_yield_ttm`、`dividend_yield_trailing`、`dividend_yield_ratio`(guosheng) |
| 8 | 自由现金流收益率 | ✅ | `fcffp`(guosheng, FCF/Price) |
| 9 | 净现金收益率 | ❌ | `cash_and_equivalents_per_share`、`net_debt` 有分量，(现金-有息债)/市值 需组合 |
| 10 | 股东收益率 | ❌ | `repurchase_intensity`(events) 仅回购一项；(分红+回购-增发)/市值 无 |
| 11 | 市净率倒数(BP) | ✅ | `bp`、`value_book_to_price` |
| 12 | 现金流市值比(CFP) | ✅ | `cfp`(guosheng)、`cash_flow_to_price_ratio`、`ocfp` |
| 13 | 营收市值比(SP) | ✅ | `sp`(guosheng)、`sales_to_price_ratio` |
| 14 | PEG | ✅ | `PEG`(financial)、`G_PER`(compound) |
| 15 | 盈利收益率(EP) | ✅ | `ep`、`value_earnings_yield`、`earnings_yield`(barra) |
| 16 | FCF/企业价值 | ⚠️ | `cfo_to_ev`(OCF/EV)、`fcffp`(FCF/Price)；FCF/EV 精确版需组合 |
| 17 | 盈利+分红收益率 | 🔧 | `ep` + `dividend_yield_ttm` 等权组合 |
| 18 | EV/EBIT | ✅ | `ebit_to_ev`(value，为其倒数，等价信息) |
| 19 | 盈利收益率增强 | 🔧 | (1/PE+1/PB+CFP)/3，三分量齐可组合 |
| 20 | 周期调整市盈率(CAPE) | ❌ | 需 10 年通胀调整 EPS 均值，无 |
| 21 | 盈利账面复合估值 | ⚠️ | `value_composite`(defense_value) 为估值综合，非精确 EP×0.5+BP×0.5 |
| 22 | HML账面市值比 | ✅ | `book_to_price`(barra)、`bp` |
| 23 | 托宾Q | ❌ | 无（总资产-无形资产 为重置成本代理，需新建） |
| 24 | 市值非线性偏离 | ✅ | `non_linear_size`(barra)、`non_linear_size_cs`、`cube_of_size` |
| 25 | 去杠杆经营现金流市值比 | ❌ | 见 list2 #47；CFO_unlevered 无，需组合(财务费用×(1-税率)加回) |

**小结**：直接可用 13，可组合/部分 7，缺失 5。

---

## 2. 盈利/质量因子（factor_list.md，56）

| # | 因子 | 状态 | 系统对应 / 备注 |
|---|------|:---:|-----------------|
| 1 | 毛利率 | ✅ | `gross_income_ratio`、`grossmargin_ratio`(gs)、`gross_income_ratio_ttm` |
| 2 | 净利率 | ✅ | `net_profit_margin_pct`、`profit_margin_ttm`、`net_profit_ratio` |
| 3 | ROE TTM | ✅ | `roe_ttm`、`roe`、`roe_ttm_ni`、`roe_pct` |
| 4 | ROA TTM | ✅ | `roa_ttm`、`roa`、`roa_parent_ttm` |
| 5 | ROIC TTM | ✅ | `roic_ttm`、`roic`、`roic_operating_ttm`、`quality_roic_ttm` |
| 6 | 经营资产回报率 | ✅ | `rnoa_ttm`(RNOA)、`operating_assets` |
| 7 | 营业利润率 | ✅ | `operating_profit_ratio`、`operating_profit_to_operating_revenue` |
| 8 | 经营现金回报率 | ✅ | `net_operate_cash_flow_to_asset` |
| 9 | 营业现金含量 | ✅ | `ocf_to_op_profit`(OCF/营业利润) |
| 10 | 资产减值占比 | 🔧 | `asset_impairment_loss_ttm` + 营业利润组合 |
| 11 | 成本收入比 | ⚠️ | `operating_cost_to_operating_revenue_ratio`(仅营业成本)；含三费版需组合 |
| 12 | 销售成本率 | ✅ | `operating_cost_to_operating_revenue_ratio` |
| 13 | 成本费用利润率 | ✅ | `total_profit_to_cost_ratio` |
| 14 | 总资产报酬率TTM | ✅ | `roa_ebit_ttm`、`ROAEBITTTM`(quality) |
| 15 | 单季度净现比 | ⚠️ | `net_operate_cash_flow_to_operate_income`(TTM口径)；单季版需组合 |
| 16 | 单位股价收益能力 | ✅ | = EP，见估值#15 |
| 17 | 现金销售比 | ✅ | `ocf_to_revenue`、`cash_rate_of_sales`、`goods_service_cash_to_operating_revenue_ttm` |
| 18 | 内在增长率 | 🔧 | ROA×资本留存率；`roa`+留存率组合 |
| 19 | 每股经营现金流 | ✅ | `net_operate_cash_flow_per_share`、`cashflow_per_share_ttm` |
| 20 | 股利支付率 | ✅ | `dividend_payout_ratio`(portfolio_dividend) |
| 21 | 股利覆盖倍数 | ✅ | `dividend_coverage`(portfolio_dividend) |
| 22 | 资本留存率 | 🔧 | 1-支付率，可由 `dividend_payout_ratio` 组合 |
| 23 | ROE稳定性 | ⚠️ | `margin_stability`(利润率稳定性) 近似；ROE 标准差专版需组合 |
| 24 | 经营现金回收率(波动) | ❌ | N期 CFROA 标准差，需时序统计 |
| 25 | 股东自由现金流占净利 | ❌ | FCFE(OCF-CapEx+净借债) 无 |
| 26 | 股东自由现金流占权益 | ❌ | 同上 |
| 27 | 股东自由现金流绝对额 | ❌ | 同上 |
| 28 | 分红占经营现金比 | 🔧 | 分红 + `net_operate_cash_flow_ttm` 组合 |
| 29 | 股利回购合计率 | ⚠️ | `dividend_yield_ttm`+`repurchase_intensity` 组合 |
| 30 | 回购力度 | ✅ | `repurchase_intensity`(events) |
| 31 | ROE峰值距今 | ❌ | 时序 argmax，需新建 |
| 32 | 8年长期ROE | ✅ | `roe_ttm_8y`(quality) |
| 33 | 8年长期ROA | ✅ | `roa_ttm_8y`(quality) |
| 34 | Fama-French盈利因子 | ✅ | `profitability`(barra)、`gross_profitability` |
| 35 | 营业利润账面价值比 | 🔧 | `operating_profit_ttm` / 净资产 组合 |
| 36 | 经济增加值(EVA) | ❌ | 无（需 NOPAT-WACC×IC） |
| 37 | 现金盈利比 | ✅ | `net_operate_cash_flow_to_operate_income`；`cash_earnings_to_price_ratio` 同族 |
| 38 | 盈余波动率 | ⚠️ | `margin_stability` 近似；EPS/净利/ROE 标准差专版需组合 |
| 39 | 盈利持续性 | ❌ | 单季环比为正次数计数，需新建 |
| 40 | 毛利率稳定性 | ⚠️ | `margin_stability`；毛利率 CV 专版需组合 |
| 41 | 盈利加速 | ❌ | 净利同比增速差，见成长#26 加速度族 |
| 42 | 应计异象 | ✅ | `ACCRUAL`、`ACCA`、`TATA`、`defense_accrual_proxy` |
| 43 | Novy-Marx毛利率(滞后) | ⚠️ | `gross_profitability`(GP/A)；滞后分母版需组合 |
| 44 | 会计稳健性C-Score | ❌ | Basu(1997) 模型，无 |
| 45 | 操纵嫌疑M-Score | ✅ | `M_SCORE`(quality，Beneish 8 指标) |
| 46 | 毛利总资产比 | ✅ | `gross_profitability`、`grossprofit_assets`(gs) |
| 47 | 盈利质量综合得分 | ⚠️ | `dim_quality`、`defense_quality_raw`、`rfscore7` 同族；精确公式需组合 |
| 48 | 毛利率长期稳定性 | ⚠️ | `DEGM_8y`(8年毛利率变化) 相关；mean/std 版需组合 |
| 49 | 净经营资产率 | ⚠️ | `operating_assets`、`networkcap_assets` 分量齐；NOA/滞后资产需组合 |
| 50 | 营运资本应计率 | ✅ | `ACCA`、`ACCRUAL`(营运资本应计口径) |
| 51 | 毛利率变化因子 | ✅ | `DEGM`、`degm_ttm`(毛利率同比变化) |
| 52 | EBIT资产比 | ✅ | `roa_ebit_ttm`、`ROAEBITTTM` |
| 53 | GP/A毛利润资产比 | ✅ | `gross_profitability`、`grossprofit_assets` |
| 54 | ROIC环比变动(QoQ) | ⚠️ | `roic_ttm` 有，环比差 `DELTA_*` 族思路，需组合 |
| 55 | 股东盈余市值比 | ❌ | 股东盈余(Buffett owner earnings) 无 |
| 56 | 季度ROIC | ⚠️ | `roic`、`roic_ttm`；单季扣非口径需组合 |

**小结**：直接可用 ~30，部分/可组合 ~18，缺失 8（EVA、C-Score、FCFE 三项、盈利持续性、ROE峰值、股东盈余、CFROA波动）。

---

## 3. 成长因子（factor_list.md，47）

系统主干在 `guosheng` 的 `yoy_*`（同比）系列与 `growth` 类。

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 营业收入增速 | ✅ | `yoy_or`/`yoy_or_q`、`revenue_growth`、`sales_growth`、`inc_revenue_yoy` |
| 2 | 归母净利润增速 | ✅ | `yoy_np`/`yoy_np_q`、`earnings_growth`、`np_parent_growth` |
| 3 | 营业利润增速 | ✅ | `yoy_op`/`yoy_op_q`、`inc_op_profit_yoy`、`operating_profit_growth_rate` |
| 4 | 经营现金流净额增速 | ✅ | `yoy_ocf`/`yoy_ocf_q`、`net_operate_cashflow_growth_rate` |
| 5 | 自由现金流增速 | ❌ | FCF 增速无（FCF 本身未注册） |
| 6 | 总资产增速 | ✅ | `yoy_total_assets`、`total_asset_growth_rate` |
| 7 | 净资产增速 | ✅ | `yoy_tot_equity`、`net_asset_growth_rate` |
| 8 | 固定资产增速 | 🔧 | `fixed_asset_ratio` + 时序差组合 |
| 9 | 研发费用增速 | 🔧 | `development_expenditure` + YoY 组合 |
| 10 | 毛利增长 | 🔧 | `gross_profit_ttm` + YoY |
| 11 | ROE增速 | ✅ | `yoy_roe` |
| 12 | ROA增速 | 🔧 | `roa` + YoY（`yoy_roe` 有 ROA 版需组合） |
| 13 | 三费增速 | 🔧 | 三费分量 + YoY |
| 14 | 总成本增速 | 🔧 | `total_operating_cost_ttm` + YoY |
| 15 | 税费增速 | 🔧 | `operating_tax_to_operating_revenue_ratio_ttm` 相关 |
| 16 | 经营现金流入同比 | 🔧 | 现金流分量 |
| 17 | 经营现金流出同比 | 🔧 | 同上 |
| 18 | 商誉占比增速 | 🔧 | 商誉占比(资产结构#6/7) + YoY |
| 19 | 固定资产占比增速 | 🔧 | `fixed_asset_ratio` + YoY |
| 20 | 无形资产占比增速 | 🔧 | `intangible_asset_ratio` + YoY |
| 21 | 投资性房产占比增速 | ❌ | 无投资性房产字段桥接 |
| 22 | 利润总额增长率 | ✅ | `total_profit_growth_rate` |
| 23 | 筹资现金流增长率 | ✅ | `financing_cash_growth_rate` |
| 24 | EPS增速 | ✅ | `yoy_eps`/`yoy_eps_q` |
| 25 | 营业收入加速度 | ❌ | 同比增速差，需时序二阶 |
| 26 | 归母净利加速度 | ❌ | 同上（另见 list2 #121 净利加速动量） |
| 27 | 利润留存增长率 | 🔧 | 留存率×ROE 组合 |
| 28 | 投资资产比 | ⚠️ | CapEx/总资产；`fixed_asset_ratio` 相关，专版需组合 |
| 29 | 标准化意外盈余SUE | ✅ | `sue`(financial)、`SUE`；见盈利惊喜#1 |
| 30 | 真实超预期SUE_I | ⚠️ | `performance_surprise`(events) 近似 |
| 31 | 业绩偏离度EBIAS | ⚠️ | `performance_surprise` 近似 |
| 32 | 盈余公告跳空收益 | ❌ | 公告事件×次日收益，无（见 list1 情绪#76） |
| 33 | 资产增长率异象 | ✅ | `total_asset_growth_rate`、`yoy_total_assets` |
| 34 | 季度异常毛利率 | ⚠️ | `DEGM`、`degm_ttm` 相关；标准化版需组合 |
| 35 | 单季ROA同比变动 | ⚠️ | `DELTA_ROA1`/`DELTA_ROA2`(quality) 相关 |
| 36 | 一致预期PEG | ❌ | 需分析师一致预期，无（commercial 层另有） |
| 37 | 稀释EPS同比(TTM) | ✅ | `yoy_eps`(近似)；摊薄版见 list2 #75 |
| 38 | 年度员工总数增长率 | ❌ | 无员工数据桥接 |
| 39 | 创新研发强度及产出 | ❌ | 需专利数据 |
| 40 | 预期市盈率调整幅度 | ⚠️ | `predicted_earnings_to_price_ratio` 相关 |
| 41 | PEG-DY比率 | 🔧 | `PEG` + `dividend_yield_ttm` 组合 |
| 42 | 60日EP变动 | 🔧 | `ep` 时序差组合 |
| 43 | 质量增长动量 | ⚠️ | `growth_composite`/`growth_composite_z` 相关 |
| 44 | 季度同比销售增长率 | ✅ | `yoy_or_q` |
| 45 | TTM有形资本回报率环比增长 | ❌ | ROTC 环比，无 |
| 46 | 单季净利同比增速 | ✅ | `yoy_np_q` |
| 47 | 每股净资产同比增速 | ✅ | `yoy_bps`、`yoy_orps` 同族 |

**小结**：直接可用 ~22，可组合 ~15，缺失 ~10（FCF增速、加速度族、员工/专利、一致预期成长、盈余跳空、ROTC）。

---

## 4. 盈利惊喜（3）与预期成长（3）

| 来源 | # | 因子 | 状态 | 系统对应 |
|------|---|------|:---:|----------|
| 盈利惊喜 | 1 | 标准化未预期盈余(SUE) | ✅ | `sue`、`SUE` |
| 盈利惊喜 | 2 | 标准化未预期营收(SURE) | ❌ | 无营收版 SUE |
| 盈利惊喜 | 3 | 盈利惊喜标准化(按市值) | ⚠️ | `performance_surprise`(events) 近似 |
| 预期成长 | 1 | 预期ROE成长 | ⚠️ | `analyst_eps_growth`、`consensus_*`(sentiment) 相关；ROE 版需组合 |
| 预期成长 | 2 | 预期ROE调整 | ⚠️ | `consensus_eps_revision_5d/20d` 为 EPS 版 |
| 预期成长 | 3 | 预期营收修正 | ⚠️ | `consensus_*` 为 EPS/覆盖/分歧修正，营收版需组合 |

> 说明：分析师一致预期的完整体系在旁挂 `commercial/analyst_forecast_factors.py`（未默认注册进主 Registry），如需 ROE/营收口径可从该层桥接。

---

## 5. 效率因子（factor_list.md，26）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 总资产周转率 | ✅ | `total_asset_turnover`、`asset_turnover`、`asset_turnover_ttm` |
| 2 | 存货周转率 | ✅ | `inventory_turnover`、`inventory_turnover_rate` |
| 3 | 存货周转天数 | ✅ | `inventory_turnover_days`、`inventory_turnover_days_q` |
| 4 | 应收账款周转率 | ✅ | `account_receivable_turnover` |
| 5 | 应收账款周转天数 | ✅ | `account_receivable_turnover_days` |
| 6 | 应付账款周转率 | ✅ | `accounts_payable_turnover_rate` |
| 7 | 应付账款周转天数 | ✅ | `accounts_payable_turnover_days`、`quality_accounts_payable_turnover_days` |
| 8 | 固定资产周转率 | ✅ | `fixed_assets_turnover_rate` |
| 9 | 固资加在建周转率 | ❌ | 无(固定+在建)分母版 |
| 10 | 合同负债周转率 | ❌ | 无合同负债字段桥接 |
| 11 | 应收票据周转率 | ❌ | 无应收票据独立周转 |
| 12 | 存货占比 | ✅ | 见资产结构#3 |
| 13 | 商誉周转 | ❌ | 无 |
| 14 | 投资性房产周转 | ❌ | 无 |
| 15 | 无形资产周转 | ❌ | 无 |
| 16 | 流动资产周转率 | ✅ | `current_asset_turnover_rate` |
| 17 | 股东权益周转率 | ✅ | `equity_turnover_rate` |
| 18 | 经营资产周转率 | ⚠️ | `operating_assets` 有，周转比需组合 |
| 19 | 资本开支折旧比 | ❌ | CapEx/D&A 无 |
| 20 | 研发强度 | 🔧 | `development_expenditure`/`operating_revenue_ttm` 组合 |
| 21 | 人力资本效率 | ❌ | 无员工数据 |
| 22 | 净运营资本周转率 | ⚠️ | `net_working_capital` 有，周转比需组合 |
| 23 | 经营性资产效率 | ⚠️ | `operating_assets` 有，效率比需组合 |
| 24 | 固定资产现金回收率 | 🔧 | `net_operate_cash_flow_ttm`/固定资产 组合 |
| 25 | 营运资本变动率 | ⚠️ | `net_working_capital` + 时序差；见 list2 #153 |
| 26 | 资产周转率变化 | ✅ | `DELTA_TURN`、`DELTA_CATURN`(quality) |

**小结**：直接可用 ~14，可组合 ~5，缺失 ~7（细分周转 + 人力/研发效率）。

---

## 6. 规模因子（factor_list.md，4）— 完全覆盖

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 总市值 | ✅ | `market_cap`、`capitalization`、`size`(barra) |
| 2 | 流通市值 | ✅ | `circulating_market_cap`、`circulating_cap` |
| 3 | 对数市值 | ✅ | `natural_log_of_market_cap` |
| 4 | 对数自由流通市值 | ⚠️ | `natural_log_of_market_cap`(总市值口径)；自由流通版需组合 |

---

## 7. 杠杆/风险因子（factor_list.md，54）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 资产负债率 | ✅ | `debt_to_asset_ratio`、`debt_asset_ratio`(gs) |
| 2 | 流动比率 | ✅ | `current_ratio`、`current_ratio_gs` |
| 3 | 速动比率 | ✅ | `quick_ratio`、`super_quick_ratio` |
| 4 | 权益乘数 | ✅ | `MLEV`、`market_leverage`、`leverage`(barra) |
| 5 | 净债务/EBITDA | 🔧 | `net_debt` + `ebitda` 组合 |
| 6 | 现金比率 | ✅ | `cash_to_current_liability` |
| 7 | 经营现金流负债比 | ✅ | `net_operate_cash_flow_to_total_liability` |
| 8 | 现金流动负债比 | ✅ | `net_operate_cash_flow_to_total_current_liability` |
| 9 | 股东权益比率 | ✅ | `equity_ratio` |
| 10 | 股东权益固定资产比 | ✅ | `equity_to_fixed_asset_ratio` |
| 11 | 非流动负债总资产比 | ✅ | `long_term_debt_to_asset_ratio`、`long_debt_to_asset_ratio` |
| 12 | 有形净值债务率 | ✅ | `debt_to_tangible_equity_ratio` |
| 13 | 财务杠杆指数 | 🔧 | ROE/ROA 组合 |
| 14 | 企业的市场杠杆 | ✅ | `market_leverage`、`MLEV` |
| 15 | 已获利息倍数 | ✅ | `net_interest_expense`、`interest_carry_current_liability` 相关；利息保障见 #45 |
| 16 | PiotroskiF | ✅ | `F_SCORE`、`rfscore7`、`rfscore7_pb10` |
| 17 | Sloan应计率 | ✅ | `ACCRUAL`、`ACCA`、`TATA` |
| 18 | 存货应收比 | 🔧 | 存货/应收 分量组合 |
| 19 | 减值吸收能力 | 🔧 | `asset_impairment_loss_ttm` 组合 |
| 20 | 利润波动率 | ⚠️ | `margin_stability` 近似 |
| 21 | 毛利率波动率 | ⚠️ | `margin_stability`、`DEGM_8y` 相关 |
| 22 | 杠杆波动 | ⚠️ | `DELTA_LEVER`(杠杆变动) 相关；波动版需组合 |
| 23 | 现金充足率 | ✅ | `cash_to_current_liability`、`moneycap_assets` |
| 24 | 现金短债缺口 | 🔧 | 货币资金-流动负债 组合 |
| 25 | 经营现金缺口 | 🔧 | `net_operate_cash_flow_ttm`-净利 组合 |
| 26 | 现金流利润偏离 | ✅ | `net_operate_cash_flow_to_operate_income` |
| 27 | 现金流与收入匹配 | ✅ | `goods_service_cash_to_operating_revenue_ttm` |
| 28 | 应收质量 | 🔧 | 应收/营收 组合 |
| 29 | 应收占营收变动 | ⚠️ | `DSRI`(quality, 应收指数) 近似 |
| 30 | 收入确认风险 | 🔧 | 营收同比-销售收现同比 组合 |
| 31 | 成本结转风险 | 🔧 | 营业成本同比-营收同比 组合 |
| 32 | 费用操纵嫌疑 | 🔧 | 三费同比-营收同比 组合 |
| 33 | 经营性应计率 | ✅ | `ACCA`、`ACCRUAL` |
| 34 | 营业外收支占比 | ✅ | `net_non_operating_income_to_total_profit`、`non_operating_net_profit_ttm` |
| 35 | 资产减值净资产比 | 🔧 | `asset_impairment_loss_ttm`/净资产 组合 |
| 36 | 应付股利压力 | ❌ | 无应付股利字段 |
| 37 | 现金波动率 | ❌ | 货币资金标准差，需时序统计 |
| 38 | 经营现金短债覆盖波动 | ❌ | 同上 |
| 39 | 应收账款指数 | ✅ | `DSRI`(Beneish DSRI) |
| 40 | 毛利率指数 | ✅ | `GMI`(Beneish GMI) |
| 41 | 营业收入指数 | ✅ | `SGI`(Beneish SGI) |
| 42 | 销售管理费用指数 | ✅ | `SGAI`(Beneish SGAI) |
| 43 | 现金流资产回报率差 | 🔧 | CFROA-ROA 组合 |
| 44 | Altman破产风险 | ✅ | `altman_z`(quality) |
| 45 | 利息保障倍数(EBIT) | ⚠️ | `net_interest_expense`、`ebit` 分量齐，比值需组合 |
| 46 | 利息覆盖倍数(EBITDA) | 🔧 | `ebitda`/利息 组合 |
| 47 | Beneish操纵概率综合 | ✅ | `M_SCORE`(完整 8 指标)；分量 `DSRI/GMI/AQI/SGI/DEPI/SGAI/TATA/LVGI` 全齐 |
| 48 | 债务期限结构 | ⚠️ | `long_term_debt_ratio`、`current_liab_ratio`(gs) 相关 |
| 49 | 或有负债风险 | ❌ | 无担保/诉讼数据 |
| 50 | 经营杠杆 | 🔧 | (营收-成本-三费)/营业利润 组合 |
| 51 | 总负债权益比 | ✅ | `debt_to_equity_ratio` |
| 52 | O-Score财务困境 | ❌ | 无 Ohlson O-Score |
| 53 | Campbell财务困境 | ❌ | 无 |
| 54 | KZ融资约束指数 | ❌ | 无 Kaplan-Zingales |

**小结**：直接可用 ~30，可组合 ~15，缺失 ~7（O-Score、Campbell、KZ、或有负债、应付股利压力、现金/覆盖波动）。Beneish/Altman/Piotroski 全套已齐是亮点。

---

## 8. 费用因子（factor_list2.md，9）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 三费率 | 🔧 | `sale_expense_ttm`+`administration_expense_ttm`+`financial_expense_ttm` 组合 |
| 2 | 销售费用率 | ✅ | `sale_expense_to_operating_revenue` |
| 3 | 研发费用率 | 🔧 | `development_expenditure`/营收 |
| 4 | 税费率 | ✅ | `operating_tax_to_operating_revenue_ratio_ttm` |
| 5 | 费用弹性 | 🔧 | 费用YoY/营收YoY |
| 6 | 费用毛利比 | 🔧 | 三费/毛利 组合 |
| 7 | 营业收入三费差率 | 🔧 | (营收-成本-三费)/营收 组合 |
| 8 | 财务费用率 | ✅ | `financial_expense_rate`、`fina_exp_ratio`、`safexp_operrev`(gs) |
| 9 | 管理费用率 | ✅ | `admin_expense_rate`、`adm_exp_ratio`(gs) |

**小结**：直接可用 4，可组合 5，缺失 0。

---

## 9. 资产结构因子（factor_list2.md，32）

| # | 因子 | 状态 | 系统对应 |
|---|------|:---:|----------|
| 1 | 固定资产占比 | ✅ | `fixed_asset_ratio`、`fix_ratio`(gs) |
| 2 | 无形资产占比 | ✅ | `intangible_asset_ratio` |
| 3 | 存货占资产比 | 🔧 | 存货/总资产 组合 |
| 4 | 应收占资产比 | 🔧 | 应收/总资产 组合 |
| 5 | 货币资金占比 | ✅ | `moneycap_assets`、`currency_ratio`(gs) |
| 6 | 商誉占比 | ❌ | 无商誉字段桥接 |
| 7 | 商誉占净资产 | ❌ | 同上 |
| 8 | 流动资产占比 | 🔧 | 流动资产/总资产 组合 |
| 9 | 非流动资产占比 | ✅ | `non_current_asset_ratio` |
| 10 | 投资性房产占比 | ❌ | 无字段桥接 |
| 11 | 使用权资产占比 | ❌ | 无字段 |
| 12 | 金融资产占比 | 🔧 | `financial_assets`/总资产 组合 |
| 13 | 少数股东权益占比 | ❌ | 无少数股东权益字段 |
| 14 | 无形资产占净资产 | 🔧 | `intangible_asset_ratio` 变分母 |
| 15 | 其他综合收益占净资产 | ❌ | 无 |
| 16 | CAPEX率 | 🔧 | CapEx/营收（现金流分量） |
| 17 | CAPEX经营现金比 | 🔧 | CapEx/OCF |
| 18 | 固定资产增长率 | 🔧 | `fixed_asset_ratio` + 时序差 |
| 19 | 固定资产更新率 | ❌ | 需固定资产原值明细 |
| 20 | 无形资产增长率 | 🔧 | `intangible_asset_ratio` + 时序差 |
| 21 | 商誉增长率 | ❌ | 无商誉 |
| 22 | 研发支出占比 | 🔧 | `development_expenditure`/营收 |
| 23 | 研发支出资本化率 | ❌ | 需资本化/费用化拆分 |
| 24 | 使用权资产杠杆 | ❌ | 无使用权资产 |
| 25 | 长投收益率 | ⚠️ | `invest_income_associates_to_total_profit` 相关 |
| 26 | 资产轻重程度 | 🔧 | (固定+存货)/营收 组合 |
| 27 | 资本支出回报率 | 🔧 | 营收YoY/CapEx |
| 28 | 资本支出强度同比 | 🔧 | (CapEx/营收) YoY |
| 29 | 资产减值率 | 🔧 | `asset_impairment_loss_ttm`/营收 |
| 30 | 资产结构稳定性 | ⚠️ | 流动资产占比稳定性，需时序 |
| 31 | 非流动资产比率 | ✅ | `non_current_asset_ratio` |
| 32 | 长期借款总资产比 | ✅ | `long_term_debt_to_asset_ratio`、`long_debt_to_asset_ratio` |

**小结**：直接可用 ~8，可组合 ~14，缺失 ~10（商誉/投资性房产/使用权/少数股东/其他综合收益 等需字段桥接）。

---

## 10. 基本面因子（factor_list2.md，153）— 覆盖概览

该 153 条与前述"盈利质量/成长/杠杆/效率/费用"高度重叠，另含**每股系列、行业专用（银行/保险/券商）、专利、公司治理、分析师一致预期、标准化异常变动**等。按主题归并：

| 主题子集 | 覆盖 | 系统对应 / 说明 |
|----------|:---:|-----------------|
| 每股系列（EPS/BPS/每股营收/现金流/资本公积/未分配利润…，#1-11,76,81,89,108,116） | ✅ 大多 | `eps`/`eps_ttm`、`bps`、`net_asset_per_share`、`operating_revenue_per_share*`、`operating_profit_per_share*`、`cashflow_per_share_ttm`、`capital_reserve_fund_per_share`、`surplus_reserve_fund_per_share`、`retained_earnings_per_share`、`cash_and_equivalents_per_share`；扣非/摊薄每股需组合 |
| EBIT/EBITDA/净债务/净运营资本/经营性资产负债（#27-34,80,147,148） | ✅ | `ebit`、`ebitda`、`net_debt`、`net_working_capital`、`operating_assets`、`operating_liability`、`financial_assets`、`financial_liability`、`ebit_to_ev` |
| 银行/保险/券商专用（净息差/存贷比/资本充足率/赔付率/综合成本率…，#12-26） | ❌ | 系统无行业专用财报科目桥接，**整块缺失** |
| 单季度同比变动族（营业利润率/成本率/毛利率/净利率/ROA/税费…，#38-39,59,135-140,151-152） | ⚠️ | `DELTA_*`(quality)、`yoy_*_q`(gs) 覆盖主干；具体单季标准化版需组合 |
| 标准化异常变动族（预收/资本支出/金融负债/存货/营业利润…，#40-42,53,86,100-101,133,142-143） | ⚠️ | `SGI`/`DSRI` 等 Beneish 相关；多数需按公式组合 |
| 应计质量族（应计比率/修正琼斯/非操纵应计，#43,44,50,113,146） | ✅/⚠️ | `ACCRUAL`/`ACCA`/`TATA` 覆盖应计；修正琼斯回归残差版缺 |
| 去杠杆估值族（去杠杆现金流市值比/账面市值比/EV销售比，#47,52,107,124,131） | ❌ | 均缺 unlevered 版，需组合 |
| ROIC/ROTC/ROE 变体（#49,59,109-110,114,129-130,147） | ✅ 大多 | `roic*`、`rnoa_ttm`、`roe_ttm*`、`roa_*`；有形资本回报率 ROTC 缺 |
| 现金流覆盖/含量族（#55-57,117,123,125,132,149） | ✅ 大多 | `net_operate_cash_flow_to_*`、`ocf_to_revenue`、`cash_rate_of_sales` |
| 债务/负债市值比族（#48,63,71-73,104-106,148） | ✅/🔧 | `debt_to_equity_ratio`、`long_term_debt_ratio`；市值口径需组合 |
| 专利族（专利寿命/权利要求/审查周期，#46,60,98,119） | ❌ | 无专利数据源 |
| 公司治理/股东（治理评分/股东权利/集中度/户数，#62,68,82-83,120） | ⚠️ | `shareholder_count_change`(events) 部分；治理评分/集中度缺 |
| 分析师一致预期（ROE/PE倒数/BM/盈利超预期，#64-66,74,77,90,113,141-143） | ⚠️ | `sue`、`performance_surprise`、`consensus_*`(sentiment) 部分；一致预期财务比率在 commercial 层 |
| 上市时长/发行股本（#79,95,144,63,86） | ⚠️ | `restricted_unlock_impact`(events) 相关；发行股本增长率见 list1 情绪#52 |
| 其他（有效税率/研发市值比/内生无形资产/劳动效率，#97,127,99,102,103,115,121-122,128） | ⚠️/❌ | 有效税率可组合；研发市值比 `development_expenditure`/市值 组合；内生无形/劳动效率缺 |

**基本面 153 总体**：直接可用 ~70，可组合 ~40，缺失 ~43（行业专用财报 15 + 专利 4 + 治理/内生无形/去杠杆估值/ROTC 等）。

---

## 附录：数据来源

所有 ✅/🔧 项均可由现有本地表满足：
`finance_indicators`(ROE/ROA/周转/负债率)、`income`(营收/利润)、`balancesheet`(资产/负债/权益)、
`cashflow`(OCF/CapEx)、`stock_valuation`(PE/PB/PS/PCF/市值/股息率)、`dividend`(分红明细)。
缺失项主要卡在**未桥接的财报明细科目**（商誉、投资性房产、使用权资产、少数股东权益、合同负债、
应收票据、行业专用科目）与**另类数据**（专利、员工、公司治理、担保诉讼）。
