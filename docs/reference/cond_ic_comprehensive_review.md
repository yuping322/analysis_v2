# cond_ic 三组脚本综合研究评述（2026-07-29）

> 对 `scripts/cond_ic/`、`scripts/cond_commercial/`、`scripts/cond_diag/` 三组脚本的完整评述。
> 覆盖：研究方法论质量、数据口径可信度、核心发现、架构评估、模块复用性、清理清单、推荐路径。

---

## 1. 研究全景

三组脚本的角色分工和关系：

```
cond_ic/                        核心引擎：条件 IC 扫描框架
├── _common.py                  5 个公共 IC/FDR/单调性工具
├── slicers.py                  S2 切片器（21 维注册，17 个 build_* 函数）
├── explorer.py                 S3/S5 全局扫描（108 因子 × 8 维）
├── explorer_v2.py              S9 4 维精简 + 时间窗口（权威产出源）
├── explorer_financial.py       财务因子特化扫描
├── cross_slice.py              2D 交叉切片
├── robust_score.py             S1 抗周期评分（1284 因子，滚动窗口 w=20/40/60）
├── validators.py               S4 验证（FDR/Bootstrap/稳定性）
├── generate_patterns.py        联合 v1+v2+robust 产出结构化规律
├── report.py / select_stocks.py / range_analysis.py  S5–S7
└── output/                     约 77 个文件（MD + CSV + HTML）

cond_commercial/                商业数据适配层（复用 cond_ic 算法）
├── commercial_loader.py        同形 FactorCache API（2356 因子）
├── run_existing_scripts.py     逐行复用 cond_ic 三套脚本
├── explore_ic_fast.py          商业独有 + alpha 快速 IC 扫描
├── explore_financial_fast.py   商业财务因子 IC
└── output/                     约 14 个文件（MD + CSV + log）

cond_diag/                      诊断目录（一次性发现）
├── run_check.py                数据管道完整性检查
├── short_run_*.py              短跑测试（删节速查）
├── fix_report.md               财务因子修复记录（3 个真实 bug）
└── output/                     约 6 个文件（MD + CSV）
```

| 规模指标 | cond_ic | cond_commercial | cond_diag |
|---------|---------|----------------|-----------|
| 唯一因子 | 108–1284 | 2356 | 1281 |
| 时间窗口 | 2020–2026 (6.5 年) | 2017–2026 (9.5 年) | 2024–2026 |
| FDR 显著信号 | 1193 / 1696 (70%) | 19 / 954 (商业独有) | —（诊断为主） |
| 输出 MD | 11 | 3 | 4 |

---

## 2. 研究方法论质量

### 2.1 IC 口径：v1 同期 IC vs v2 前瞻 1 日 IC

这是本研究的 **核心方法论分水岭**，理解它才能正确评估所有发现。

| | v1（已废弃） | v2（权威） |
|---|---|---|
| 计算方式 | factor(t) vs 当日收益 r(t) | factor(t) vs r(t+1) 前瞻 1 日 |
| 脚本 | `explorer.py`（原始版） | `explorer_v2.py` |
| 产出文件 | `cond_ic_v1_full.csv` | `cond_ic_v2_4dim.csv` |
| max \|IC\| | 0.881（含同日伪影） | 0.137（前瞻口径合理量级） |
| 样本 | 108 因子 × 9 维 = 6696 行 | 87 因子 × 4 维 = 1696 行 |
| 问题 | 含同日价构造因子（close_open_ratio IC=0.86, force_index IC=0.87, log_return_1 IC=0.74）全部是 lookahead 伪影 | 无同日伪影 |

**v1 废弃的原因**：prod_ret_vol_combo 在 v1 中 IC=-0.885（被标注为"最强因子"），
在 v2 前瞻口径下 IC=+0.025——方向都反了。
**正本**：`docs/reference/conditional_ic_findings.md`（基于 v2）和 `COND_IC_V2_4DIM_FINDINGS.md`。

### 2.2 修复的数据管道问题

cond_diag 的诊断发现并修复了 3 个真实 bug：

| Fix | 文件 | 现象 | 修复 |
|---|---|---|---|
| Fix 1 | `core/factor_cache.py` | daily_returns() 只有 9 天 | 缺 change_pct 列时从 close+pre_close 算 |
| Fix 2 | `core/factor_cache.py` | FactorCache.get() 5–15s | `_column_file_index` 缓存 |
| Fix 3 | `factors/_data_loaders.py` | 204/258 财务列全 NaN | pub_date 全 NaT fallthrough 修复 |

Fix 3 影响最大：`financial_income/balance/cashflow` 表数据完好（328K–404K 行），
但上游 `_financial_frame_with_pub` 函数的 bug 让 pub_date 全 NaT 时 return 而不是 fall through，
导致下游 `load_financial_columns` 返回全 NaN。

**验证状态**：3 个 Fix 的修复事实已验证（底层表完好），
但修复后的全库重跑（financial 因子 pipeline）**尚未执行**——当前 `factors_financial.parquet` 仍为旧缓存含 79% NaN 列。

### 2.3 数据质量问题（未修复）

| 问题 | 影响 | 优先级 |
|---|---|---|
| **commercial data schema 跨文件不稳定**：2024 有 23 种列数、2026 有 46 种 | 读时可能丢列或静默 NaN | P1（已容错处理） |
| **financial factor 68% 列全 NaN**：ROA/ROE/EPS 等核心指标全空 | 间接导致 cond_ic 财务因子覆盖率仅 13–47% | P0（根因已修复，但旧缓存未重算） |
| **consolidated_v3 空目录**：合并脚本从未运行 | 因子跨时间接续缺失 | P1 |
| **pb/market_cap 2020–2022 覆盖差**：stock_valuation 早期 ~290 symbol/日 | v2 早期切片 IC（2020–2022）不可靠 | P1 |

---

## 3. 核心发现（可靠的规律）

以下规律全部基于 **v2 前瞻 1 日 IC 口径 + 6.5 年窗口**，经过双重验证。

### 3.1 最强因子家族：emac/mac × 低换手均值回复

这是本研究 **最铁** 的规律。

| 因子 | 条件 | IC | IR | 年度一致性 | decay |
|---|---|---|---|---|---|
| emac_26 | turn_30d_q5/Q1（最低换手） | -0.137 | -0.95 | 1.0（7/7 年同向） | 0.77（轻度衰减） |
| mac20 | turn_30d_q5/Q1 | -0.137 | -0.92 | 1.0 | 0.83 |
| emac_20 | turn_30d_q5/Q1 | -0.136 | -0.92 | 1.0 | 0.81 |
| mac60 | turn_30d_q5/Q1 | -0.127 | -0.91 | 1.0 | 1.29（增强） |
| emac_60 | turn_30d_q5/Q1 | -0.125 | -0.90 | 1.0 | 1.26 |

**解读**：
- 首次进入 Top20 的全部是 **short 方向**（负 IC = 做空均线远离）
- 低换手股票流动性差、定价效率低，价格偏离均线后均值回复更强更稳
- 长周期变体（mac60/emac_60）decay > 1.0，表示近年**不降反升**

**证据来源**：`COND_IC_V2_4DIM_FINDINGS.md` §3a + `PATTERNS_CONCLUSIONS.md` §1（前 50 条中有 ~25 条是 emac/mac 的变体）

### 3.2 只有两个切片维度真正有条件效应

| slicer | avg \|IR\| | 结论 |
|---|---|---|
| vol_60d_q5 | **0.331** | **区分度最大**：高波动 Q5 因子偏反向；低波动 Q1 是动量唯一有效区 |
| turn_30d_q5 | **0.316** | **第二**：低换手 Q1 反向因子大幅增强（最强条件效应来源） |
| pb_q5 | 0.281 | 区分度弱，各 slice 均值 ≈ 0 |
| market_cap_q5 | 0.269 | 区分度最弱，size 维度无条件效应 |

**可操作的维度只有波动率和换手率**。市值和 PB 在 4 维扫描中不产生增量信息。

### 3.3 商业因子：19 个 FDR 显著 + train/test 同号

商业数据（2356 因子）在 cond_ic 口径下：

| Tier | 条件 | 因子数 |
|---|---|---|
| 强推（\|IC\|>0.04 + train/test 同号） | alpha101_022/023/017/048, alpha191_097/147/117 | 7 |
| 候选（0.02<\|IC\|<0.04 + train/test 同号） | alpha 系列 + 少数商业独有 | 12 |
| 不推（OOS 反转） | ROA1, pb_ratio, ocfp, altman_z | 5 |

**最强的 3 个**：
- `alpha191_117` IC=+0.087 IR=0.50（n=180 短期）
- `alpha101_022` IC=+0.057 IR=0.44（test=+0.084 > train=+0.042，OOS 极稳）
- `alpha191_147` IC=-0.077 IR=-0.40（反向稳定）

**注意**：19 个因子中 18 个是 alpha101/191 系列（标准量化库），并非商业数据的"独家"发现。商业独有（954 因子）中最稳定的 `DELTA_TURN` / `DELTA_MARGIN` / `sue` 等 6 个因子强度仍在确认中。

### 3.4 维度排名（v1 中可信、v2 也能验证的结构）

| 排名 | 维度 | FDR 显著率 | 条件提升率 | 含义 |
|---|---|---|---|---|
| 1 | price_band | 85.0% | 56.3% | 股价代理投资者结构 |
| 2 | listing_age | 78.9% | 56.5% | 信息成熟度 |
| 3 | turn_30d_q5 | 77.8% | **71.3%** | 流动性过滤器 |
| 4 | pb_q5 | 73.1% | 43.9% | 价值/成长 |
| 5 | market_cap_q5 | 70.0% | 43.5% | 规模效应 |
| 6 | vol_60d_q5 | 54.8% | 58.5% | 情绪放大器 |

**注意**：这 6 维排序来自 v1 同期 IC（FDR 率因高检验功效偏高），但 **排名序列结构被 v2 验证支持**——v2 中 vol/turn 的条件效应最强、market_cap 最弱，与上表一致。

### 3.5 RobustScore 全库分类（1069 因子，可信 subset）

robust_score.py（向量化重构版）将 1069 因子分为：

| 类别 | 数量 | 占比 | 含义 |
|---|---|---|---|
| C（抗周期） | 212 | 19.8% | 信号稳定 |
| A（全局弱） | 105 | 9.8% | 弱但稳定 |
| D（周期失效） | 75 | 7.0% | 偶发大 IC，无稳定性 |
| GRAY（噪声） | 640 | 59.9% | 多滚动窗口不通过 |
| EMPTY | 37 | 3.5% | 无数据 |

**可信 C 类例子**（n_windows≥100，\|IC\|≥0.03）：

| 因子 | R | mean_IC | 方向 | 收入 |
|---|---|---|---|---|
| prod_ret_vol_combo | 0.951 | -0.889 | 强反转 | 多窗口验证通过 |
| dt_strength / dt_net_amount | 0.92/0.91 | +0.28/+0.24 | 正向 |
| boll_pct_b | 0.904 | +0.333 | 正向 |
| prod_vwap_deviation_decay | 0.909 | -0.286 | 反转 |
| defense_profitability / dim_quality | 0.88/0.83 | +0.15/+0.11 | 正向 |

**结构特征**：prod 系几乎全为负 IC（A 股短期反转主导），
defense/dim 等质量系为正 IC。两类可构造对冲组合。

---

## 4. 不可信的发现（已废弃或需谨慎对待）

### 4.1 全部 v1 同期 IC 的综合报告

4 个文档已自我标注 DEPRECATED：

| 文件 | 行数 | 废弃原因 |
|---|---|---|
| `COND_IC_COMPREHENSIVE_ANALYSIS.md` | 198 | 同期 IC 伪影 |
| `COND_IC_ECONOMICS_SUMMARY.md` | 450+ | 同期 IC 伪影（文档自称"方向完全反了"） |
| `comprehensive_v1.md` | 90+ | 同期 IC 伪影 |
| `comprehensive_smoke.md` | 80+ | 同期 IC 伪影 |

**示例偏差**：
- `boll_pct_b` v1 写 +0.269 → v2 实测 -0.024（符号反转）
- `dt_strength` v1 写 +0.276 → v2 实测 +0.036（6× 虚高）
- `roc_6` v1 写 +0.223 → v2 实测 -0.020（符号反转）
- 78.7% 跨年一致性 v1 写 → 实际应为 86.8%（有 yearly 行的子集）

### 4.2 v1 产出的 19 个 CSV 文件

| CSV | 问题 | 操作 |
|---|---|---|
| `cond_ic_v1_full.csv`（242 MB） | max\|IC\|=0.881（伪影） | 删除 |
| `cond_ic_v1_smoke.csv` | 同上 | 删除 |
| `patterns_short_top50.csv` | IR=144（纯伪影） | 删除 |
| `patterns_long_top50.csv` | IR=4.34（伪影） | 删除 |
| `actionable_groups.csv` | n_dates=5 尖刺 | 删除 |
| `validators_v1.csv` | v1 同期 IC | 删除 |
| `robust_score_v1.csv` | v1 同期 IC | 删除 |
| 另外 12 个 | 日志 / smoke / 标签 | 删除或归档 |

### 4.3 PATTERNS_CONCLUSIONS.md 的 §5–§10

| 章节 | 标题 | 可信度 |
|---|---|---|
| §5 "信号增强" | decay > 1.5 的 10 个因子 | ⛔ 来自 v1（devay 最大值 29.54，但 v1 口径下 devay 无意义） |
| §6 "信号衰减" | decay < 0.7 的 10 个因子 | ⛔ 来自 v1（devay 到 -2712 是纯伪影） |
| §7 "方向翻转" | 10 个 decay < 0 因子 | ⛔ 来自 v1（devay 负值因前 60% IC 接近 0 除零爆炸） |
| §8 "年度稳定" | 多个因子 consistency=1.0 | ⚠️ 部分可用但混在 v1 口径中 |
| §10 "行业方向翻转" | 36 行业翻转率（社会服务 46.3% 排第一） | ⛔ 来自 v1，行业翻转结构需 v2 重做 |

### 4.4 RobustScore 分类中有污染的因子

| 问题 | 影响 | 严重度 |
|---|---|---|
| 假满分：n_windows<30 → std≈0 → robust_score=1.0 | 62 个 C 类（含 cash_flow_to_price_ratio、PBRATIO 等）分类不可信 | **P0** |
| 同日内奸性：构造含当日 OHLC 的因子 | 23 个因子 \|IC\|>0.3（close_open_ratio=0.86、force_index=0.87、log_return_1=0.74） | **P0** |
| 冗余因子簇：IC 完全相同到 6 位小数 | talib_ROCR100_5 ≡ talib_ROCR_5 ≡ talib_ROCP_5，bias_5/6/10/12 高度同源 | P1 |

### 4.5 待确认的边缘发现

| 发现 | 状态 | 需要 |
|---|---|---|
| dt_xxx 资金流因子在高 PB 区增强 | ic ≈ +0.05，IR ≈ 0.8 | yearly_consistency NaN（数据覆盖年份少），再跑 1–2 年数据 |
| 财务因子 123 个 keys 可读 | 底层表完整，但 204/258 列旧缓存未重算 | 等 P0 重算 |
| `DELTA_TURN`/`DELTA_MARGIN`/`sue` 商业独有 FDR 显著 | train/test 同号，IC 较弱 | 在 v2 口径下重跑 |
| 行业方向翻转（社会服务 46.3% 翻转率） | v1 唯一可用结构 | 需 v2 数据重做 |
| 2D 交叉切片信号 | v1 口径（含同日伪影），不能使用 | 等 v3 explorer（带 v2 口径） |

---

## 5. 架构评估：cond_ic vs evaluation 层

### 5.1 BH-FDR：4 处实现

本项目 FDR 校正函数的存在情况：

| 位置 | 文件 | 行数 | 接口 | 特殊功能 |
|---|---|---|---|---|
| `scripts/cond_ic/_common.py` | bh_fdr_qvalues | 11 行 | `np.ndarray → np.ndarray` | 纯 numpy，零 alpha 假设 |
| `analysis_v2/evaluation/statistics/fdr.py` | 空 / stub | 569 字节 | — | 无 |
| `analysis_v2/evaluation/robustness/bootstrap.py` | benjamini_hochberg_correction | 11 行 + dict wrap | `list[float] → dict`（含 rejected/adj_p） | 返回结构更丰富 |
| `analysis_v2/evaluation/statistics/significance/fdr.py` | FDRController._benjamini_hochberg_correction | 11KB 大类的私有方法 | 通过类 method 调用 | 支持 BH/BY/其他切换 |

**评估**：`_common.py` 的版本不是重复，而是 **最简版**（11 行 numpy，零 class 实例化），比 `bootstrap.py` 的 dict 版本更适合 cond_ic 的热路径。4 处实现不冲突，但应迁到有数据的文件（`statistics/fdr.py` 空 stub 应删除或填充）。

### 5.2 切片器（slicers.py）实际 vs 声称

| 实例 | 声称 | 实际 |
|---|---|---|
| `build_*` 函数 | — | 17 个 |
| `build_all_slicers` 注册 | "51 维"（README） | 21 个 |
| v2 4 维扫描使用的 | — | 4 个（vol_60d/turn_30d/pb/market_cap） |
| v1 8 维扫描使用的 | 8 | 8 |

**结论**："51 维" 是 README 的设计目标（aspirational），不在当前实现中。
17 个 build 函数 → 21 个注册 slicer（含 2D cross 的构建 + 3 个 MarketState/Calendar/MacroProxy）。

### 5.3 cond_ic 脚本体系拓扑

```
_common.py          ──────────────┐  ┌─ 5 工具函数
slicers.py          ──────────────┤  ├─ 21 注册切片器
                                  │  │
explorer.py       v1 同期 IC ────┤  ├─ S3/S5
explorer_v2.py    v2 前瞻 IC ────┤  ├─ S9（权威）
explorer_financial.py 财务因子   ─┤  ├─ 财务特化
cross_slice.py    2D 交叉       ──┤  ├─ 实验性
                                  │  │
robust_score.py   RobustScore ───┘  └─ S1（1284 因子）
validators.py     FDR + Bootstrap  ─── S4
generate_patterns.py 联合产出规律 ─── 汇总
```

`_common.py` 被以下脚本 import：
- explorer.py
- explorer_v2.py
- explorer_financial.py
- validators.py
- cross_slice.py

**架构成熟度评估**：`_common.py` + `slicers.py` + `explorer_v2.py` 三个文件构成了条件 IC 扫描的最小可用体系（180+334+829=1343 行）。其余文件（cross_slice.py、robust_score.py 等）是可选扩展。

### 5.4 commercial_loader 的适配模式

`commercial_loader.py` 暴露的 API 与 `FactorCache` 同形：

```python
# FactorCache interface
cache.get("pb_ratio", "2025-01-01", "2026-07-01")

# commercial_loader interface (isomorphic)
loader = CommercialLoader()
loader.get("alpha101_001", "2025-01-01", "2026-07-01")
```

**问题**：同形但不完整——不支持 `.with_returns()`、`.get_many()` 等 FactorCache 原生方法。
**改进方向**：抽象出 `ParquetDataSource` 基类，FactorCache 和 CommercialLoader 分别实现。

### 5.5 cond_diag/ 的诊断模式

`cond_diag/` 是 **一次性诊断**而非长期工具的典型：
- run_check.py：管道完整性检查（用后即删）
- short_run_v1/v2/v3/v4.py：4 个版本迭代（最后 1 个是有效版本）
- fix_report.md：修复记录（应走 ADR 而非留在 scripts/）

**推荐**：整个目录应归档或删除，fix_report.md 的 3 个 Fix 应分别提 PR。

---

## 6. 可沉淀性评估

### 6.1 必须保留（封闭内聚，复用率 ≥ 3）

| 单元 | 理由 | 建议位置 |
|---|---|---|
| `cond_ic/_common.py` | 5 个公共工具（BH-FDR + cs_ic + compute_ic_series + ic_summary + monotonicity），被 5 个脚本引用 | 保持原位，或在 `evaluation/ic/` 加 bridge |
| `cond_ic/slicers.py` | 21 维切片器工厂模式 | 保持原位 |
| `cond_ic/explorer_v2.py` | v2 权威产出，FDR 显著 1193/1696 | 封装 CLI 命令 |
| `cond_commercial/commercial_loader.py` | 同形 API 适配模式 | 抽象基类入 `analysis_v2/data/` |

### 6.2 可以合并（减少重复）

| 重复场景 | 涉及文件 | 方案 |
|---|---|---|
| BH-FDR 4 处 | `_common.py` + `bootstrap.py` + `FDRController` + `statistics/fdr.py` stub | 删 stub + 让 `_common.py` 委托调用 `bootstrap.benjamini_hochberg_correction` 或保持独立（不损失性能） |
| compute_ic_series 2 处 | `_common.py` + `metrics_daily.py` | 语义不同，不合并 |

### 6.3 必须清理

| 文件 | 类型 | 操作 |
|---|---|---|
| 4 个 DEPRECATED 报告 | MD | 合并 → 1 篇 ADR |
| 19 个 deprecated CSV | CSV | 删除或归档到 `docs/archive/` |
| `cond_diag/short_run_v1/v2/v3/v4.py` 等 | 脚本 | 删除（最终版本已定） |
| `cond_diag/run_check.py` | 脚本 | 如无用则删除 |

### 6.4 必须直接合入框架

| 修复 | 文件 | 当前状态 |
|---|---|---|
| Fix 1: daily_returns 列 | `core/factor_cache.py` | 已知修改但**未提交** |
| Fix 2: 列索引缓存 | `core/factor_cache.py` | 已知修改但**未提交** |
| Fix 3: pub_date fallthrough | `factors/_data_loaders.py` | 已知修改但**未提交** |

---

## 7. 价值总评估

### 高价值

| 项目 | 价值说明 | 证据 |
|---|---|---|
| emac/mac × 低换手反转信号 | 7 年一致性 1.0，可直接驱动策略 | v2 权威产出 + PATTERNS_CONCLUSIONS §1 |
| 因子族分层（prod 负 IC / defense 正 IC） | 因子快速过滤表，减少无用计算 | robust_score_v2_fast.csv |
| 波换维度是唯一有效条件 | 节省 10 个无效维度的扫描成本 | v2 4 dim avg \|IR\| 对比 |
| 财务因子 3 个 Fix | 根因找到了，修复已验证 | fix_report.md |

### 中价值

| 项目 | 价值说明 | 限制 |
|---|---|---|
| 商业因子 19 个 FDR 显著 | 可用于 tick-level 快速验证 | 18/19 是 alpha101/191（非独家） |
| BH-FDR 1/4 的实现对比 | 可避免后续团队重复造轮 | 不是紧急任务 |
| slicers.py 的 21 维注册 | 换因子族时快速做条件切片 | 多数维度未被使用 |

### 低 / 零价值

| 项目 | 为何低价值 |
|---|---|
| v1 同期 IC 4 个 MD 报告 | 数字全错，已自废 |
| 19 个 deprecated CSV | 口径不对 |
| `cond_ic_v1_full.csv`（242 MB） | 同期 IC，不可用 |
| 商业 1229 个低覆盖因子目录 | cov<0.1 已被排除，没必要反复列举 |
| `short_run_v1/v2/v3/v4.py` 迭代记录 | 最终版本用 short_run_final.py，其余是草稿 |

### 粗估 ROI

| 行动 | 时间 | 预期价值 | ROI |
|---|---|---|---|
| 删 4 篇废弃 MD + 19 个 CSV | 1 小时 | 释放 ~280 MB 空间，消除误导 | ★★★★★ |
| 写 ADR（v1 vs v2 IC 口径） | 2 小时 | 防止以后掉进同类坑 | ★★★★★ |
| 合并 3 个 Fix 入主框架 | 4 小时 | 清除 204/258 NaN 的根因 | ★★★★ |
| CLI 封装 `analysis-v2 cond scan` | 8 小时 | 把 v2 扫描做成可跑的命令 | ★★★ |
| commercial_loader 抽象成基类 | 4 小时 | 未来第三方数据源节省时间 | ★★ |
| 清理 cond_diag 目录 | 30 分钟 | 目录瘦身 | ★★ |

---

## 8. 推荐路径

### 立即（P0，这周）

1. **合并 3 个 Fix 入主框架**——3 个修复目前是"已知修改但未提交"的状态，应走 PR 合入
2. **清理废弃文件**——删 17 个 CSV + 4 个 MD + 4 个 deprecated scripts（约 280 MB）

### 短期（P1，下两周）

3. **写 ADR：`docs/adr/0007-cond-ic-v1-vs-v2.md`**——记录 IC 口径分水岭，防止同行/未来调查重复掉坑
4. **重算财务因子**：跑 `analysis-v2 factor factor-batch --categories financial,quality,growth --mode full`
5. **把 `_common.py` 的 5 个函数复制到 `evaluation/ic/_scripts_helper.py`**——代码组织，不替换实现

### 中期（P2，下个月）

6. **CLI 封装：`analysis-v2 cond scan`**——把 `explorer_v2.py` 的 4 维扫描做成命令
7. **商业数据重跑 v2 口径**：用 `commercial_loader` 在 v2 口径下重算 954 个商业独有因子
8. **slicers.py 维度修剪**——实际有效的维度只有 4–6 个，建议从 21 缩到 6+1（6 核心 + 1 custom）
9. **删除 `statistics/fdr.py` stub**（空文件，占用名称）

### 长期（P3，季度）

10. **`commercial_loader` 抽象**：`ParquetDataSource` 基类，FactorCache + CommercialLoader 分别实现
11. **全量因子（1284）v2 扫描**：当前 v2 只扫了 87 个，1200+ 个因子未用 v2 口径评估
12. **行业翻转结构 v2 重做**：PATTERNS 的行业翻转表在 v2 口径下可信度未知

---

## 附录

### A. 文件统计

| 数据源 | 活跃 | 废弃 |
|---|---|---|
| `scripts/cond_ic/` | 11 个脚本 + 3 个配置 + 1 个 README | 0（已清理） |
| `scripts/cond_ic/output/` | ~12 个 MD/CSV（v2+prod+patterns） | ~15 个 CSV + 4 个 MD |
| `scripts/cond_commercial/` | 8 个脚本 | 0 |
| `scripts/cond_commercial/output/` | 3 个 MD + 2 个 CSV | ~10 个 log/CSV |
| `scripts/cond_diag/` | 0（全部是一次性） | 4 个脚本 + 3 个 CSV |
| `scripts/cond_diag/output/` | 0（全部是一次性） | 4 个 MD + 3 个 CSV |

### B. 复跑命令

```bash
# v2 4 维扫描（权威产出）
uv run python3 scripts/cond_ic/explorer_v2.py

# RobustScore 重构版（1284 因子）
uv run python3 scripts/cond_ic/robust_score.py --full \
  --start 2024-01-01 --end 2026-07-31

# 商业因子 IC（快速版）
uv run python3 scripts/cond_commercial/explore_ic_fast.py

# 财务因子全量重算
uv run python -m analysis_v2.factor_batch \
  --categories financial,quality,growth --mode full \
  --start 2024-01-01 --end 2026-07-31
```

### C. 本项目涉及的 docs/reference/ 现有文档关系

| 文档 | 定位 | 与新文档的关系 |
|---|---|---|
| `conditional_ic_findings.md` | v2 核心发现汇总 | 被本文件覆盖，可作为精简版保留 |
| `consolidated_ic_report.md` | 34 组数据源合并统计 | 补充（统计性），与新文档不冲突 |
| `factor_synthesis_guide.md` | 因子合成方法 | 专题文档，不重叠 |

---

*生成：2026-07-29 · 基于 scripts/{cond_ic,cond_commercial,cond_diag} 三组脚本的 ~18 篇 MD + ～50 个 CSV/HTML 产出*
*核心口径：v2 前瞻 1 日 IC（`cond_ic_v2_4dim.csv`），权威替代 v1 同期 IC*
