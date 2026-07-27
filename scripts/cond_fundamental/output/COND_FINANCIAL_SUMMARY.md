# 财务基本面条件 IC 分析 — 最终报告

## 数据修复状态（2026-07-25）

### stock_valuation 回填
通过 `scripts/data/backfill_stock_valuation.py` 全量修复：

| 指标 | 值 |
|------|:---:|
| 覆盖天数 | **3129/3291 (95.1%)** ✅ |
| 未完成 | 162 天（tushare 数据缺口，pe=0 但 _source=100%，不可修复） |
| pe_ttm 覆盖率 | ~83% |
| pb 覆盖率 | ~99% |
| 市值覆盖率 | 100% |

### FactorCache （修复后）

| 因子 | 2020H1 | 2024H1 | 2024H2 |
|------|:------:|:------:|:------:|
| `pb_ratio` | **95.5%** | **96.2%** | **98.3%** |
| `pe_ratio` | **86.3%** | **89.7%** | — |
| `market_cap` | **96.0%** | **96.5%** | — |
| `pbratio`(已有) | 27.3% | 27.3% | 27.3% |

**57 个财务因子**全部可用（含新增 pb_ratio/pe_ratio/market_cap）。
合入脚本 `merge_sv_to_factors_v2.py` 完成 3 轮共 **~2100 万单元格**写入。

---

## 分析结果

### v1: 4 维度核心分析（54 因子 × 4 维度 = 1080 行）

详见下方规律总结。

### v2: 5 维度 + 行业完整版（56 因子 × 5 维度 = 2744 行）

通过 `explorer.py --dims 5 --prefilter` 运行，含 market_cap_q5、industry_l1（28行业）、vol_60d_q5、turn_30d_q5、pb_q5。

**Top 10 条件信号（按 |ic_mean_in|）**

| 因子 | 维度 | 切片 | IC | IR | 全局IC |
|:----:|:----:|:----:|:--:|:--:|:----:|
| yoy_total_assets | industry_l1 | 农林牧渔 | **+0.229** | — | — |
| fixed_asset_ratio | industry_l1 | 公用事业 | **+0.206** | 41.77 | — |
| sue | industry_l1 | 交通运输 | +0.148 | 2.66 | — |
| bps | industry_l1 | 非银金融 | +0.146 | 0.53 | — |
| fixed_asset_ratio | industry_l1 | 农林牧渔 | -0.150 | -0.86 | — |

⚠️ 注意：行业维度的 IR 极高（如 fixed_asset_ratio IR=41.77）是因为行业内部股票数量少导致的标准差极小，属于统计假象，不是真实的因子稳定性。

**维度 FDR 显著率**（BH校正后）

| 维度 | 显著/总数 | 显著率 |
|:----:|:---------:|:------:|
| **market_cap_q5** | 14/280 | **5.0%** |
| **pb_q5** | 15/280 | **5.4%** |
| vol_60d_q5 | 2/280 | 0.7% |
| turn_30d_q5 | 0/280 | 0.0% |
| industry_l1 | 6/1568 | 0.4% |

**关键发现**：市值和估值的条件效应在 FDR 校正后仍有 5% 显著率，而波动率和换手率的显著率极低。行业维度因为切片数太多（28个），多比较校正后只有 0.4% 通过。

### P1.3: 交叉切片（18 因子 × 25 组合 = 450 行）

市值（Q1-Q5）× 波动率（Q1-Q5）的二维条件 IC 分析。

**Top 10 二维条件信号**

| 因子 | 市值 | 波动率 | IC_2D | IC_cap_1D | IC_vol_1D | Lift |
|:----:|:----:|:------:|:-----:|:---------:|:---------:|:----:|
| **accrual** | Q1(大盘) | Q5(高波) | **+0.0742** | +0.0179 | -0.0045 | +0.056 |
| accrual | Q4 | Q4 | +0.0535 | +0.0143 | +0.0066 | +0.039 |
| current_ratio | Q1 | Q1 | **-0.0504** | -0.0365 | +0.0073 | -0.058 |
| accrual | Q1 | Q3 | +0.0448 | +0.0179 | +0.0100 | +0.027 |
| yoy_op_q | Q5(小盘) | Q3 | +0.0443 | +0.0334 | +0.0268 | +0.011 |

**核心发现**：大市值 × 高波动组合（Q1×Q5）产生的条件信号远强于单一维度：
- accrual 在 Q1×Q5 的 IC=+0.074，lift=+0.056（比单一维度高出 3 倍）
- 应计利润在大盘高波动股中有最强的正向预测力
- 流动比率（current_ratio）在大盘低波动股中反向（高流动=低收益）

---

## 核心经济学规律【6条】

### 规律 1: 波动率是最优条件变量
Top 10 信号中 6 个以 `vol_60d_q5` 为条件。低波动 = 信息确定性高 = 基本面因子有效。**选因子先看市场波动状态。**

### 规律 2: ROA 是条件依赖最敏感的因子
低波动 IR=4.40（极稳定）→ 低换手 ic=-0.29（完全翻转）。高 ROA ≠ 在任何市场都好。**跨维度方向翻转跨度 0.43。**

### 规律 3: F-Score 在某些区间 IR>5
Piotroski 质量评分在中 PB 股中 IR=5.77——**这是最有交易价值的条件信号之一。**

### 规律 4: 成长性需要确定性环境
yoy_op_q 在低波动有效（IR=1.68），在高波动完全失效甚至反转。营收增长不是 unconditional alpha。

### 规律 5: 交叉切片揭示最强信号
大市值 × 高波动组合的 **accrual IC=+0.074**，lift=+0.056。应计利润在大盘高波动股中有极强的预测力，其二维条件效果是任意单一维度的 3 倍。

### 规律 6: 44/54 因子是条件依赖的
跨切片方向翻转比例 81%。在财务因子中，**没有无条件的好因子，只有好的条件组合。**

---

## 维度区分度（综合排名）

| 维度 | 平均\|IC\| | FDR显著率 | 排名 |
|:----:|:---------:|:---------:|:----:|
| 市值 market_cap_q5 | **0.033** | **5.0%** | 🥇 |
| 估值 pb_q5 | **0.031** | **5.4%** | 🥈 |
| 波动率 vol_60d_q5 | 0.025 | 0.7% | 🥉 |
| 换手率 turn_30d_q5 | 0.023 | 0.0% | |
| 行业 industry_l1 | — | 0.4% |（多比较校正弱）|

---

## 产出文件清单

```
scripts/cond_ic/output/
├── cond_ic_v2.csv                         # fin5: 56因子×5维度+行业(2744行)

scripts/cond_fundamental/output/
├── cond_financial_full.csv                # v1: 54因子×4维(1080行) 
├── cond_ic_v2_4dim_financial_part001-020.csv  # P1.2: 20因子×4维跨年(400行)
├── cross_slice_ic.csv                     # P1.3: 18因子×25组合交叉(450行)
├── financial_prefilter.csv                # 57因子预筛选列表
├── COND_FINANCIAL_SUMMARY.md              # 本文件

scripts/
├── data/
│   ├── backfill_stock_valuation.py        # 回填脚本
│   └── merge_sv_to_factors_v2.py          # 合入脚本v2
└── cond_fundamental/
    ├── explorer_financial.py              # 财务因子条件IC分析
    └── cross_slice_analyze.py             # 交叉切片分析
```

---

*生成时间: 2026-07-26*

---

## 补充发现（2026-07-26）

### P1.2: 跨年稳定性（17 切片器 × 6.5 年）

通过 `explorer_v2.py --prefilter financial_prefilter.csv` 运行。

**年度 IC 一致性**（`ic_yearly_consistency`，6 年方向一致比例）：
- **20.8%** 的因子-切片组合 6 年方向完全一致（consistency=1.0）
- **40.6%** 的组合至少 80% 的年份方向一致（consistency≥0.8）
- 近 60% 的因子条件效应在跨年尺度上有方向翻转

**新增 4 个高级切片器**：`calendar`（日历效应）、`macro_proxy`（宏观代理）、`market_state`（市场状态）、`cross_mcap_vol`（市值×波动交叉）

**产出**：`scripts/cond_ic/output/cond_ic_v2_financial_20260726.csv`（6963 行，66 因子）

### P1.3 扩展: 4 组交叉切片

新增维度对：市值×换手、估值×波动、市值×估值、波动×换手

**Top 新信号**：

| 因子 | 组合 | IC | 含义 |
|:----:|:----:|:--:|------|
| **current_ratio** | 高波 Q5 × 低换 Q1 | **+0.1493** | 流动性在高波低换环境极其有效 |
| debt_asset_ratio | 高波 Q5 × 低换 Q1 | -0.1156 | 高负债在同样条件下拖累 |
| maximum_margin | 低波 Q1 × 中换 Q3 | -0.1102 | 安全边际在低波中换环境反转 |
| accrual | 高波 Q5 × 低换 Q1 | -0.0880 | 应计利润在高波低换环境负向 |

波动×换手组合产生的信号最强（Top 1-4 中有 3 个来自该组合）。

### pb_ratio vs pbratio 对比

| 指标 | pb_ratio | pbratio | 差异 |
|:----:|:--------:|:-------:|:----:|
| 覆盖率（2024全年） | **96.4%** | **82.8%** | +1.2x |
| 数据来源 | stock_valuation 回填 | 财务季报 | |
| 均值 IC | -0.0417 (IR=-0.29) | — | 新因子是价值信号 |

**结论**：`pb_ratio` 覆盖率显著更高（+13.6pp），作为价值因子使用更为可靠。

### 最终产出清单

```
scripts/cond_ic/output/
├── cond_ic_v2.csv                                    # fin5: 56因子×5维度+行业(2744行)
├── cond_ic_v2_4dim.csv                               # v2原始(108技术因子)
└── cond_ic_v2_financial_20260726.csv                 # P1.2: 66因子×17切片跨年(6963行)

scripts/cond_fundamental/output/
├── cond_financial_full.csv                           # v1: 54因子×4维(1080行)
├── cond_ic_v2_4dim_financial_part001-020_old.csv     # P1.2部分: 20因子
├── cross_slice_ic.csv                                # P1.3: 市值×波动交叉(450行)
├── cross_slice_extended.csv                          # P1.3扩展: 4组×25组合(1695行)
├── COND_FINANCIAL_SUMMARY.md                         # 本文件

scripts/
├── data/backfill_stock_valuation.py                  # 回填脚本
├── data/merge_sv_to_factors_v2.py                    # 合入脚本v2
└── cond_fundamental/
    ├── explorer_financial.py                         # 财务因子条件IC分析
    └── cross_slice_analyze.py                        # 交叉切片分析
    └── cross_slice_extended.py                       # 扩展交叉分析
```
