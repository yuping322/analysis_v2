# 行业轮动 + 强势股选择 调研复盘包

**调研日期**：2026-07-09 ~ 2026-07-10  
**项目**：analysis_v2  
**原始方案**：`docs/research/industry_rotation_research_plan.md`

---

## 目录结构

```
industry_rotation_research/
├── README.md                          # 本文件——复盘指南
│
├── 00_research_plan.md                # 原始调研方案（研究假设、阶段设计、成功标准）
│
├── 01_industry_rotation_v2.py         # ★ 主脚本——综合研究（950行）
│   │                                  #   包含：数据加载、行业因子构建、
│   │                                  #        新因子（资金流强度/DMI）、
│   │                                  #        13 策略变体回测、网格搜索优化
│   │
├── 02_industry_multi_factor_ic.py     # Phase 1 脚本——多因子 IC 评估
│   │                                  #   输出：4因子 + composite_3f 的 IC decay
│   │
├── 03_industry_rotation_strategies.py # Phase 3+4 第一期脚本——策略对比
│   │                                  #   输出：6 选股变体 + 行业层固定 composite_3f
│   │
├── 04_final_report.md                 # ★ 最终综合报告（人读）
│   │                                  #   包含：H1/H2/H3 结论、策略推荐、参数优化、
│   │                                  #         regime 分析、实现建议
│   │
├── output_phase1_ic/                  # Phase 1 输出（2026-07-09）
│   ├── result.json                    #   结构化 IC 数据
│   ├── report.md                      #   IC 评估报告
│   └── manifest.json                  #   运行元数据
│
├── output_phase3_strategies/          # Phase 3+4 第一期输出（2026-07-10）
│   ├── result.json                    #   6 策略变体回测结果
│   ├── report.md                      #   策略对比报告
│   └── manifest.json
│
├── output_v2_2020_2026/               # V2 主脚本输出——2020-2026（6.5年）
│   ├── result.json                    #   13 变体 + 网格搜索 + regime 分析
│   ├── report.md                      #   详细报告
│   ├── final_report.md                #   最终报告副本
│   └── manifest.json
│
└── output_v2_2014_2026/               # V2 主脚本输出——2014-2026（12.5年，全 regime）
    ├── result.json                    #   13 变体 + 网格搜索 + regime 分析（全周期）
    ├── report.md                      #   详细报告
    └── manifest.json
```

---

## 如何复盘

### Step 1：读方案

先看 `00_research_plan.md`，理解三个研究假设（H1/H2/H3）和四阶段设计。

### Step 2：看结论

打开 `04_final_report.md`——这是最浓缩的人读版本。核心发现如下：

- **行业选择层**：A 股行业呈反转特征（IC 为负）→ 选底部 3-4 个行业
- **个股选择层**：DMI（PDI-MDI+ADX）是最强的单个因子→ EPS+DMI 组合最优
- **最终策略**：N_eps_dmi，Sharpe 1.197（2020-2026），OOS Sharpe 3.000
- **H2 受阻**：概念级轮动因数据代码冲突未验证

### Step 3：看结果

`result.json` 每个包含三件套：
- **IC 数据**：各因子的 IC、IR、p-value、pos%（Phase 1）
- **回测数据**：每个策略变体的 Sharpe、年化收益、最大回撤、IS/OOS 对比、换手率
- **网格搜索**：前 20 个最优参数组合
- **Regime 分析**：各市场阶段的表现（COVID、茅指数、成长杀等）

### Step 4：复跑脚本

```bash
# 在 analysis_v2 项目根目录执行

cd /Users/fengzhi/Downloads/git2/analysis_v2

# 前提：已安装依赖（uv sync），Python 3.10+, TA-Lib, duckdb

# 跑 Phase 1 IC（约 30 秒）
python3 scripts/research/industry_multi_factor_ic.py

# 跑策略对比第一期（约 30 分钟）
python3 scripts/research/industry_rotation_strategies.py

# 跑 V2 综合研究（约 80 分钟——数据加载 + 回测 + 网格搜索）
python3 scripts/research/industry_rotation_v2.py
```

输出会出现在 `data_cache/temp/research/` 下，带时间戳的新 run_id。

**注意**：
- 脚本硬编码了大量路径（`data_cache/market_data/...`），需要确保项目目录结构完整
- 数据文件不在本复盘包内——本包只含代码和结果，**不含**原始行情数据
- 如需复跑，需先用 `analysis-v2 data sync daily` 同步数据

### Step 5：关键数字速查

| 指标 | 2020-2026 | 2014-2026 |
|---|---|---|
| **最优策略** | N_eps_dmi | O_eps_mfs_reversal |
| **全周期 Sharpe** | 1.197 | 1.007 |
| **年化收益** | +32.6% | +31.1% |
| **最大回撤** | -26.2% | -51.6% |
| **OOS Sharpe** | 3.000 | 2.291 |
| **市场基准 Sharpe** | 0.289 | 0.151 |
| **行业层 IC** | -0.114 (反转) | — |
| **DMI 因子 IC** | +0.119 | +0.033 |
| **资金流 IC** | +0.065 | +0.037 |

### 最优参数

```
行业选择：bottom-4 by composite_3f (z_mom - z_crowd + 0.5*z_pros)
个股选择：30% EPS rank + 70% DMI rank
调仓频率：每 10 个交易日
持仓上限：4 行业 × 5 股票 = 20 只
交易成本：单边 0.2%（佣金 0.05% + 滑点 0.1% + 印花税 0.05%）
流动性：20 天日均成交额后 30% 的股票排除，股价 ≥ 2 元
```

---

## 三个假设的结论

| 假设 | 结论 | 一句话 |
|---|---|---|
| **H1**：多因子行业选择 > 单动量 | ✅ 确认 | 行业反转是核心，多因子只改善 0.011 IC |
| **H2**：概念级轮动 > 申万一级 | ❌ 未验证 | 概念代码不统一 + 缺少 PIT 快照 |
| **H3**：资金流/DMI > VPT/反转 | ✅ 确认 | DMI IC=+0.119，是最强个股因子 |

---

## 文件来源映射

| 复盘包文件 | 原始位置 |
|---|---|
| `00_research_plan.md` | `docs/research/industry_rotation_research_plan.md` |
| `01_industry_rotation_v2.py` | `scripts/research/industry_rotation_v2.py` |
| `02_industry_multi_factor_ic.py` | `scripts/research/industry_multi_factor_ic.py` |
| `03_industry_rotation_strategies.py` | `scripts/research/industry_rotation_strategies.py` |
| `04_final_report.md` | `data_cache/temp/research/industry_rotation_final_report.md` |
| `output_phase1_ic/` | `data_cache/temp/research/industry_multi_factor_20260709_104506/` |
| `output_phase3_strategies/` | `data_cache/temp/research/industry_rotation_strategies_20260710_012940/` |
| `output_v2_2020_2026/` | `data_cache/temp/research/industry_rotation_v2_20260710_031829/` |
| `output_v2_2014_2026/` | `data_cache/temp/research/industry_rotation_v2_20260710_041018/` |
