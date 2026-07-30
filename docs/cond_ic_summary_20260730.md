# 条件 IC 研究模块综合总结

> **生成**：2026-07-30
> **范围**：`scripts/cond_ic/` + `scripts/cond_diag/` + `scripts/cond_commercial/` 三个脚本目录与其 `output/` 下的全部 Markdown 报告
> **目的**：回答三个问题——能发现哪些规律 / 是否可信 / 能否沉淀为通用功能 / 是否有价值

---

## 0. 三个目录的角色定位

| 目录 | 角色 | 时间区间 | 输出 MD 数 | 当前状态 |
|---|---|---|---|---|
| `cond_diag/` | **诊断**：发现 cond_ic 链路的 bug，写修复报告 | 2026-07-25 | 4 份 | 历史使命完成，可归档 |
| `cond_ic/` | **核心研究**：条件 IC 探索器，v1 演进到 v2 + RobustScore | 2024-01 ~ 2026-07 (6.5y) | 11 份（其中 7 份已 DEPRECATED） | 主视角 |
| `cond_commercial/` | **应用**：把 cond_ic 框架套到商业因子库（`data_cache/ml_data/factors_all/`） | 2017 ~ 2026-07 | 3 份 | 单次盘点 |

三者的关系：`cond_diag` 是 `cond_ic` 在 2026-07-25 一次自纠的副产物（修复了 `factor_cache.py` 的 `daily_returns` 列、列索引 schema bug，以及 `_data_loaders.py` 的 `pub_date` NaT fall-through bug）；`cond_commercial` 是把 `cond_ic` 已稳定的 slicer / FDR / ic_summary 工具链套到外部商业因子库的实例，证明框架可 plug-in 不同数据源。

---

## 1. 能发现哪些规律，是不是靠谱可信

### 1.1 可信规律（v2 前瞻 1 日 IC 口径，6.5 年窗口，1696 条 IC，70% FDR 显著）

文档里**唯一带「权威」标签**的是 `COND_IC_V2_4DIM_FINDINGS.md` + `cond_ic_v2_4dim.csv`，其余 v1 报告全部被显式标注 DEPRECATED。可信规律：

1. **A 股是均值回复市场，不是趋势市场** —— `emac_N` / `mac_N`（close/MA(N)-1）在低换手 Q1 切片 IC ≈ -0.13，IR ≈ -0.95，**年度一致性 1.0（7 年全同向）**；占 Top20 一半的最强因子家族。`prod_vwap_deviation_decay` / `prod_reversal_5d` 全局 IC ≈ -0.27 / -0.37，跨年跨切片稳定。

2. **波动率与换手率是唯二有增量信息的 slicer** —— `vol_60d_q5` avg |IR|=0.331，`turn_30d_q5`=0.316；**市值和 PB 切片不产生增量信息**（与 v1 长期报告的结论相反，v1 说 price_band FDR 85% 第一，v2 4 维精简后 PB / market_cap 几乎无区分度）。

3. **低波动动量在快速失效** —— `trix20` 在 vol_60d Q1/Q2 decay=0.22，2024 年后 IC 大幅缩水。`mom20/60`、`gs_rolling_sharpe/sortino` 唯一有效区是 vol_60d Q1/Q2（低波动），方向 long，IC ≈ +0.07~+0.11，但 decay 0.22~0.75。

4. **长周期均线偏离近年增强** —— `emac_60/120` 在 vol_60d Q2 切片 decay 1.17~1.29，与短周期衰减形成对冲信号。

5. **宏观 / 单标的因子（gold / fx / shibor）无截面意义** —— 截面广播 → IC 为常数、std=0，应屏蔽不进排名。

6. **RobustScore 7 条规律**（基于 1069 因子，向量化重构后单因子 12s → 0.5s）：
   - talib_* 49% 是 C 类主力；prod_* 39% C 类近半为负 IC（反转）
   - raw_daily_lagN 1% C 类（基本全废，建议整族降权）
   - raw_money_flow / raw_financial 0% C 类，D 类占 71%（事件型，偶发大 IC 无稳定性）
   - D 类 = 稀疏事件型数据，只适合事件触发或状态过滤
   - **23 个因子 |IC|>0.3 疑似同日污染**（`close_open_ratio` 0.86、`force_index` 0.87、`body_ratio` 0.49、`price_change_1`/`log_return_1` 0.74，因子本身含当日价）
   - **62 个因子 n_windows<30 假满分污染 C 类榜首**（`cash_flow_to_price_ratio` / `pbratio` 仅 6 窗口，`talib_TRIX_60` 仅 3 窗口）
   - 冗余因子簇（`talib_ROCR100_5` ≡ `talib_ROCR_5` ≡ `talib_ROCP_5`）
   - 0 个因子出现 w20/w60 方向翻转，2024~2026 区间无 regime 级反转

### 1.2 不可信规律（已 DEPRECATED，但有方法论价值）

- `comprehensive_v1.md` / `COND_IC_COMPREHENSIVE_ANALYSIS.md` / `COND_IC_ECONOMICS_SUMMARY.md` 等 7 份基于 v1 的报告：使用了**同期 IC**（factor(t) vs 当日收益），导致：
  - `prod_ret_vol_combo` 文档 IC=-0.885（v1 同期） → v2 实测 +0.025（前瞻 FC，弱正向）
  - `prod_vwap_deviation_decay` 文档 IC=-0.300 / R=0.91 → v2 实测 +0.033
  - `boll_pct_b` 文档 IC=+0.268 / R=0.78 → v2 实测 -0.024（**方向反了**）
  - `dt_strength` 文档 IC=+0.276 → v2 实测 +0.036（6× 虚高）
  - `roc_6` 文档 IC=+0.223 → v2 实测 -0.020（符号反转）
- 维度排名也漂移：v1 说 price_band FDR 85% 第一、换手率 77.8%，v2 只保留 4 维后 PB / market_cap 几乎无区分度。
- `COND_IC_ECONOMICS_SUMMARY.md` §8.1 "108 因子 × 9 维 = 6696 条" → v2 实际 **87 因子 × 4 维 = 1696 条**；§8.6 "FDR 83.6%" → 实际 **70.3%**；§8.2 "衰减 61.3%/增强 25.7%" 方向完全反了，实际应是衰减 57% / 稳定 21% / 增强 22%。

### 1.3 总体可信度判断

**可信**——但**只在 v2 前瞻 IC 口径下**可信。整套工作通过了一轮重大学科自纠：从 v1 的「prod_ret_vol_combo IC=-0.88」伪影，到 v2 的「max |IC|=0.137 才是真实量级上限」，再到 RobustScore 揭露的 23 个同日污染因子 + 62 个低样本假满分因子，框架内部的「质疑—验证—修复」是负责任的。

**v1 的所有具体数字均不可引用**，但其结构框架（行业翻转率、A/B/C/D 分类、15 个 actionable 组合、维度 FDR 排名的方法）可以套到 v2 数据上重做。

---

## 2. 这个模块可以沉淀出来一个通用的功能吗

**可以**。`cond_ic/README.md` 已经把它定位成「通用条件 IC 探索框架」，核心组件已经模块化：

```
scripts/cond_ic/
├── _common.py             # bh_fdr_qvalues / cs_ic_pair / compute_ic_series / ic_summary / monotonicity
├── _scaffold.py           # S0 数据加载 demo
├── robust_score.py        # S1 抗周期评分（已向量化重构，3h → 0.5s/因子）
├── slicers.py             # S2 切片器（51 维度: Quantile / Threshold / Categorical / Cross / MarketState / Calendar）
├── explorer.py            # S3/S5 条件 IC 扫描（v1，108 因子 × 8 维，已 DEPRECATED）
├── explorer_v2.py         # S9 4 维精简 + 时间窗口 IC 扫描（v2，前瞻 1 日 IC，权威口径）
├── explorer_financial.py  # 财务因子特化（原 cond_fundamental/）
├── cross_slice.py         # 2D 交叉切片（mode: analyze / extended / both）
├── range_analysis.py      # 57 因子 10 分位分组收益 + 单调性
├── validators.py          # S4 验证: FDR / Bootstrap / 稳定性 / OOS
├── report.py              # S6 报告+可视化
├── select_stocks.py       # S7 选股 pipeline
├── generate_patterns.py   # 联合 v1+v2+robust_score 产出结构化规律
├── discover_patterns.py   # 模式发现（热力图 / 稳定 / 长短 Top）
└── configs/               # 预过滤 CSV
```

`cond_commercial/` 是用这套框架套到商业因子库的实例：`commercial_loader.py` 暴露与 FactorCache 同形 API，`run_existing_scripts.py` **逐行复用** slicers / FDR / ic_summary 函数 → 5 个 IC 脚本都能直接读商业数据。这证明框架已经可以 plug-in 不同数据源。

### 2.1 沉淀建议（按优先级）

| 优先级 | 沉淀项 | 现状 | 缺口 |
|---|---|---|---|
| **P0** | `cond_ic_v2_4dim.csv` 作为唯一权威结果，把 v1 DEPRECATED 报告归档 | ✅ 已在 MD 顶部加 DEPRECATED 标注 | v1 MD 仍散落在 `output/` 里没移到 `archive/` |
| **P0** | RobustScore 修复清单 5 条（n_windows<30 守卫、同日污染名单、冗余簇去重、宏观因子 N/A、贝叶斯收缩） | `ROBUST_SCORE_S1_FINDINGS.md` 给出清单 | 未落地到 `robust_score.py` |
| **P0** | `discover_patterns.py` 仍硬编码排除 `prod_ret_vol_combo` | v2 口径下不再需要排除 | TODO 标在 `COND_IC_V2_4DIM_FINDINGS.md` §5 |
| **P1** | `COND_IC_NEXT_RUNS.md` 列出的 51 维 slicer 中未实现的 35 个（PE / 指数归属 / 2D 交叉 / 市场状态 / 日历效应 / 宏观状态） | `slicers.py` 部分实现 | 已设计未跑 |
| **P1** | 多持有期（T+5 / T+10 / T+20）扫描 | `explorer.py` 不支持 | 需加 `--holding` 参数 |
| **P1** | 全库因子覆盖（87/1223 = 6.7% 太低） | 仅 v2 4dim 跑了 87 因子 | 991 个因子从未测试；`COND_IC_NEXT_RUNS.md` 给出 P0a-P0f 优先级清单 |
| **P2** | 沉淀成 CLI 子命令 `analysis-v2 eval conditional-ic` | API 已有 `analysis_v2.api.conditional_ic()`，AGENTS.md 已记录 | 还没接 cond_ic/v2 这套 4 维 + RobustScore 流程 |
| **P2** | 把商业因子库（`factors_all`）接入 FactorCache | `cond_commercial/commercial_loader.py` 是同形 wrapper | 没合并到主仓库 |

---

## 3. 这个模块有价值吗

**有，价值不小，但需要权衡维护成本。**

### 3.1 价值（4 条）

1. **方法论价值**：「**用状态空间切片替代时间窗口切片**」这个核心思路在 v2 6.5 年窗口上通过验证——78.7% 因子跨年方向不变、4 个核心维度跨期稳定、factors 的条件效应不是数据挖掘的幸存者偏差。这是 A 股因子研究的一个有意义的实证。

2. **工具价值**：RobustScore 已经向量化重构（13,800 次 Spearman → 612 次预 rank，单因子 12s → 0.5s），这套代码可以直接复用到任何因子库做抗周期评分。

3. **诊断价值**：`cond_diag/fix_report.md` 修复了 `_data_loaders.py` 的 `pub_date` NaT fall-through bug，使 123 个财务因子列从 0% → 100% 可用；`cond_ic/COND_IC_COMPREHENSIVE_ANALYSIS.md` 修复了 `factor_cache.py` 三处真实 bug：
   - `daily_returns()` 只有 9 天数据 → 135 天+（根因：`change_pct` 列只存在于 12/3290 个分区）
   - `FactorCache.get()` 5-15s → 2.5-5s（根因：每次扫描 242 天 × 12 parquet = 2904 次 schema 读取，列名→文件类型索引后 12→1-2 文件/天）
   - 财务因子 API pub_date fallback
   
   这些是**框架级数据层 bug 的发现和修复**，价值超出 cond_ic 本身。

4. **商业因子价值**：`cond_commercial/COMMERCIAL_FINAL_REPORT.md` 发现 7 个 alpha101/191 因子在 train/test 同号、FDR 显著、OOS 稳健：
   - `alpha101_022` IC=+0.057 IR=0.44 (test=+0.084 > train=+0.042，OOS 极稳)
   - `alpha101_023` IC=+0.047 IR=0.28 (train/test 都正向)
   - `alpha101_017` IC=+0.043 IR=0.29
   - `alpha191_117` IC=+0.087 IR=0.50
   - `alpha191_147` IC=-0.077 IR=-0.40 (反向稳定)
   - `alpha191_097` IC=-0.041 IR=-0.36
   - `alpha101_048` IC=-0.047 IR=-0.32
   - 商业独有 `DELTA_TURN` / `DELTA_MARGIN` / `sue` 复用版 FDR 显著——**可以作为入库候选**

### 3.2 成本（4 条）

1. **报告腐烂**：7 份 v1 报告已 DEPRECATED 但仍在 `output/`，新读者会误用旧数字（已有 DEPRECATED 标注但未移走）。
2. **维度覆盖低**：87 / 1223 因子（v2 仅 4 维）= 6.7% 覆盖率；991 个因子从未测试；`slicers.py` 设计 51 维只跑了 4 维。
3. **未落地**：RobustScore 5 条修复清单未实现，`cond_commercial` 是单次盘点未持续维护。
4. **数据问题未消化**：`factors_financial` 68% 列全 NaN、`pe_ttm` schema 有字段无数据、`consolidated_v3` 空目录、`stock_valuation` 2020-2022 仅 ~290 符号/日、2023 全年为 0（Bug 23 遗留）——这些 P0 修复未跑。

### 3.3 总结

模块在「**验证 A 股均值回复规律 + 修复底层 bug + 给出 RobustScore 工具**」三方面已经产出价值；剩余价值取决于是否愿意做 P0/P1 沉淀。

如果只是日常读一下 v1 旧报告做定量参考，**风险大于价值**（数字已被推翻）；如果想做严肃因子研究，应该把 v2 的 4 维 + RobustScore + cond_commercial 入库候选作为下一阶段的工作起点。

---

## 4. 附录：所有 MD 文档清单与定位

### 4.1 `cond_ic/output/` —— 11 份 MD

| 文件 | 状态 | 角色 |
|---|---|---|
| `COND_IC_V2_4DIM_FINDINGS.md` | **权威** | v2 前瞻 1 日 IC，6.5y 窗口，1696 条，70% FDR 显著 |
| `COND_IC_STATUS_REPORT.md` | 现行 | 状态报告，3 段最强条件信号清单 |
| `ROBUST_SCORE_S1_FINDINGS.md` | 现行 | 1069 因子 RobustScore 7 条规律 + 5 条修复清单 |
| `PERF_DIAGNOSIS.md` | 现行 | robust_score.py 性能诊断 + 加速方案（已实施 A+B 案，3h→0.5s/因子） |
| `PATTERNS_CONCLUSIONS.md` | 现行 | v2+v1 联合产出，Top 50 最强条件效应 + 切片区分度排名 + 11 个最可信规律 |
| `COND_IC_NEXT_RUNS.md` | 现行 | 后续运行建议（P0a-P0f 因子扩展 + P1 切片 + P2 时间 + P3 因子交互） |
| `comprehensive_v1.md` | **DEPRECATED** | v1 同期 IC 伪影 |
| `comprehensive_smoke.md` | **DEPRECATED** | smoke 报告，v1 同期 IC |
| `COND_IC_COMPREHENSIVE_ANALYSIS.md` | **DEPRECATED** | v1 同期 IC；但 Fix 1/2/3 章节记录 FactorCache 三处真实修复仍有价值 |
| `COND_IC_ECONOMICS_SUMMARY.md` | **DEPRECATED** | §8 基于 v1 同期 IC，方向反了；§1-§7 来自 v1；§6 行业交互图谱方法论有价值 |
| `_DEPRECATED_CSV_INDEX.md` | 索引 | 列出 17 个废弃 CSV 文件 |

### 4.2 `cond_diag/output/` —— 4 份 MD

| 文件 | 角色 |
|---|---|
| `report_now.md` | 全量诊断报告，列出 v1/v2 已跑、未跑、factors_financial 68% NaN 等问题 |
| `cond_ic_status.md` | 同上的精简版，给出 8/11 抽样因子通过 + 4 个核心维度 |
| `diagnosis_report.md` | 16 个抽样因子的 KeyError ERR 一次性记录（短期测试） |
| `fix_report.md` | **核心价值**：`_data_loaders.py` pub_date NaT fall-through bug 修复文档，123 个财务因子列从 0% → 100% 可用 |

### 4.3 `cond_commercial/output/` —— 3 份 MD

| 文件 | 角色 |
|---|---|
| `COMMERCIAL_FINAL_REPORT.md` | 商业因子综合分析报告，7 个 alpha101/191 因子 + 12 个候选 + 5 个 OOS 反转 |
| `CATALOG_SUMMARY.md` | 2356 个商业因子盘点，cov 分布 + 商业独有 954 个全名单 |
| `COND_IC_RUN_COMMERCIAL_INVENTORY.md` | 对应原 `cond_ic_run/DATA_INVENTORY.md` 的健康度盘点 |

---

## 5. 附录：复跑命令

### 5.1 cond_ic 核心

```bash
# v2 4 维精简扫描（权威）—— 40 min
uv run python3 scripts/cond_ic/explorer_v2.py

# v2 + RobustScore 全库（向量化重构版，~3h）
uv run python3 scripts/cond_ic/robust_score.py --full \
  --start 2024-01-01 --end 2026-07-31 \
  --windows 20,40,60 --step 5 \
  --out scripts/cond_ic/output/robust_score_v2_fast.csv

# 2D 交叉切片
uv run python3 scripts/cond_ic/cross_slice.py --mode both

# 财务因子特化
uv run python3 scripts/cond_ic/explorer_financial.py --dims all
```

### 5.2 cond_commercial（商业因子库）

```bash
# 1. 重新盘点
uv run python3 scripts/cond_commercial/inspect_catalog.py

# 2. 财务 IC（复用 cond_ic/explorer_financial.py 的逻辑）
uv run python3 scripts/cond_commercial/explore_financial_fast.py

# 3. 商业独有 + alpha IC（复用 cond_ic/explorer_v2.py 的 slicer 逻辑）
uv run python3 scripts/cond_commercial/explore_ic_fast.py

# 4. 三套脚本逻辑整合 driver
uv run python3 scripts/cond_commercial/run_existing_scripts.py
```

### 5.3 v1 → v2 重跑的踩坑记录（来自 `PERF_DIAGNOSIS.md` §9）

1. 与 `data sync` 并发导致 OOM 被 SIGKILL（4 个 `data sync daily --force` 各占 0.8–1.5GB）—— 重活避开 sync 窗口
2. `--resume` 开关：读已有 CSV 跳过已完成因子
3. sync 期间数据不可比，验证必须在数据静止窗口内做或用合成数据
4. `list_available` 在 sync 前后返回 1277 → 1223，因子可用性会随数据重写变化
5. `explorer_v2.py` 必须在前台单次调用运行；nohup/tmux 后台方式在 agent 工具调用边界会被回收（2026-07-25 实测两次被杀）

---

## 6. 一句话结论

> **可信**：在 v2 前瞻 IC 口径下，A 股是均值回复市场（emac/mac 家族 7 年方向一致性 1.0），波动率与换手率是唯二有增量信息的 slicer，prod_/dt_ 家族是 alpha 主力，raw_daily_lagN 整族降权，23 个 |IC|>0.3 因子疑似同日污染需用 T+1 returns 重算验证。
>
> **可沉淀**：`explorer_v2.py` + `robust_score.py` + `slicers.py` + `_common.bh_fdr_qvalues` 已经模块化，`cond_commercial/` 证明可 plug-in 不同数据源；缺的是把 5 条 RobustScore 修复清单落地 + 把 v1 DEPRECATED 报告归档 + 接到 `analysis-v2 eval conditional-ic` CLI。
>
> **有价值**：方法论（状态空间切片替代时间窗口切片，6.5y 实证 78.7% 因子跨年方向稳定）+ 工具价值（RobustScore 3h → 0.5s/因子）+ 诊断价值（修了 4 处框架级 bug）+ 商业价值（7 个入库候选因子）。但需要做 P0 沉淀才能避免 v1 报告腐烂误导后人。
