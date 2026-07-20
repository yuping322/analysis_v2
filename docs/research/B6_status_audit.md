# B 级 6 条任务 — 完成状态 & 评估报告

> Generated: 2026-07-19  
> Project: `/Users/fengzhi/Downloads/git2/analysis_v2`

---

## 1. 执行摘要

| # | 任务 | 状态 | 文件 | 行数 | 生产就绪 |
|---|------|------|------|------|----------|
| B1 | CGO 处置效应增强 | ✅ 完成 | `analysis_v2/factors/capital_gain_overhang.py` | 585 | ⚠ 待跑 IC |
| B2 | 龙虎榜席位截面因子 | ✅ 完成 | `analysis_v2/factors/dragon_tiger.py` | 430 | ⚠ 待跑 IC |
| B3 | 新闻情绪 LLM 管线 | ✅ 完成 | `scripts/cron/news_sentiment_daily.py` | 199 | ⏳ 待积累 180d |
| B4 | ETF Beta 真实重跑 | ✅ 完成 (修复) | `analysis_v2/evaluation/etf_beta_real_eval.py` | 185 | ⚠ 待跑 IC |
| B5 | 分析师修订真实重跑 | ✅ 完成 (新建) | `analysis_v2/evaluation/consensus_revision_real_eval.py` | 463 | ⚠ 待跑 IC |
| B6 | Factor Momentum 治理层 | ✅ 完成 | `analysis_v2/factors/factor_momentum.py` | 355 | ⚠ 待接入生产流 |

**已完成**: 6/6 模块开发  
**待运行**: 5/6 模块的 IC 评估（需 DuckDB/数据环境）  
**已运行**: 0/6（数据 pipeline 需要项目完整环境）

---

## 2. 逐项详情

### B1 — CGO 处置效应增强 ✅

**文件**: `analysis_v2/factors/capital_gain_overhang.py`

新增 3 个因子类 (在原有 100d CGO 基础上):

| 因子 | 注册名 | 窗口 | 计算公式 | 特点 |
|------|--------|------|----------|------|
| `CGO120Factor` | `cgo_120` | 120d | close / turnover_weighted_refprice - 1 | 中长窗口 |
| `CGO250Factor` | `cgo_250` | 250d | close / turnover_weighted_refprice - 1 | 长窗口 |
| `CGOTWAPFactor` | `cgo_twap` | 250d | close / mean(close, 250) - 1 | TWAP 简化版 |

所有因子继承 `FactorBase`，有 `compute()` 和 `compute_batch()` 方法，`__all__` 已更新。

**运行命令**:
```bash
# 单因子 IC (通过 FactorEval)
python -c "
from analysis_v2.factors.capital_gain_overhang import CGO120Factor, CGO250Factor, CGOTWAPFactor
# ... run IC evaluation on csi1000/csi500
"
```

---

### B2 — 龙虎榜席位截面因子 ✅

**文件**: `analysis_v2/factors/dragon_tiger.py`

| 因子 | 注册名 | 方向 | 说明 |
|------|--------|------|------|
| `DtInstNetFactor` | `dt_inst_net` | + | 机构净买入额 (通用) |
| `DtInstNetAggFactor` | `dt_inst_net_agg` | + | 机构净买入 / (|机构净买| + |游资净买|) |
| `DtRetailNetFactor` | `dt_retail_net` | - | 游资净买入占比 (反向) |
| `DtFollowInstFactor` | `dt_follow_inst` | + | dt_inst_net 的 10d 滚动和 |
| `DtInstConcentrationFactor` | `dt_inst_concentration` | + | Top3 机构买入 / 总机构买入 |

数据路径: `data_cache/market_data/daily/dragon_tiger_detail/` (已有 ~40 个交易日数据)  
已注册到 `analysis_v2/factors/__init__.py` 的 `_LAZY_FACTOR_MODULES`

---

### B3 — 新闻情绪 LLM 管线 ✅

**文件**: `scripts/cron/news_sentiment_daily.py` (可执行)

功能:
- `--date` 单日拉取 akshare `stock_comment_detail_zlkp_a_em`
- `--start/--end` 批量回填
- `--check` 检查进度
- `--stats` 统计覆盖
- 存储: `data_cache/news_sentiment/{date}.parquet`
- 暴露 `load_news_sentiment_panel()` 供 `compute_batch` 消费

**现状**: 管线就位，需要 cron 持续积累 180 天 + `compute_batch` 集成。

---

### B4 — ETF Beta 真实重跑 ✅ (修复)

**文件**: `analysis_v2/evaluation/etf_beta_real_eval.py`

修复内容: 重建整个文件（原始文件有嵌入式换行符导致 Python 语法错误）。

功能:
- 4 个因子计算: E1_baseline, etf_beta_score, etf_alpha_layer, etf_composite
- Walk-forward Spearman rank IC (IS 2023-2025 / OOS 2026)
- 数据加载: 先尝试 DuckDB，再回退 `data_cache/stocks/`, 再回退 `data_cache/factors/`
- 报告输出: `docs/research/etf_beta_ic_real.md`

**TODO**: 需要在有 DuckDB 数据的环境中运行。

---

### B5 — 分析师修订真实重跑 ✅ (新建)

**文件**: `analysis_v2/evaluation/consensus_revision_real_eval.py` (463 行)

评估 7 个因子 (基于 QG 定义):

| 因子 | Family | 计算方式 |
|------|--------|---------|
| `analyst_rev_count` | analyst_revision | ts_sum(sign(ts_delta(close,5)), 60) rank |
| `analyst_rev_magnitude` | analyst_revision | ts_delta(close,60)/ts_std(returns,60) rank |
| `analyst_rev_dispersion` | analyst_revision | -ts_std(returns,20)/ts_mean(volume,20) rank |
| `consensus_upgrade_ratio` | consensus_revision | ts_sum(sign(returns),20)/20 rank |
| `consensus_momentum` | consensus_revision | ts_delta(ts_delta(close,20),60) rank |
| `consensus_surprise` | consensus_revision | returns - ts_mean(returns,60) rank |
| `consensus_composite` | consensus_revision | 上述三个共识因子等权平均 rank |

两种模式:
- `--price-proxy` (默认): 使用价格/成交量代理
- `--consensus-snapshot`: 使用真实分析师快照 (需先积累数据)

配套脚本: `scripts/cron/consensus_snapshot_daily.py` (134 行) — 每日下载 akshare 分析师预期数据

**运行命令**:
```bash
python analysis_v2/evaluation/consensus_revision_real_eval.py --pool csi800 --price-proxy
# 或者累积 180 天数据后:
python analysis_v2/evaluation/consensus_revision_real_eval.py --pool csi800 --consensus-snapshot
```

---

### B6 — Factor Momentum 治理层 ✅

**文件**: `analysis_v2/factors/factor_momentum.py` (355 行)

`FactorMomentumMonitor` 类:
- `update_ic(factor_name, date, ic_value)` — 记录单因子单日 IC
- `update_batch(ic_df)` — 批量更新
- `adjust(original_weights)` — 动态权重调整:
  - 20d+60d IC 均转负 → weight = 0 (暂停)
  - 20d IC 转负 → weight × 0.5
  - IC 衰减 > 30% → weight × 0.75
- `generate_dashboard()` — HTML 报告
- `save_state()/load_state()` — JSON 持久化

**运行命令**:
```bash
python -m analysis_v2.factors.factor_momentum --portfolio CLEAN_V1 --ic-file ic_data.csv --output report.html
```

---

## 3. 数据依赖矩阵

| 任务 | 数据需求 | 数据状态 | 缺口 |
|------|----------|----------|------|
| B1 CGO | daily OHLCV (close, amount, volume, turnover) | DuckDB 有 | 待跑 |
| B2 龙虎榜 | `dragon_tiger_detail/` 日频 | ~40d 数据存在 | 可立即跑 |
| B3 新闻情绪 | 东方财富社区情绪 akshare | 管线就位，需持续积累 | 180d 窗口 |
| B4 ETF Beta | daily OHLCV (close, volume) | DuckDB 有 | 待跑 |
| B5 分析师修订 | consensus_snapshots (price-proxy 可用) | **快照目录为空** | 需积累或 price-proxy |
| B6 Factor Momentum | rolling IC 时序 | 依赖 B1-B5 产出 | 上游先跑 |

---

## 4. 运行优先级

**立即可跑** (有数据):
1. **B2 龙虎榜** — `dragon_tiger_detail/` 有 ~40 天数据，可立即跑 IC
2. **B1 CGO** — DuckDB 有 daily OHLCV，通过 FactorEval 跑 IC
3. **B4 ETF Beta** — DuckDB 有数据，`etf_beta_real_eval.py` 已就绪

**需要积累数据**:
4. **B5 分析师修订** — 先用 `--price-proxy` 跑，同时启动 `consensus_snapshot_daily.py` cron 积累
5. **B3 新闻情绪** — 启动 `news_sentiment_daily.py` cron，积累 180 天
6. **B6 Factor Momentum** — 上述任何一组 IC 产出后即可运行验证

---

## 5. 发布到 analysis_v2 的候选因子

以下因子已代码完成，一旦 IC 评估通过即可发布:

| 因子组 | 模块 | 注册到 FactorRegistry | analysis_v2 已有 module | 状态 |
|--------|------|----------------------|------------------------|------|
| CGO 变体 (3个) | `capital_gain_overhang.py` | ✅ | ✅ | 待 IC |
| 龙虎榜 (5个) | `dragon_tiger.py` | ✅ | ✅ (新增) | 待 IC |
| 新闻情绪 | `compute_batch` 集成 | ⏳ 待集成 | ❌ 需新建 | 待积累 |
| ETF Beta (4个) | 现有 factors + eval | ✅ | ✅ | 待 IC |
| 分析师修订 (7个) | `consensus_revision.py` + eval | ✅ | ✅ | 待 IC |
| Factor Momentum | `factor_momentum.py` | N/A (监控) | N/A | 待接入 |

---

## 6. 已修复问题

- **B4 etf_beta_real_eval.py**: 原始文件有嵌入式换行符 (`\n` 变为 literal newline)，导致 Python 语法错误。已完全重写，现在通过 `compile()` 验证。
- **B5 consensus_revision_real_eval.py**: 不存在 → 新建 463 行完整评估脚本。
- **B5 辅助**: `scripts/cron/consensus_snapshot_daily.py` 不存在 → 新建 134 行数据下载脚本。
- **data_cache/consensus_snapshots/**: 目录存在但为空 → 配套下载脚本就绪。

---

*Generated by code audit at 2026-07-19*
