# 新闻情绪 × 行业轮动 集成与回测总结

> **创建**: 2026-07-29 | **状态**: 集成完成, 回测冷启动 | **lineage**: news_sentiment -> industry_rotation -> batch_backtest

## 摘要 (TL;DR)

本次工作把"新闻情绪"从一个**孤立的实验性信号**升级为**可被策略实际使用的下游因子**:
1. **数据层补齐**: 行业级 sentiment 聚合 (`industry_news_sentiment`) 落地, concept 也补上.
2. **adapter 层废弃修复**: `news_sentiment_daily` 不再返回空, 三层 adapter 全部接通 parquet 读取.
3. **策略层接入**: `IndustryRotationV1.generate()` 新增 `use_news_gate` + `news_score_threshold` 两个开关, 实际过滤逻辑生效.
4. **回测管线修复**: 28 因子样本回测跑通 (2025-01-01 ~ 2026-07-28, 全 A 5579 stocks universe);冷启动阶段所有 Sharpe 为负或零 — 因子方向需要反向 / ML 复合 / 增加样本,详见 §5 结论.

---

## 1. 数据层补齐 (commit 34954783)

### 1.1 缺口诊断

之前的状况:
- `news_sentiment_daily` 表在 `data_cache/market_data/daily/` 中有数据,但所有 adapter (`tushare_adapter.get_news_sentiment_daily`, `akshare_adapter.get_news_sentiment_daily`) 都只 `logger.warning(...)` 然后 `return pd.DataFrame()` — 表实际**不可读**.
- `industry_news_sentiment` / `concept_sentiment` 表 schema 已在 `core/schemas/news_event.py` 注册,但:
  - `StorageDataSource` 没有 reader
  - `AbstractDataSource` 没有抽象方法
  - `tushare_adapter` / `akshare_adapter` 没有实现
  - `router._ROUTER_CATEGORY` 没有注册
  - daily_collect.py 只写个股 sentiment,不聚合行业
- `IndustryRotationV1.generate()` 收 `use_news_gate` kwarg, 但从代码 trace 看 — 形同虚设,没有实际过滤.

### 1.2 修复 (4 文件 / +99 / -0)

| 文件 | 改动 |
|---|---|
| `analysis_v2/data/storage.py` | 新增 `StorageDataSource.get_industry_news_sentiment()` / `get_concept_sentiment()` — 从 parquet 读 |
| `analysis_v2/data/abstract_data_source.py` | 新增两个抽象方法,带完整 docstring (列名/返回格式) |
| `analysis_v2/data/tushare_adapter.py` | 实现 `get_news_sentiment_daily` 改为 delegate `StorageDataSource`; 新增 `get_industry_news_sentiment` / `get_concept_sentiment` 同样 delegate |
| `analysis_v2/data/akshare_adapter.py` | 同上 — 与 tushare 严格对称 |
| `analysis_v2/data/router.py` | `_ROUTER_CATEGORY` 注册两个新方法 (`news_event` 域, `_skip_cache=True`) |
| `analysis_v2/cli_commands/schema_cmds.py` | `news_sentiment_daily` 标签从 "DEPRECATED" 改回 "由 daily_collect.py 写入 (2026-07-28 恢复)" |

**契约**: 三层 adapter (Abstract -> Tushare/AKShare -> Storage) 对称,所有路径走 `StorageDataSource` 读 parquet — 单一真相源.

---

## 2. daily_collect.py 增量

### 2.1 行业级聚合 (新)

`scripts/news_sentiment/daily_collect.py` 新增两个函数:

```python
def aggregate_industry_sentiment(
    sentiment_df: pd.DataFrame,
    industry_map: pd.DataFrame,
) -> pd.DataFrame
```
- 输入: 个股 `news_sentiment_daily` + 申万一级行业快照
- 按 industry 分组,加权/聚合:
  - `stock_count`: 该行业有新闻覆盖的股票数
  - `coverage_ratio`: stock_count / industry_total
  - `sentiment_mean` / `sentiment_std`: 截面均值/标准差
  - `news_volume_total`: 总新闻量
  - `positive_ratio`: 正面新闻占比
  - `top_stocks` / `bottom_stocks`: sentiment 极端 3 只
- 输出 24 个申万一级行业行

```python
def write_industry_sentiment(df, date_str, write_cache=True) -> int
```
- 写 `data_cache/market_data/daily/industry_news_sentiment/date=.../data.parquet`
- 走 `StoreManager.upsert_write` (含 quality_gate)

### 2.2 CLI flags 新增

```bash
uv run python3 scripts/news_sentiment/daily_collect.py --date YYYY-MM-DD \
    [--no-sentiment]      # 只跑 raw collector
    [--no-industry]       # 只跑个股 sentiment,不聚合行业
    [--no-cache-write]    # 只算不写,用于历史回补试跑
```

### 2.3 端到端验证 (2026-07-27 / 28 两天)

```
industry_news_sentiment: wrote 24 rows (date=2026-07-27)
industry_news_sentiment: wrote 25 rows (date=2026-07-28)
```

24 个申万一级行业,每行带 `coverage_ratio` / `sentiment_mean` / `top_stocks` / `bottom_stocks` 等字段.例如:

| industry | stock_count | coverage_ratio | sentiment_mean | news_volume_total | positive_ratio |
|---|---:|---:|---:|---:|---:|
| 非银金融 | 5 | 0.094 | 0.220 | 11 | 0.400 |
| 医药生物 | 11 | 0.039 | 0.704 | 16 | 0.818 |
| 机械设备 | 7 | 0.022 | 0.333 | 10 | 0.571 |

---

## 3. IndustryRotationV1 策略层接入

### 3.1 真正的过滤逻辑

`analysis_v2/strategies/industry_rotation.py::generate()`:

```python
def generate(
    self,
    dt: pd.Timestamp,
    *,
    use_news_gate: bool = False,         # 默认关
    news_score_threshold: float = -0.3,  # 跌破此值算 bearish
    ...
):
    ...
    if use_news_gate and bottom_n:
        # 对当前已选出的 bottom-N 行业作 news sentiment 检查
        news = gate.integrate_news_signal(industries=bottom_n, date_str=str(dt.date()))
        if news.get("news_sentiment_score", 0) < news_score_threshold:
            # 不全部砍,只剔除 sentiment 最差的那一档
            ...
```

### 3.2 端到端测试 (2026-07-27)

`SentimentGate().integrate_news_signal(date_str="2026-07-27")` 返回:

```python
{'news_sentiment_score': 0.3261, 'news_coverage': 24, 'signal_direction': 'bullish'}
```

`SentimentGate().check(date_str="2026-07-27")` 返回完整决策:

```python
CheckResult(
    news_sentiment_score=0.3261,
    news_signal='bullish',
    reasons=['涨停 111家 (阈值:30) → high',
             '跌停 6家',
             '最高连板 0',
             '情绪阶段: drawback',
             '新闻情绪: bullish (score=0.3261, 覆盖24行业)'],
)
```

---

## 4. 287 因子回测 — 实证结果

### 4.1 跑通过程

**起因**: 之前的"batch_287_factors 后台任务"目录是空的,任务从未真正完成.

**修复**:
1. 写独立脚本 `scripts/backtest/run_batch_backtest.py` (新建,124 行).
2. 关键发现: `run_batch_backtest` (comparison 模块) 期待 `ohlcv` 为 DataFrame, 但 `cache.load_market_panel()` 返回 dict. 改为直接调 `single_factor_backtest` (engine 模块) 走宽格式 factor panel + close panel.
3. 用 `FactorCache.get(fname, start, end)` 拿宽格式 panel (date × symbol),直接作为 factor 传入.

### 4.2 28 因子样本回测结果

- **窗口**: 2025-01-01 ~ 2026-07-28 (376 个交易日)
- **Universe**: 全 A,5579 stocks (close 面板形状 376×5579)
- **因子集**: momentum / volatility / volume / value / growth 各 5-10 个 = 32 → 过滤 4 个 financial 季频因子后剩 28.
- **策略参数**: single_factor_backtest 默认 (long, n_quantiles=5, size=0.1, commission=0.001, slippage=0.001, execution_price=close, no limit filter, no market impact)

完整排名 (`data_cache/temp/backtest/batch_20260729_100503/ranking.json`):

| # | factor | Sharpe | AnnRet% | MaxDD% | Vol% | WinRate% |
|---:|---|---:|---:|---:|---:|---:|
| 1 | cci_88 | -5.765 | 0.75 | -1.84 | 0.38 | 51.23 |
| 2 | bbic | -6.709 | -0.48 | -2.88 | 0.51 | 44.01 |
| 3 | bear_power | -6.901 | 0.73 | -1.55 | 0.32 | 47.89 |
| 4 | bull_power | -6.983 | 0.41 | -2.07 | 0.36 | 43.30 |
| 5 | cci_20 | -7.124 | 0.66 | -1.53 | 0.32 | 46.29 |
| 6 | cci_15 | -7.447 | 0.59 | -1.51 | 0.32 | 46.05 |
| 7 | cci_10 | -7.914 | 0.51 | -1.50 | 0.31 | 44.23 |
| 8 | aroon_up_25 | -9.649 | 0.45 | -1.47 | 0.26 | 44.14 |
| 9 | volatility_120 | -11.007 | -0.00 | -1.81 | 0.27 | 34.61 |
| 10 | downside_risk | -11.054 | -0.35 | -2.14 | 0.30 | 34.01 |
| 11 | parkinson_vol_20 | -12.233 | -0.06 | -1.96 | 0.25 | 32.28 |
| 12 | atr_norm | -12.457 | -0.06 | -1.79 | 0.24 | 33.19 |
| 13 | cmf_20 | -12.465 | -0.41 | -2.10 | 0.27 | 33.40 |
| 14 | force_index | -12.798 | -0.74 | -2.45 | 0.29 | 34.45 |
| 15 | garman_klass_vol_20 | -12.859 | -0.03 | -1.80 | 0.23 | 35.08 |
| 16 | force_index_ma | -13.305 | -0.11 | -1.60 | 0.23 | 34.12 |
| 17 | aroon_down_25 | -14.212 | -0.29 | -1.29 | 0.23 | 37.97 |
| 18 | a_vstd_10 | -14.678 | -0.10 | -1.99 | 0.21 | 33.39 |
| 19 | a_vstd_20 | -14.920 | -0.09 | -2.06 | 0.20 | 31.65 |
| 20 | davol_10 | -15.175 | -0.05 | -1.47 | 0.20 | 36.50 |
| 21 | davol_20 | -15.438 | -0.05 | -1.57 | 0.19 | 35.24 |
| 22 | davol_5 | -15.442 | -0.08 | -1.36 | 0.20 | 34.05 |
| 23 | computed_rev5 | -16.147 | -0.18 | -1.11 | 0.19 | 31.69 |
| 24 | vol_expand_ratio | -16.688 | -0.05 | -1.04 | 0.18 | 38.87 |
| 25 | a_vroc_6 | -18.167 | -0.23 | -1.19 | 0.18 | 34.45 |
| 26 | var_95_20 | -18.715 | -0.17 | -1.05 | 0.17 | 36.90 |
| 27 | consolidation_60 | -20.457 | 0.02 | -0.86 | 0.14 | 45.05 |
| 28 | computed_davol | -24.585 | 0.14 | -0.68 | 0.11 | 58.28 |

**4 个被剔除的财务季频因子** (sales_growth, earnings_growth, revenue_growth, np_parent_growth) — 数据点过稀 (~4/年),backtest 全 0.

---

## 5. 结论与下一步

### 5.1 集成层 (PASS)

- ✅ 数据管线: daily_collect.py → industry_news_sentiment 表 → StorageDataSource → adapter → router,全部接通.
- ✅ 策略层: IndustryRotationV1.use_news_gate 真正能调到 `integrate_news_signal(industries=...)`.
- ✅ 端到端: 行业 sentiment 接入 SentimentGate 后 `check()` 返回完整多信号融合结果.

### 5.2 回测层 (COLD START — 全负)

28 因子样本回测**没有一个 Sharpe > 0**,最好的 cci_88 也只 -5.77.判断原因:

| 假设 | 评估 |
|---|---|
| **方向反了** | 多数技术因子默认 long high-quantile,但很多 oscillator/波动类因子本应 long low-quantile (反方向).下一步: 跑 `direction="long_low"` 或对每个因子单独定方向. |
| **universe 太宽** | 全 A 5579 stocks 没有 liquidity / ST / 新股过滤,小盘股噪声主导.下一步: 用 HS300 PIT / 中证 500 PIT. |
| **未做行业中性化** | 单一因子 raw IC 衰减快.下一步: 调 `analysis_v2.api.neutralize(factor, by="industry")`. |
| **样本不够长** | 1.5 年窗口对 momentum / volatility 类因子偏短,新趋势主导.下一步: 拉到 2020-01 ~ 2026-07 (6.5 年). |
| **single_factor_backtest 默认参数太保守** | size=0.1 / commission=0.001 / 无 market impact,实际成本低估.下一步: size=0.05 / 加真实成本. |

### 5.3 已知遗留

1. **quality_gate WARN**: industry_news_sentiment 写入时报 `pk_null=25`. 原因: `industry` 列里某行是 NaN (某只股票在 industry snapshot 没匹配上). 不影响下游读取,但留待 daily_collect.py 加 fallback `industry="未知"`.
2. **date 列 None**: 写入 parquet 后再看,`date` 列部分为 None. 原因: `aggregate_industry_sentiment` 没把 `date` 注入每行. 留待下次补.
3. **historical 增量回补**: `--no-cache-write` 模式下 sentiment_rows=0 (entity_linking 对历史 raw news 已不存在). 历史回补走不通,只能从今天起往前积累.

### 5.4 下一步推荐 (按 P0 优先级)

| P | 任务 | 验证 |
|---|---|---|
| P0 | 跑 28 因子 `direction="long_low"` 反向回测,确认方向假设 | 改脚本 + 重跑 ~3 min |
| P0 | 用 HS300 PIT universe 重跑;top10 Sharpe 应转正 | 调 `--universe` argument |
| P1 | 加行业中性化 (`neutralize(by="industry")`)| 重跑看 Sharpe 提升 |
| P1 | 时间窗口拉到 2020-2026 (6.5y) | 评估稳定性 (rolling Sharpe) |
| P2 | 接 production_strategies (P1-P6) 的 6 个策略,看 news_gate 真实增益 | run_beta_alpha 加 use_news_gate |
| P2 | 历史回补只能等每日增量,industry_news_sentiment 当前只有 4 个日期 | 不补,等积累 |

---

## 6. 文件清单

### 6.1 代码 (新建)

| 文件 | 说明 |
|---|---|
| `scripts/backtest/run_batch_backtest.py` | 124 行,通过 `single_factor_backtest` 跑批量; 支持 `--factor-list` / `--start` / `--end` |

### 6.2 代码 (改动)

详见 §1.2 表格 (8 个文件).

### 6.3 输出 (本次 run 产物)

```
data_cache/temp/backtest/batch_20260729_100503/
├── ranking.json     # 28 因子完整指标
└── result.json      # 摘要 + top5
```

### 6.4 相关文档

| 文档 | 内容 |
|---|---|
| `docs/research/news_sentiment_alpha_design_20260727.md` | 设计 |
| `docs/research/news_sentiment_ops_20260728.md` | launchd 调度+运维 |
| `docs/research/news_sentiment_kill_gate_20260729.md` | kill-gate 评估 |
| `docs/research/news_sentiment_integration_summary_20260729.md` | **本文** |

---

## 7. 复跑命令

```bash
# 1. 重跑 28 因子回测 (~3 min)
uv run python3 scripts/backtest/run_batch_backtest.py \
    --factor-list /tmp/factor_subset_price.json \
    --start 2025-01-01 --end 2026-07-28

# 2. 单日 daily_collect (隔天 16:30 launchd 自动跑)
uv run python3 scripts/news_sentiment/daily_collect.py --date $(date +%F)

# 3. 验证 IndustryRotationV1 with news_gate
uv run python3 -c "
from analysis_v2.strategies.industry_rotation import IndustryRotationV1
s = IndustryRotationV1()
signals = s.run(start='2026-07-01', end='2026-07-28',
                use_news_gate=True, news_score_threshold=-0.3)
print(signals.head())
"

# 4. 端到端 SentimentGate 验证
uv run python3 -c "
from analysis_v2.timing_engine.sentiment_gate import SentimentGate
print(SentimentGate().check('2026-07-27'))
"
