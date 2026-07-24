# 公告真实发布时间 PIT

本目录对应 `docs/research/announcement_pit_plan_20260723.md`，代码和测试均独立于
`analysis_v2/` 核心包。它实现四个小入口：

- `contract.py`：PIT 事件契约、粗去重、按 `ann_date` 分区读写。
- `d0_probe.py`：AKShare/Tushare 能力探针、候选源登记表、100 行人工核验工作表。
- `collector.py`：每日公告流 + 龙虎榜前向轮询，分别记录 `published_at` 和 `first_seen_at`。
- `sensitivity.py`：PEAD/LHB 的 `legacy_all_t1` 与 `known_at` 日线代理回放。

## 运行

在仓库根目录执行：

```bash
# D0：先探针，默认探测今日；节假日可指定一个有数据的日期区间
uv run python -m scripts.research.announcement_pit.d0_probe \
  --start 2026-07-23 --end 2026-07-23 --json

# D1：每日轮询，默认 AKShare + Tushare + 龙虎榜；没有 token 的源会记录为失败/未配置
uv run python -m scripts.research.announcement_pit.collector \
  --date 2026-07-23 --json

# D3：已有事件数据后运行敏感性报告
uv run python -m scripts.research.announcement_pit.sensitivity \
  --start 2020-01-01 --end 2026-07-23 --json
```

D0 的 `sample_100.csv` 是人工核验模板。人工从巨潮原始公告填入
`reference_published_at` 和 `match` 后，重新执行：

```bash
uv run python -m scripts.research.announcement_pit.d0_probe \
  --start 2026-07-23 --end 2026-07-23 \
  --reference-csv data_cache/temp/research/<d0_run>/sample_100_reviewed.csv
```

只有人工核验样本达到 100 且一致率至少 95%，D0 才会输出
`GO_MINUTE_AUTHORITY_CANDIDATE`。在此之前任何源都不会被当作分钟级权威源。

## 输出

事件数据追加到：

```text
data_cache/market_data/announcement_pit/ann_date=YYYY-MM-DD/data.parquet
```

每次运行的审计产物追加到：

```text
data_cache/temp/research/<run_id>/{result.json,report.md,manifest.json}
```

D0 额外输出 `sample_100.csv`，D3 额外输出 `known_at_returns.csv`。

核心语义：

- `published_at`：源明确给出的发布日期时间，缺失时保持空。
- `first_seen_at`：本采集器第一次看到记录的时间，只能证明“不晚于此刻”。
- `precision=minute`：`published_at` 含日期和时分秒。
- `precision=date`：只有日期；D3 默认按盘后、次交易日开盘的保守代理处理。
- 当前仓库已有适配器主要只提供日期，因此 D0 在未完成人工比对前会保持待定，不会伪造分钟。

