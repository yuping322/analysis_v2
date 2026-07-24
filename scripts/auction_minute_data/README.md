# 集合竞价 / 分钟数据管道

按 `docs/research/auction_minute_data_plan_20260723.md` 实施的独立研究工具。

## 前向采集

每个交易日配置两次任务：

```bash
uv run python scripts/auction_minute_data/pipeline.py collect --date 2026-07-24 --label auction_0925
uv run python scripts/auction_minute_data/pipeline.py collect --date 2026-07-24 --label open_0930
```

采集默认使用脚本内并发分页的 `eastmoney_fast` provider；它将东方财富约 59 个分页
并发拉取，避免统一路由 8 秒串行超时。如需对照旧实现，可使用
`--provider eastmoney_em` 或 `--provider router`。

输出位置为 `data_cache/market_data/auction_snapshot/trade_date=YYYY-MM-DD/`，分别保存为
`auction_0925.parquet` 和 `open_0930.parquet`，避免第二次采集覆盖第一次采集。
每行带 `captured_at`、`source=market_spot`、`lineage=forward_capture`、
`capture_label`、`price`、`open_price`、`volume`、`amount`、
`is_limit_up`、`is_limit_down`；若源没有涨跌停价，两个 limit 字段为未知值，
不根据涨跌幅猜测。空数据只返回 `no_data`，不伪造分区。成功结果还会输出相对
`analysis_v2/core/all_symbols.txt` 的行数覆盖率。

## D0

```bash
uv run python scripts/auction_minute_data/pipeline.py audit
```

这是静态盘点。历史深度、Tushare 积分和实际覆盖率必须在具备对应账号/网络后做
live probe，不能由适配器是否注册推断。

小样本实测命令如下；该命令只输出 JSON，不写入缓存：

```bash
uv run python scripts/auction_minute_data/pipeline.py probe --date 2026-07-23

# 验证接口实际历史窗口（不把请求日期当作返回深度）
uv run python scripts/auction_minute_data/pipeline.py history-probe \
  --source eastmoney --dates 2024-01-02 2025-01-02 2026-07-23
```

它分别探测 EastMoney、BaoStock、Tushare 的 5 个代表性股票的集合竞价和 5 分钟线，
记录 `ok`、`no_data`、异常类型、行数和耗时。该结果用于 D0 的历史深度/覆盖率判断，
不会把单个股票成功误判成全市场可回补。

## D3 执行假设复核

前向样本积累后，用同一交易日的竞价快照和日线行情重放：

```bash
uv run python scripts/auction_minute_data/execution_replay.py \
  --auction-file data_cache/market_data/auction_snapshot/trade_date=YYYY-MM-DD/auction_0925.parquet \
  --output data_cache/temp/research/auction_execution_replay_<run_id>
```

日线行情由 `FactorCache.load_market_panel()` 统一加载，不直接遍历日线分区。
输出 `result.json`、`report.md`、`manifest.json` 和逐行 `replay.parquet`。没有可对齐样本时
输出 `no_data`，不生成虚假的误差结论。
