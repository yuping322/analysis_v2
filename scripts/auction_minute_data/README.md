# 集合竞价 / 分钟数据管道

按 `docs/research/auction_minute_data_plan_20260723.md` 实施的独立研究工具。
代码、文档、配置全部在 `scripts/auction_minute_data/` 内，不修改 `analysis_v2`
核心层，不动 `data_cache/` 既有数据。

## 状态（2026-07-24）

| 阶段 | 结论 |
|---|---|
| D0 源能力盘点 | 见 [D0_SOURCE_ASSESSMENT_20260724.md](D0_SOURCE_ASSESSMENT_20260724.md) |
| 竞价前向采集工程 | GO（采集器按时点写盘 + PIT 元数据 + 缺日不伪造） |
| 竞价前向采集运维 | **GO via `tencent`**（`https://qt.gtimg.cn/q=`，500/批 12 线程 ≤ 0.5s，全 A 5513 行；需 `Referer: https://gu.qq.com/`） |
| 竞价历史回补 | 暂不 GO（EastMoney / BaoStock / Tushare 三源在 D0 中均无证据） |
| 5 分钟线多年回补 | NO-GO（EastMoney 对任意请求日期均返回 2026-05-26~2026-07-23 同一窗口） |

生产 provider 已设为 `--provider tencent`（pipeline.py 的 argparse 默认值）。
`eastmoney_fast` / `eastmoney_em` / `router` 仅供 mock 测试和退路探测，**不要**
挂在 cron / timer 上。

## 前向采集

每个交易日配置两次任务：

```bash
uv run python scripts/auction_minute_data/pipeline.py collect --date 2026-07-24 --label auction_0925
uv run python scripts/auction_minute_data/pipeline.py collect --date 2026-07-24 --label open_0930
```

输出位置 `data_cache/market_data/auction_snapshot/trade_date=YYYY-MM-DD/`，分别保存为
`auction_0925.parquet` 和 `open_0930.parquet`，避免第二次采集覆盖第一次采集。
每行带 `captured_at`、`source=market_spot`、`lineage=forward_capture`、
`capture_label`、`price`、`open_price`、`volume`、`amount`、
`is_limit_up`、`is_limit_down`；若源没有涨跌停价，两个 limit 字段为未知值，
不根据涨跌幅猜测。空数据只返回 `no_data`，不伪造分区。成功结果还会输出相对
`analysis_v2/core/all_symbols.txt` 的行数覆盖率。

## 生产部署

**首推 macOS launchd**（精确到秒 + 缺日跳过），把
[com.example.analysis_v2.auction-0925.plist](com.example.analysis_v2.auction-0925.plist)
（09:25:30）和
[com.example.analysis_v2.open-0930.plist](com.example.analysis_v2.open-0930.plist)
（09:30:30）分别拷贝到 `~/Library/LaunchAgents/` 后 `launchctl load -w` 启用。
launchd 通过
[run_auction_0925.sh](run_auction_0925.sh) /
[run_open_0930.sh](run_open_0930.sh) 调起 `pipeline.py preflight` →
`pipeline.py collect`，preflight 不通过时只写日志、不采集（按"缺日不伪造"）。

如果用 Linux / WSL 或者不能装 launchd，再用 [cron.example](cron.example)
（系统 cron 在秒级不可靠，仅作 09:25 / 09:30 整分触发，到点后命令内部 sleep 30
对齐 09:25:30 / 09:30:30）。

未到时点或网络抖动时，**不补写**、按缺日记录（见 D0 报告
"2026-07-24 前向采集实况"）。

## 第一个交易日 runbook（2026-07-27 周一）

1. 08:30 跑一次 `pipeline.py preflight` 确认 `ready: true`（tencent 通 + 写盘目标
   可写 + all_symbols.txt 可读）。不通过就先排查网络 / 权限，不要硬上 `collect`。
2. 09:25:30 / 09:30:30 由 timer 自动触发；不通过 preflight 时日志写
   "缺日"，不写分区。
3. 收盘后用
   `uv run python -c "import pandas as pd; print(pd.read_parquet('data_cache/market_data/auction_snapshot/trade_date=$(date +%F)').shape)"`
   验证今日落盘行数 ≥ 5000（理论上限 5513）。
4. 周末跑
   `ls data_cache/market_data/auction_snapshot/trade_date=*/ | sort`
   数交易日个数；缺日补在 D0 报告的"缺日台账"中。

## D0 源能力盘点

```bash
uv run python scripts/auction_minute_data/pipeline.py audit
```

静态盘点。历史深度、Tushare 积分和实际覆盖率必须在具备对应账号/网络后做
live probe，不能由适配器是否注册推断。

小样本实测命令（只输出 JSON，不写入缓存）：

```bash
uv run python scripts/auction_minute_data/pipeline.py probe --date 2026-07-23

# 验证接口实际历史窗口（不把请求日期当作返回深度）
uv run python scripts/auction_minute_data/pipeline.py history-probe \
  --source eastmoney --dates 2024-01-02 2025-01-02 2026-07-23
```

它分别探测 EastMoney、BaoStock、Tushare 的 5 个代表性股票的集合竞价和 5 分钟线，
记录 `ok`、`no_data`、异常类型、行数和耗时。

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
