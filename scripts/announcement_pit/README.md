# announcement_pit — 公告真实发布时间 PIT 前向采集 (D1)

本目录对应 `docs/research/announcement_pit_plan_20260723.md` D1 + D3 实施，
由 `scripts/research/announcement_pit/` 提供 python 模块 (`collector.py` /
`d0_probe.py` / `sensitivity.py` / `contract.py` / `enrich.py`)，
本目录只负责把 collector 接入 launchd 调度 + 装/查/卸 + 日志。

## 三档轮询（per spec §4）

| 档 | 时间 (CST) | plist label | 触发窗口 |
|---|---|---|---|
| 盘前 | 08:30 | `com.example.analysis_v2.announcement-pit-0830` | 工作日 08:30 |
| 盘中 | 11:00 | `com.example.analysis_v2.announcement-pit-1100` | 工作日 11:00 |
| 盘后 | 22:00 | `com.example.analysis_v2.announcement-pit-2200` | 工作日 22:00 |

三档都早于 news_sentiment (16:30) 和 consensus_snapshot (16:35)，
不与现有 cron 抢 akshare / tushare。

## 安装 / 验证 / 卸载

```bash
# 安装三个 plist 到 ~/Library/LaunchAgents 并 launchctl load -w
./scripts/announcement_pit/setup-launchd.sh install

# 验证 3 个 job 都 loaded + plist 存在 + 日志目录存在
./scripts/announcement_pit/setup-launchd.sh verify

# 卸载
./scripts/announcement_pit/setup-launchd.sh remove

# tail 日志
./scripts/announcement_pit/setup-launchd.sh logs
```

## 调度后第一个工作日验证 (passive)

```bash
# 8:35 左右 (盘前档触发后 5 分钟)
tail -20 logs/announcement_pit_collect.log
ls -la data_cache/market_data/announcement_pit/ann_date=$(date +%F)/
```

期望看到：
- `logs/announcement_pit_collect.log` 末尾出现 `collect start` + `collect end rc=0`
- `data_cache/market_data/announcement_pit/ann_date=YYYY-MM-DD/data.parquet` 存在

## 已知依赖

- D0 巨潮能力探针必须先完成（用户在 sample_100.csv 填入人工核验，
  一致率 ≥ 95% 才能用作分钟级权威源）。详见
  `scripts/research/announcement_pit/README.md`。
- 即便 D0 未完成，D1 仍可启动：collector 落 `first_seen_at`（我方首见时刻）
  这一字段独立于 D0 权威源裁决，是 D3 sensitivity 的有效输入。

## 与其他 launchd job 的错峰

| job | 时间 | 数据源 | 备注 |
|---|---|---|---|
| announcement_pit 0830 | 工作日 08:30 | akshare / tushare / event_live | 盘前 |
| announcement_pit 1100 | 工作日 11:00 | 同上 | 盘中 |
| announcement_pit 2200 | 工作日 22:00 | 同上 | 盘后 |
| news_sentiment | 工作日 16:30 | akshare 快讯 + 情感 | — |
| consensus_snapshot collect | 工作日 16:35 | akshare 分析师评级 | — |
| consensus_snapshot healthcheck | 工作日 17:00 | （不拉数据） | 检查 collect 落盘 |
