# st_history — ST/退市 PIT 每日 backfill (Item 1 forward)

本目录对应 `docs/research/industry_rotation_research/15_gate1_decision.md §2` G4
INDETERMINATE 求解工作。`STFilter` (`analysis_v2/factors/exclusion/st_filter.py`)
已经有完整的 PIT 二分查找实现，但数据只有 3 份 snapshot (2026-05-08/11/12)。
本目录的 cron 负责每日扩展 PIT partition 覆盖。

## 数据源优先级

| 源 | API | 覆盖 | token / 费用 |
|---|---|---|---|
| akshare | `stock_zh_a_spot_em()` + 名称含 `ST/*ST/退` 关键字 | 仅"今天" | 免费 |
| tushare | `pro.stock_basic(list_status='D,L')` | 退市 + ST 当前 | 需 token (积分门槛) |
| 东方财富 archive / Wind / Choice | 付费接口 | 2014-2024 完整 | 付费 |

`scripts/research/st_history_backfill.py` v1 实现 akshare 路径（每日跑）。
历史区间 (2014-2024) 需要用户拍板 Wind/Choice 后另写 backfill 脚本，**不在本目录职责范围**。

## 安装 / 验证 / 卸载

```bash
./scripts/st_history/setup-launchd.sh install
./scripts/st_history/setup-launchd.sh verify
./scripts/st_history/setup-launchd.sh remove
./scripts/st_history/setup-launchd.sh logs
```

## 调度

- 工作日 17:30 CST（错开 announcement_pit 三档 + news_sentiment 16:30 + consensus_snapshot 16:35/17:00）
- 拉 akshare 全 A 实时快照 → 名称含 `ST/*ST/退` 关键字的标的视为 ST=True
- 落 `data_cache/market_data/meta/st_history/date=YYYY-MM-DD/data.parquet`
- 显式 `pa.schema([date, symbol, is_st, name, _source])` 防漂移

## 下游消费

`analysis_v2/factors/exclusion/st_filter.py::STFilter.st_set_for_date(date)` 已经
会扫 `date=` 目录二分查找，新 partition 自动可用，无需改 STFilter 代码。

## 第一次自动 fire 后验证 (passive)

```bash
# 17:35 左右 (cron 触发后 5 分钟)
tail -20 logs/st_history_backfill.log
ls -la data_cache/market_data/meta/st_history/date=$(date +%F)/
```

期望：
- log 末尾 `backfill start` + `backfill end rc=0`
- partition 目录存在 + 至少含几行 ST 标的
