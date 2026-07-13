# 实时事件基础设施 — 文件级改造方案（改完即可跑）

> **状态**: 实施规格 v1 | **更新**: 2026-07-13
> **上游设计**: `docs/design/realtime_event_infra_plan.md`
> **数据源决策**: 以 **akshare + tushare** 为主。NewsNow 实测非股票内容占比高，
> 降级为可选补充源（默认关闭），不在本次范围内。

---

## 改动总览

| # | 文件 | 动作 | 内容 | 规模 |
|---|---|---|---|---:|
| 1 | `analysis_v2/core/schemas/news_event.py` | 修改 | 注册 `news_raw` 表 | +25 行 |
| 2 | `analysis_v2/core/config.py` | 修改 | `SIGNAL_LEDGER_PATH` 常量 | +3 行 |
| 3 | `analysis_v2/data/news/raw_collector.py` | **新增** | 快讯/政策新闻采集器 | ~200 行 |
| 4 | `analysis_v2/data/storage.py` | 修改 | `get_news_raw()` 读接口 | +15 行 |
| 5 | `analysis_v2/attribution/signal_ledger.py` | **新增** | 信号账本（DuckDB） | ~280 行 |
| 6 | `analysis_v2/attribution/judgment_log.py` | 修改 | **删除随机数模拟兜底** | -15 行 |
| 7 | `analysis_v2/attribution/cli.py` | 修改 | `ledger-backfill` / `ledger-report` | +60 行 |
| 8 | `analysis_v2/timing_engine/output.py` | 修改 | `LedgerHandler` | +45 行 |
| 9 | `analysis_v2/timing_engine/cli.py` | 修改 | `--ledger` 开关 | +5 行 |
| 10 | `analysis_v2/data/news/llm_scorer.py` | 修改 | `PROMPT_VERSION` + `is_fallback` | +15 行 |
| 11 | `analysis_v2/data/news/scorers/*.py`（4 个） | 修改 | 各自声明 `PROMPT_VERSION` | +4 行 |
| 12 | `analysis_v2/cli_commands/news.py` | 修改 | `collect-raw` / `afterhours-scan` | +180 行 |
| 13 | `tests/test_raw_collector.py` | **新增** | 采集器单测（mock adapter） | ~120 行 |
| 14 | `tests/test_signal_ledger.py` | **新增** | 账本单测（mock 行情） | ~120 行 |

实施顺序：1→2（常量）→ 3→4→13（采集线）→ 5→6→7→14（账本线）→ 8→9（engine 接线）
→ 10→11（LLM 版本化）→ 12（CLI 消费方）。每条线独立可合，互不阻塞。

---

## 1. `core/schemas/news_event.py` — 注册 news_raw

文件末尾追加（沿用文件内既有 `CacheTable(...)` 注册模式）：

```python
NEWS_RAW = CacheTable(
    name="news_raw",
    partition_by="date",              # date = first_seen_at 的自然日
    ttl_hours=1,
    schema={
        "date": "DATE",
        "content_hash": "VARCHAR",    # md5(source_id|title_norm)，全局去重键
        "cluster_id": "VARCHAR",      # md5(title_norm)，跨源同事件聚类
        "source_id": "VARCHAR",       # cls/em/sina/futu/ths/ts_npr/...
        "source": "VARCHAR",          # 中文源名
        "title": "VARCHAR",
        "content": "VARCHAR",
        "url": "VARCHAR",
        "pub_ts": "TIMESTAMP",        # 源声称的发布时间（尽力解析）
        "first_seen_at": "TIMESTAMP", # 本系统首次见到时间（Asia/Shanghai）
    },
    primary_key=["content_hash"],
    priority="P1",
    storage_layer="daily",
    frequency="daily",
    provider_method=None,             # 专职 collector 写入，不走 fetcher 自动 handler
    storage_entity_col=None,
)
TABLES.register(NEWS_RAW)
```

同时从 `cli_commands/schema_cmds.py` 的 `SOURCELESS_TABLES` 中**不要**移除
`news_sentiment_daily`（它依然靠 pipeline 供数），但追加注释指向 news_raw。

## 2. `core/config.py`

```python
# 信号账本（paper trading 触发记录 + 事后归因）
SIGNAL_LEDGER_PATH = CACHE_DIR / "signal_ledger.duckdb"
```

并加入文件底部 `__all__`（紧挨 `JUDGMENT_LOG_PATH` 处，约 924 行）。

## 3. `data/news/raw_collector.py`（新增）

```python
"""原始新闻事件采集器 — akshare/tushare 快讯与政策新闻按到达时间落盘

数据源（按优先级）:
    akshare get_news_flash()   五源快讯: cls/em/sina/futu/ths（无需 token）
    tushare get_news_flash()   pro.news（需高积分 token，失败静默跳过）
    tushare get_policy_news()  pro.npr 政策新闻（同上）

存储: data_cache/market_data/daily/news_raw/date=YYYY-MM-DD/data.parquet
去重: content_hash 主键，加载近 N 日已见 hash 过滤
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

from analysis_v2.core.config import CACHE_DIR

logger = logging.getLogger(__name__)

_SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
_BASE = CACHE_DIR / "market_data" / "daily" / "news_raw"
_PUNCT_RE = re.compile(r"[\s\W_]+", flags=re.UNICODE)

_COLUMNS = [
    "date", "content_hash", "cluster_id", "source_id", "source",
    "title", "content", "url", "pub_ts", "first_seen_at",
]


def _norm_title(title: str) -> str:
    """标题归一化：去空白/标点、小写 — 用于跨源聚类"""
    return _PUNCT_RE.sub("", str(title)).lower()


def _md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def _day_path(day: str):
    p = _BASE / f"date={day}"
    p.mkdir(parents=True, exist_ok=True)
    return p / "data.parquet"


def load_recent_hashes(days: int = 3) -> set[str]:
    hashes: set[str] = set()
    today = datetime.now(_SH_TZ).date()
    for i in range(days):
        f = _BASE / f"date={today - timedelta(days=i)}" / "data.parquet"
        if f.exists():
            try:
                hashes |= set(pd.read_parquet(f, columns=["content_hash"])["content_hash"])
            except Exception as e:
                logger.warning("load hashes %s: %s", f, e)
    return hashes


class RawNewsCollector:
    def __init__(self, ak_sources: list[str] | None = None, use_tushare: bool = True):
        self.ak_sources = ak_sources or ["cls", "em", "sina", "futu", "ths"]
        self.use_tushare = use_tushare

    # ── 各源拉取，统一为 _COLUMNS 前置形态 ────────────────────────

    def _fetch_ak_flash(self) -> pd.DataFrame:
        from analysis_v2.data.akshare_adapter import AkshareDataSource
        ds = AkshareDataSource()
        df = ds.get_news_flash(sources=self.ak_sources)
        if df.empty:
            return df
        # akshare 各源列差异: cls 有 pub_date+pub_time; sina 仅 pub_time 且 title==content
        pub_ts = df.get("pub_time")
        if pub_ts is None:
            pub_ts = df.get("pub_date")
        elif "pub_date" in df.columns:
            pub_ts = pub_ts.fillna(df["pub_date"])
        out = pd.DataFrame({
            "source_id": df["source_id"],
            "source": df.get("source", df["source_id"]),
            "title": df.get("title", "").astype(str).str.strip(),
            "content": df.get("content", "").astype(str),
            "url": df.get("url", ""),
            "pub_ts": pd.to_datetime(pub_ts, errors="coerce"),
        })
        return out

    def _fetch_ts_flash(self) -> pd.DataFrame:
        try:
            from analysis_v2.data.tushare_adapter import TushareDataSource
            ds = TushareDataSource()
            today = datetime.now(_SH_TZ).strftime("%Y-%m-%d")
            df = ds.get_news_flash(start_date=today, end_date=today, sources=["cls"])
            if df.empty:
                return df
            return pd.DataFrame({
                "source_id": "ts_" + df["source_id"].astype(str),
                "source": "tushare快讯",
                "title": df["title"].astype(str).str.strip(),
                "content": df.get("content", ""),
                "url": "",
                "pub_ts": pd.to_datetime(df.get("pub_time"), errors="coerce"),
            })
        except Exception as e:          # token 不足/无权限 → 静默降级
            logger.debug("tushare flash unavailable: %s", e)
            return pd.DataFrame()

    def _fetch_ts_policy(self) -> pd.DataFrame:
        try:
            from analysis_v2.data.tushare_adapter import TushareDataSource
            ds = TushareDataSource()
            today = datetime.now(_SH_TZ).strftime("%Y-%m-%d")
            df = ds.get_policy_news(start_date=today, end_date=today)
            if df.empty:
                return df
            return pd.DataFrame({
                "source_id": "ts_npr",
                "source": df.get("org", "政策新闻"),
                "title": df["title"].astype(str).str.strip(),
                "content": "",
                "url": df.get("url", ""),
                "pub_ts": pd.to_datetime(df.get("pub_date"), errors="coerce"),
            })
        except Exception as e:
            logger.debug("tushare npr unavailable: %s", e)
            return pd.DataFrame()

    # ── 主入口 ─────────────────────────────────────────────────────

    def poll_once(self, with_policy: bool = False) -> int:
        """拉一轮全部源，落盘新条目，返回新增条数"""
        frames = [self._fetch_ak_flash()]
        if self.use_tushare:
            frames.append(self._fetch_ts_flash())
            if with_policy:
                frames.append(self._fetch_ts_policy())
        raw = pd.concat([f for f in frames if not f.empty], ignore_index=True) \
            if any(not f.empty for f in frames) else pd.DataFrame()
        if raw.empty:
            return 0

        raw = raw[raw["title"].str.len() > 4].copy()          # 过滤空/垃圾标题
        now = datetime.now(_SH_TZ)
        raw["title_norm"] = raw["title"].map(_norm_title)
        raw["content_hash"] = (raw["source_id"] + "|" + raw["title_norm"]).map(_md5)
        raw["cluster_id"] = raw["title_norm"].map(_md5)
        raw["first_seen_at"] = pd.Timestamp(now.replace(tzinfo=None))
        raw["date"] = now.date()
        raw = raw.drop_duplicates("content_hash").drop(columns=["title_norm"])

        seen = load_recent_hashes()
        fresh = raw[~raw["content_hash"].isin(seen)]
        if fresh.empty:
            return 0

        day = str(now.date())
        path = _day_path(day)
        if path.exists():
            old = pd.read_parquet(path)
            fresh = (
                pd.concat([old, fresh[_COLUMNS]], ignore_index=True)
                .drop_duplicates("content_hash", keep="first")
            )
            n_new = len(fresh) - len(old)
        else:
            fresh = fresh[_COLUMNS]
            n_new = len(fresh)
        fresh.to_parquet(path, index=False)
        logger.info("news_raw poll: +%d (total today %d)", n_new, len(fresh))
        return max(n_new, 0)
```

要点：
- **不依赖 NewsNow**；tushare 两个接口在 token 权限不足时静默跳过（akshare 五源已够）。
- 幂等：同 hash 重复轮询零重复；当日文件 concat+dedup 覆写（几千行量级，成本可忽略）。
- `pub_ts` 尽力解析，缺失允许为 NaT——**first_seen_at 才是分析用的权威时间**。

## 4. `data/storage.py` — 读接口

仿 `get_news_sentiment_daily`（1037 行附近）追加：

```python
def get_news_raw(self, start_date=None, end_date=None, source_id=None, **kwargs) -> pd.DataFrame:
    where = []
    if start_date:
        where.append(f"date >= '{start_date}'")
    if end_date:
        where.append(f"date <= '{end_date}'")
    if source_id:
        where.append(f"source_id = '{source_id}'")
    return self._manager.read("news_raw", where=where, order_by=["first_seen_at DESC"])
```

## 5. `attribution/signal_ledger.py`（新增）

复刻 `judgment_log.py` 的 DuckDB 模式，**无任何模拟数据路径**：

```python
"""信号账本 — 每次信号触发的记录与事后归因（paper trading 核心产出）

表:
    triggers — 触发明细 (ts+symbol+signal_name 唯一)
    outcomes — 前向收益回填 (trigger_id × horizon)，行情缺失则不写、可查待回填
"""
from __future__ import annotations
import json, logging
from datetime import datetime
import duckdb
import pandas as pd
from analysis_v2.core.config import SIGNAL_LEDGER_PATH

logger = logging.getLogger(__name__)
_HORIZONS = [1, 5, 20]
_BENCHMARK = "000985.SH"   # 中证全指


class SignalLedger:
    def __init__(self, db_path=None):
        self._conn = duckdb.connect(str(db_path or SIGNAL_LEDGER_PATH))
        self._conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS seq_trigger_id;
            CREATE TABLE IF NOT EXISTS triggers (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_trigger_id'),
                ts TIMESTAMP NOT NULL,
                symbol TEXT NOT NULL,
                signal_name TEXT NOT NULL,
                direction TEXT, strength DOUBLE,
                source TEXT DEFAULT 'timing_scan',
                is_llm BOOLEAN DEFAULT FALSE,
                llm_fallback BOOLEAN DEFAULT FALSE,
                metadata TEXT,
                UNIQUE (ts, symbol, signal_name)
            );
            CREATE TABLE IF NOT EXISTS outcomes (
                trigger_id BIGINT, horizon_days INTEGER,
                entry_date DATE, forward_return DOUBLE,
                benchmark_return DOUBLE, excess_return DOUBLE,
                max_drawdown DOUBLE, filled_at TIMESTAMP,
                PRIMARY KEY (trigger_id, horizon_days)
            );
        """)

    def record(self, *, ts, symbol, signal_name, direction, strength,
               source="timing_scan", is_llm=False, llm_fallback=False,
               metadata=None) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO triggers "
            "(ts, symbol, signal_name, direction, strength, source, is_llm, llm_fallback, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [ts, symbol, signal_name, direction, float(strength), source,
             bool(is_llm), bool(llm_fallback),
             json.dumps(metadata or {}, ensure_ascii=False)],
        )

    def pending(self, horizon: int) -> pd.DataFrame:
        """已到期但未回填该 horizon 的 triggers"""
        return self._conn.execute("""
            SELECT t.* FROM triggers t
            LEFT JOIN outcomes o ON o.trigger_id = t.id AND o.horizon_days = ?
            WHERE o.trigger_id IS NULL
              AND t.ts < now() - INTERVAL (? + 2) DAY
        """, [horizon, horizon]).df()

    def backfill(self, data_source=None, horizons=_HORIZONS) -> int:
        """回填 outcomes。口径: entry = 触发次一交易日开盘价（缺开盘用收盘），
        基准 = 中证全指同窗口。行情缺失 → 跳过并 warning，绝不写模拟值。"""
        from analysis_v2.data.storage import StorageDataSource
        ds = data_source or StorageDataSource()
        n = 0
        for horizon in horizons:
            todo = self.pending(horizon)
            for _, t in todo.iterrows():
                bars = ds.get_stock_daily(t["symbol"],
                                          start_date=str(pd.Timestamp(t["ts"]).date()))
                bench = ds.get_index_daily(_BENCHMARK,
                                           start_date=str(pd.Timestamp(t["ts"]).date()))
                row = _compute_outcome(t, bars, bench, horizon)   # 纯函数，见下
                if row is None:
                    logger.warning("ledger backfill skip %s %s h=%d (no price)",
                                   t["symbol"], t["ts"], horizon)
                    continue
                self._conn.execute(
                    "INSERT OR IGNORE INTO outcomes VALUES (?, ?, ?, ?, ?, ?, ?, now())",
                    [int(t["id"]), horizon, *row],
                )
                n += 1
        return n

    def report(self, window_days: int = 30) -> pd.DataFrame:
        return self._conn.execute("""
            SELECT t.signal_name, t.source,
                   count(*)                                   AS n_triggers,
                   count(o.trigger_id)                        AS n_filled,
                   avg(CASE WHEN o.horizon_days=5  THEN o.excess_return END) AS avg_excess_5d,
                   avg(CASE WHEN o.horizon_days=20 THEN o.excess_return END) AS avg_excess_20d,
                   avg(CASE WHEN o.horizon_days=20 THEN
                        CASE WHEN o.excess_return>0 THEN 1.0 ELSE 0.0 END END) AS hit_rate_20d,
                   avg(CASE WHEN t.llm_fallback THEN 1.0 ELSE 0.0 END) AS fallback_ratio
            FROM triggers t LEFT JOIN outcomes o ON o.trigger_id = t.id
            WHERE t.ts >= now() - INTERVAL (?) DAY
            GROUP BY 1, 2 ORDER BY n_triggers DESC
        """, [window_days]).df()
```

`_compute_outcome(trigger, bars, bench, horizon)`：模块级纯函数（方便单测）。
entry = ts 之后第一根 bar 的 open（无 open 列用 close）；forward = entry 后第
horizon 根 bar 收盘；基准同窗口；max_drawdown = 持有期内最低收盘 / entry - 1。
任何一步数据不足 → 返回 `None`。

## 6. `attribution/judgment_log.py` — 拆雷

约 358-372 行，删除整个 `else: # ── Simulated data fallback ──` 分支
（`np.random.seed(...)` 起的 13 行），替换为：

```python
        else:
            logger.warning(
                "judgment outcomes: no price data available; "
                "%d judgments left unfilled (NO simulated data written)",
                len(judgments_df),
            )
```

若现有测试依赖模拟路径 → 测试改为注入 mock 行情 DataFrame，不保留生产污染路径。

## 7. `attribution/cli.py` — 账本子命令

`register()`（61 行起）追加两个 subparser：

```python
    pb = sub.add_parser("ledger-backfill", help="回填信号账本前向收益（无模拟数据）")
    pb.add_argument("--horizons", type=str, default="1,5,20")
    pb.set_defaults(handler=_cmd_ledger_backfill)

    pl = sub.add_parser("ledger-report", help="信号账本归因周报（按 signal_name 聚合）")
    pl.add_argument("--window", type=int, default=30)
    pl.add_argument("--out", type=str, default=None, help="markdown 输出路径（默认 TEMP_REPORTS_DIR）")
    pl.set_defaults(handler=_cmd_ledger_report)
```

`_cmd_ledger_report` 将 `SignalLedger.report()` 渲染 markdown 表 +
"未回填触发数"一节，写 `TEMP_REPORTS_DIR / "ledger" / f"{today}.md"`。

## 8. `timing_engine/output.py` — LedgerHandler

`SQLiteHandler` 之后追加：

```python
class LedgerHandler:
    """把 scan 事件中的逐信号明细写入 SignalLedger（与 SQLiteHandler 并存）"""

    def __init__(self, ledger=None):
        from analysis_v2.attribution.signal_ledger import SignalLedger
        self._ledger = ledger or SignalLedger()
        self._lock = threading.Lock()

    def __call__(self, event: OutputEvent) -> None:
        if event.type != "scan" or event.scan_result is None:
            return
        sr = event.scan_result
        with self._lock:
            try:
                for sig in [*sr.minute_signals, *sr.daily_signals]:
                    if sig.direction in ("buy", "sell") or sig.metadata.get("action"):
                        self._ledger.record(
                            ts=event.timestamp, symbol=sig.symbol,
                            signal_name=sig.signal_name,
                            direction=sig.direction, strength=sig.strength,
                            source="timing_scan",
                            is_llm=sig.signal_name.startswith("llm_"),
                            llm_fallback=bool(sig.metadata.get("is_fallback")),
                            metadata=sig.metadata,
                        )
            except Exception as e:
                logger.warning("LedgerHandler error: %s", e)
```

`ScanResult.minute_signals` / `daily_signals`（`core/types.py:249`）已携带
`SignalResult(symbol, signal_name, direction, strength, metadata)` 全部所需字段。

## 9. `timing_engine/cli.py` — 接线

`_build_output`（222 行）追加：

```python
    if getattr(args, "ledger", False):
        from .output import LedgerHandler
        bus.subscribe(LedgerHandler())
```

对应 argparse 定义处加 `--ledger` store_true 参数（默认关，paper trading 时开）。

## 10-11. LLM 打分可复现

`data/news/llm_scorer.py`：
- `LLMScorer` 加类属性 `PROMPT_VERSION: str = "v1"`；
- `LLMDetailedScore.__init__` 增加 `self.setdefault("is_fallback", False)`；
- 两处 fallback 构造（`score_detailed` 尾部与 `_fallback`）加 `"is_fallback": True`；
- `score_dataframe` 输出加列 `llm_is_fallback`、`llm_prompt_version`。

`scorers/announcement_scorer.py / forecast_scorer.py / qa_scorer.py / news_scorer.py`：
各自类体声明 `PROMPT_VERSION = "announce_v1"` 等（prompt 一改就升版本号）。

`factors/llm_factors.py` 的 `_llm_cache_path(domain, date)` 改为
`_LLM_CACHE / domain / prompt_version / f"{date}.json"`（+1 参数，3 个调用点同步）。

## 12. `cli_commands/news.py` — 两个新命令

`register()`（102 行）追加：

```python
    cr = sub.add_parser("collect-raw", help="采集快讯/政策新闻原始流(akshare+tushare)落盘 news_raw")
    cr.add_argument("--loop", action="store_true", help="常驻轮询")
    cr.add_argument("--interval", type=int, default=300, help="轮询间隔秒")
    cr.add_argument("--with-policy", action="store_true", help="含 tushare 政策新闻")
    cr.add_argument("--sources", type=str, default=None, help="akshare 源: cls,em,sina,futu,ths")
    cr.set_defaults(handler=_cmd_collect_raw)

    ah = sub.add_parser("afterhours-scan", help="盘后公告+预告 LLM 打分 → 次日观察单 + 信号账本")
    ah.add_argument("--date", type=str, default=None)
    ah.add_argument("--top", type=int, default=30)
    ah.set_defaults(handler=_cmd_afterhours_scan)
```

`_cmd_collect_raw`：构造 `RawNewsCollector`，单次或 `while True: poll_once(); time.sleep(interval)`
（循环模式捕获 KeyboardInterrupt 退出，单轮异常 log 后继续）。

`_cmd_afterhours_scan`（~100 行）：
1. `AutoDataSource().get_stock_announcement(end_date=date)` + `get_performance_forecast(start=date, end=date)`；
2. `AnnouncementLLMScorer().score_dataframe(...)` / `ForecastLLMScorer().score_dataframe(...)`
   （批打分内部已有缓存与 fallback）；
3. 过滤 `llm_is_fallback == False`：
   - `llm_emotional_score >= +0.6` → watchlist（取 top N）
   - `<= -0.6` → 负面警报单
4. 每条写 `SignalLedger.record(source="afterhours", signal_name="afterhours_announce_pos" / "_neg",
   metadata={"content_hash": ..., "prompt_version": ...})`；
5. markdown 报告 → `TEMP_REPORTS_DIR / "afterhours" / f"{date}.md"`
   （分三节：watchlist / 负面警报 / 打分统计含 fallback 占比）。

## 13-14. 测试（新增）

`tests/test_raw_collector.py`（全 mock，不打网络）：
- `_norm_title`：全半角/空白/标点归一化用例；
- `poll_once` 幂等：monkeypatch `_fetch_ak_flash` 返回固定帧 + tmp_path 重定向 `_BASE`，
  连跑两次 → 第二次返回 0、文件行数不变；
- 跨源聚类：同标题不同 source_id → content_hash 不同、cluster_id 相同；
- sina 形态（title==content、无 pub_date）不报错。

`tests/test_signal_ledger.py`：
- `record` 幂等（UNIQUE 约束）；
- `_compute_outcome`：手工构造 bars/bench，校验 entry=次日开盘、20d 收益、超额、回撤数值；
- 行情缺失 → 返回 None、outcomes 零写入（**验证无模拟兜底**）；
- `report` 聚合列完整。

judgment_log 现有测试若因删模拟路径失败 → 改为注入 mock 行情。

---

## 改完后的运行手册

```bash
# 0. 质量闸
ruff check . && ruff format --check . && mypy analysis_v2/ && pytest -v -m "not slow"

# 1. 采集验证（人工两轮，验证幂等）
analysis-v2 news collect-raw            # 首轮: 新增 N 条
analysis-v2 news collect-raw            # 次轮: 新增 ~0 条
python -c "from analysis_v2.data.storage import StorageDataSource; \
           print(StorageDataSource().get_news_raw().head())"

# 2. 常驻采集（交易日 08:30 启动，tmux/systemd 均可）
analysis-v2 news collect-raw --loop --interval 300

# 3. 盘后流水线（cron: 交易日 19:30 与 22:00）
analysis-v2 news afterhours-scan
cat data_cache/temp/reports/afterhours/$(date +%F).md

# 4. 账本回填 + 周报（cron: 交易日 17:30，在 data sync daily 之后）
analysis-v2 data sync daily
analysis-v2 attribution ledger-backfill
analysis-v2 attribution ledger-report --window 30

# 5. timing 引擎接入账本（paper trading 模式）
analysis-v2 timing scan --symbol 600519.SH --ledger
```

crontab 参考（服务器时区 Asia/Shanghai）：

```cron
25 8 * * 1-5   ...  analysis-v2 news collect-raw --loop --interval 300   # 或 systemd 常驻
30 17 * * 1-5  ...  analysis-v2 data sync daily && analysis-v2 attribution ledger-backfill
30 19 * * 1-5  ...  analysis-v2 news afterhours-scan --with-policy
0  22 * * 1-5  ...  analysis-v2 news afterhours-scan
0  9  * * 6    ...  analysis-v2 attribution ledger-report --window 30
```

## 范围外（对齐上游设计文档）

- NewsNow 源接入（保留 adapter 不删，collector 默认不启用）
- 实体链接金标准（W4）、`data health`（W7）、历史事件复盘器（W8）— 二期
- `llm_scores` 独立 Parquet 表 — afterhours 打分先随报告与账本落地，表化放二期
