"""信号账本 — 每次信号触发的记录与事后归因（paper trading 核心产出）

表:
    triggers — 触发明细 (ts+symbol+signal_name 唯一)
    outcomes — 前向收益回填 (trigger_id × horizon)

原则: 行情数据缺失时不写 outcome，绝不写模拟/随机数据（对照
attribution/judgment_log.py 中已删除的模拟兜底问题）。
"""

from __future__ import annotations

import json
import logging

import duckdb
import pandas as pd

from analysis_v2.core.config import SIGNAL_LEDGER_PATH

logger = logging.getLogger(__name__)

DEFAULT_HORIZONS = [1, 5, 20]
BENCHMARK_INDEX = "000985.SH"  # 中证全指


def _compute_outcome(
    trigger_ts: pd.Timestamp,
    bars: pd.DataFrame,
    bench: pd.DataFrame,
    horizon: int,
) -> tuple[str, float, float, float, float] | None:
    """纯函数：给定触发时间 + 个股日线 + 基准日线，计算单个 horizon 的 outcome。

    entry = 触发日之后第一根 bar 的开盘价（无 open 列则用收盘价）。
    forward = entry 之后第 horizon 根 bar 的收盘价。
    max_drawdown = 持有期内最低收盘 / entry - 1。

    Returns:
        (entry_date, forward_return, benchmark_return, excess_return, max_drawdown)
        或 None（数据不足）
    """
    if (
        bars is None
        or bars.empty
        or "date" not in bars.columns
        or "close" not in bars.columns
    ):
        return None
    bars = bars.sort_values("date").reset_index(drop=True)
    bars["date"] = pd.to_datetime(bars["date"])

    entry_idx = bars[bars["date"] > trigger_ts].index
    if len(entry_idx) == 0:
        return None
    i0 = entry_idx[0]
    entry_price = (
        bars.loc[i0, "open"]
        if "open" in bars.columns and pd.notna(bars.loc[i0, "open"])
        else bars.loc[i0, "close"]
    )
    if entry_price is None or entry_price <= 0:
        return None
    entry_date = bars.loc[i0, "date"]

    i_fwd = i0 + horizon
    if i_fwd >= len(bars):
        return None
    fwd_close = bars.loc[i_fwd, "close"]
    if fwd_close is None or fwd_close <= 0:
        return None
    fwd_ret = float(fwd_close / entry_price - 1)

    holding = bars.loc[i0:i_fwd]
    max_dd = (
        float(holding["close"].min() / entry_price - 1) if len(holding) > 1 else 0.0
    )

    bench_ret = 0.0
    if (
        bench is not None
        and not bench.empty
        and "date" in bench.columns
        and "close" in bench.columns
    ):
        bench = bench.sort_values("date").reset_index(drop=True)
        bench["date"] = pd.to_datetime(bench["date"])
        b_entry_idx = bench[bench["date"] >= entry_date].index
        if len(b_entry_idx) > 0:
            bi0 = b_entry_idx[0]
            bi_fwd = bi0 + horizon
            if bi_fwd < len(bench):
                b_entry = bench.loc[bi0, "close"]
                b_fwd = bench.loc[bi_fwd, "close"]
                if b_entry and b_entry > 0 and b_fwd and b_fwd > 0:
                    bench_ret = float(b_fwd / b_entry - 1)

    excess = fwd_ret - bench_ret
    return (entry_date.strftime("%Y-%m-%d"), fwd_ret, bench_ret, excess, max_dd)


class SignalLedger:
    """信号触发账本 — DuckDB 文件数据库

    Usage:
        ledger = SignalLedger()
        ledger.record(ts=..., symbol=..., signal_name=..., direction="buy", strength=0.8)
        ledger.backfill()
        report_df = ledger.report(window_days=30)
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or str(SIGNAL_LEDGER_PATH)
        self._conn = duckdb.connect(self.db_path)
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        self._conn.execute("CREATE SEQUENCE IF NOT EXISTS seq_trigger_id START 1")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS triggers (
                id BIGINT PRIMARY KEY DEFAULT nextval('seq_trigger_id'),
                ts TIMESTAMP NOT NULL,
                symbol VARCHAR NOT NULL,
                signal_name VARCHAR NOT NULL,
                direction VARCHAR,
                strength DOUBLE,
                source VARCHAR DEFAULT 'timing_scan',
                is_llm BOOLEAN DEFAULT FALSE,
                llm_fallback BOOLEAN DEFAULT FALSE,
                metadata VARCHAR DEFAULT '{}',
                created_at TIMESTAMP DEFAULT now(),
                UNIQUE (ts, symbol, signal_name)
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS outcomes (
                trigger_id BIGINT NOT NULL,
                horizon_days INTEGER NOT NULL,
                entry_date VARCHAR,
                forward_return DOUBLE,
                benchmark_return DOUBLE,
                excess_return DOUBLE,
                max_drawdown DOUBLE,
                filled_at TIMESTAMP DEFAULT now(),
                PRIMARY KEY (trigger_id, horizon_days)
            )
        """)
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_triggers_ts ON triggers(ts)")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_triggers_signal ON triggers(signal_name)"
        )

    def record(
        self,
        *,
        ts,
        symbol: str,
        signal_name: str,
        direction: str,
        strength: float,
        source: str = "timing_scan",
        is_llm: bool = False,
        llm_fallback: bool = False,
        metadata: dict | None = None,
    ) -> None:
        """记录一次信号触发。同 (ts, symbol, signal_name) 重复记录会被忽略。"""
        ts_val = pd.Timestamp(ts) if not isinstance(ts, pd.Timestamp) else ts
        self._conn.execute(
            "INSERT OR IGNORE INTO triggers "
            "(ts, symbol, signal_name, direction, strength, source, is_llm, llm_fallback, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ts_val,
                symbol,
                signal_name,
                direction,
                float(strength),
                source,
                bool(is_llm),
                bool(llm_fallback),
                json.dumps(metadata or {}, ensure_ascii=False, default=str),
            ],
        )

    def pending(self, horizon: int, min_age_days: int = 2) -> pd.DataFrame:
        """已到期(触发时刻已过 horizon+min_age_days 天)但尚未回填该 horizon 的 triggers"""
        return self._conn.execute(
            """
            SELECT t.* FROM triggers t
            LEFT JOIN outcomes o ON o.trigger_id = t.id AND o.horizon_days = ?
            WHERE o.trigger_id IS NULL
              AND t.ts < now() - (? + ?) * INTERVAL 1 DAY
            """,
            [horizon, horizon, min_age_days],
        ).df()

    def backfill(self, data_source=None, horizons: list[int] | None = None) -> dict:
        """回填 outcomes。行情缺失的 trigger 会被跳过并计入 skipped，不写任何模拟值。

        Returns:
            {"filled": n, "skipped": n}
        """
        from analysis_v2.data_v2 import build_production_view

        horizons = horizons or DEFAULT_HORIZONS
        ds = data_source or build_production_view()
        filled = 0
        skipped = 0

        for horizon in horizons:
            todo = self.pending(horizon)
            if todo.empty:
                continue
            for _, t in todo.iterrows():
                trigger_ts = pd.Timestamp(t["ts"])
                try:
                    bars = ds.get_stock_daily(
                        t["symbol"], start_date=trigger_ts.strftime("%Y-%m-%d")
                    )
                except Exception:
                    bars = pd.DataFrame()
                try:
                    bench = ds.get_index_daily(
                        BENCHMARK_INDEX, start_date=trigger_ts.strftime("%Y-%m-%d")
                    )
                except Exception:
                    bench = pd.DataFrame()

                if (
                    isinstance(bars, pd.DataFrame)
                    and not bars.empty
                    and "date" not in bars.columns
                ):
                    bars = bars.reset_index().rename(
                        columns={bars.index.name or "index": "date"}
                    )
                if (
                    isinstance(bench, pd.DataFrame)
                    and not bench.empty
                    and "date" not in bench.columns
                ):
                    bench = bench.reset_index().rename(
                        columns={bench.index.name or "index": "date"}
                    )

                outcome = _compute_outcome(trigger_ts, bars, bench, horizon)
                if outcome is None:
                    logger.warning(
                        "ledger backfill skip: %s %s h=%d (insufficient price data)",
                        t["symbol"],
                        trigger_ts,
                        horizon,
                    )
                    skipped += 1
                    continue
                entry_date, fwd_ret, bench_ret, excess, max_dd = outcome
                self._conn.execute(
                    "INSERT OR IGNORE INTO outcomes "
                    "(trigger_id, horizon_days, entry_date, forward_return, "
                    " benchmark_return, excess_return, max_drawdown) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [
                        int(t["id"]),
                        horizon,
                        entry_date,
                        fwd_ret,
                        bench_ret,
                        excess,
                        max_dd,
                    ],
                )
                filled += 1

        return {"filled": filled, "skipped": skipped}

    def report(self, window_days: int = 30) -> pd.DataFrame:
        """按 signal_name 聚合的归因周报

        注意: outcomes 对每个 trigger 有多行(每 horizon 一行)，直接
        LEFT JOIN 后 count(*) 会按 horizon 数放大 n_triggers —— 这里用两段
        CTE 分别在 trigger 粒度和 outcome 粒度聚合，避免 fan-out 污染计数。
        """
        return self._conn.execute(
            """
            WITH t AS (
                SELECT * FROM triggers
                WHERE ts >= now() - CAST(? AS INTEGER) * INTERVAL 1 DAY
            ),
            trig_stats AS (
                SELECT signal_name, source,
                       count(*) AS n_triggers,
                       avg(CASE WHEN llm_fallback THEN 1.0 ELSE 0.0 END) AS fallback_ratio
                FROM t
                GROUP BY 1, 2
            ),
            outcome_stats AS (
                SELECT t.signal_name, t.source,
                       count(DISTINCT o.trigger_id) AS n_filled,
                       avg(CASE WHEN o.horizon_days = 1  THEN o.excess_return END) AS avg_excess_1d,
                       avg(CASE WHEN o.horizon_days = 5  THEN o.excess_return END) AS avg_excess_5d,
                       avg(CASE WHEN o.horizon_days = 20 THEN o.excess_return END) AS avg_excess_20d,
                       avg(CASE WHEN o.horizon_days = 20 THEN
                           CASE WHEN o.excess_return > 0 THEN 1.0 ELSE 0.0 END END) AS hit_rate_20d
                FROM t
                JOIN outcomes o ON o.trigger_id = t.id
                GROUP BY 1, 2
            )
            SELECT
                ts.signal_name, ts.source, ts.n_triggers,
                COALESCE(os.n_filled, 0) AS n_filled,
                os.avg_excess_1d, os.avg_excess_5d, os.avg_excess_20d, os.hit_rate_20d,
                ts.fallback_ratio
            FROM trig_stats ts
            LEFT JOIN outcome_stats os
                ON os.signal_name = ts.signal_name AND os.source = ts.source
            ORDER BY ts.n_triggers DESC
            """,
            [window_days],
        ).df()

    def pending_summary(self, horizons: list[int] | None = None) -> pd.DataFrame:
        """未回填触发数概览（按 horizon）"""
        horizons = horizons or DEFAULT_HORIZONS
        rows = []
        for h in horizons:
            n = len(self.pending(h))
            rows.append({"horizon_days": h, "n_pending": n})
        return pd.DataFrame(rows)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        self.close()
