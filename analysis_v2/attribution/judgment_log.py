"""判断日志 — 基于 DuckDB 的文件数据库，存储主题研究判断及事后验证结果。

表结构：
    judgments — 判断记录（run_id + date + symbol + theme 四元组唯一）
    outcomes  — 事后验证结果（每个 judgment 对应多个 horizon）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import duckdb
import pandas as pd

from analysis_v2.core.config import INDEX_DATA_DIR, JUDGMENT_LOG_PATH

logger = logging.getLogger(__name__)


@dataclass
class JudgmentRecord:
    """单条判断记录"""

    run_id: str
    date: str
    symbol: str
    theme: str
    exposure: str  # "long" | "short" | "neutral"
    causal_chain: str = ""
    confidence: float = 0.5
    confirmation_score: float = 0.0
    action: str = "hold"  # "buy" | "sell" | "hold"
    metadata: str = ""

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "date": self.date,
            "symbol": self.symbol,
            "theme": self.theme,
            "exposure": self.exposure,
            "causal_chain": self.causal_chain,
            "confidence": self.confidence,
            "confirmation_score": self.confirmation_score,
            "action": self.action,
            "metadata": self.metadata,
        }


@dataclass
class OutcomeRecord:
    """事后验证结果"""

    judgment_id: int
    horizon_days: int
    forward_return: float
    benchmark_return: float = 0.0
    excess_return: float = 0.0
    max_drawdown: float = 0.0
    confirmed: bool = False
    confirmation_date: str = ""
    exit_reason: str = ""


class JudgmentLog:
    """DuckDB 文件数据库 — 主题研究判断日志。

    Usage:
        log = JudgmentLog()
        log.record([JudgmentRecord(...)])
        outcomes = log.compute_outcomes([1, 2, 3])
        log.mark_exit(1, "stop_loss")
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or str(JUDGMENT_LOG_PATH)
        self._conn = duckdb.connect(self.db_path)
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        self._conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS seq_judgment_id START 1
        """)
        self._conn.execute("""
            CREATE SEQUENCE IF NOT EXISTS seq_outcome_id START 1
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS judgments (
                id INTEGER PRIMARY KEY DEFAULT nextval('seq_judgment_id'),
                run_id VARCHAR NOT NULL,
                date VARCHAR NOT NULL,
                symbol VARCHAR NOT NULL,
                theme VARCHAR NOT NULL,
                exposure VARCHAR NOT NULL,
                causal_chain VARCHAR DEFAULT '',
                confidence REAL DEFAULT 0.5,
                confirmation_score REAL DEFAULT 0.0,
                action VARCHAR DEFAULT 'hold',
                metadata VARCHAR DEFAULT '{}',
                created_at TIMESTAMP DEFAULT now(),
                UNIQUE(run_id, date, symbol, theme)
            )
        """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS outcomes (
                id INTEGER PRIMARY KEY,
                judgment_id INTEGER NOT NULL,
                horizon_days INTEGER NOT NULL,
                forward_return REAL,
                benchmark_return REAL DEFAULT 0.0,
                excess_return REAL DEFAULT 0.0,
                max_drawdown REAL DEFAULT 0.0,
                confirmed INTEGER DEFAULT 0,
                confirmation_date VARCHAR DEFAULT '',
                exit_reason VARCHAR DEFAULT '',
                computed_at TIMESTAMP DEFAULT now()
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_judgments_date
            ON judgments(date)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_judgments_theme
            ON judgments(theme)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_judgments_symbol
            ON judgments(symbol)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_outcomes_judgment
            ON outcomes(judgment_id)
        """)

    def record(self, judgments: list[JudgmentRecord]) -> list[int]:
        """批量写入判断记录，跳过重复项（同 run_id+date+symbol+theme）。

        Returns:
            成功写入的 judgment id 列表
        """
        imported_ids: list[int] = []
        for j in judgments:
            try:
                result = self._conn.execute(
                    """
                    INSERT INTO judgments
                        (id, run_id, date, symbol, theme, exposure,
                         causal_chain, confidence, confirmation_score, action, metadata)
                    VALUES (nextval('seq_judgment_id'), ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    RETURNING id
                    """,
                    [
                        j.run_id,
                        j.date,
                        j.symbol,
                        j.theme,
                        j.exposure,
                        j.causal_chain,
                        j.confidence,
                        j.confirmation_score,
                        j.action,
                        j.metadata,
                    ],
                ).fetchone()
                if result:
                    imported_ids.append(result[0])
            except duckdb.ConstraintException:
                # 重复 — 跳过
                pass
        return imported_ids

    def compute_outcomes(
        self,
        horizon_days: list[int] | None = None,
        judgment_ids: list[int] | None = None,
        market_data_glob: str | None = None,
    ) -> pd.DataFrame:
        """计算事后验证收益。

        Args:
            horizon_days: 验证窗口列表，默认 [20, 60, 120]
            judgment_ids: 仅计算指定 judgment，None 则计算所有
            market_data_glob: 行情 Parquet 文件 glob，如
                str(MARKET_DATA_DIR / "daily" / "stock_daily" / "**" / "*.parquet")
                提供时使用真实数据；None 则用模拟数据占位

        Returns:
            包含所有 judgment 的 outcomes DataFrame
        """
        if horizon_days is None:
            horizon_days = [20, 60, 120]

        query = "SELECT id, date, symbol, theme, action FROM judgments"
        params: list[Any] = []
        if judgment_ids:
            placeholders = ",".join("?" for _ in judgment_ids)
            query += f" WHERE id IN ({placeholders})"
            params.extend(judgment_ids)
        judgments_df = self._conn.execute(query, params).fetchdf()

        if judgments_df.empty:
            return pd.DataFrame()

        def _convert_sym_impl(s: str) -> str:
            if s.endswith(".XSHE"):
                return s[:-5] + ".sz"
            if s.endswith(".XSHG"):
                return s[:-5] + ".sh"
            return s.lower()

        rows: list[dict] = []

        if market_data_glob:
            # ── Batch load: single parquet scan for all symbols ──
            unique_symbols = sorted(
                set(_convert_sym_impl(j["symbol"]) for _, j in judgments_df.iterrows())
            )
            sym_list = ", ".join(f"'{s}'" for s in unique_symbols)
            prices_df = self._conn.execute(f"""
                SELECT LOWER(symbol) as symbol, date::DATE as date, close
                FROM read_parquet('{market_data_glob}')
                WHERE LOWER(symbol) IN ({sym_list}) AND close IS NOT NULL AND close > 0
                ORDER BY symbol, date
            """).fetchdf()
            prices_df["date"] = pd.to_datetime(prices_df["date"])

            # Fast per-symbol lookup
            sym_to_prices = {
                sym: grp.sort_values("date").reset_index(drop=True)
                for sym, grp in prices_df.groupby("symbol")
            }

            # ── Compute benchmark from CSI 300 index ──
            # Uses index_daily parquet; falls back to market median if unavailable
            benchmark_prices: dict = {}
            # Source the path from core.config — attribution must not depend on cli_commands.
            # INDEX_DATA_DIR is the canonical disk path; the "*" glob keeps
            # the read_parquet query in the same shape as the previous cli_commands-derived path.
            _INDEX_GLOB = str(INDEX_DATA_DIR / "*" / "*.parquet")
            index_glob = _INDEX_GLOB
            try:
                bench_df = self._conn.execute(
                    (
                        "SELECT date::DATE as date, close "
                        "FROM read_parquet(?) "
                        "WHERE index_code = '000300.SH' "
                        "  AND close IS NOT NULL AND close > 0 "
                        "ORDER BY date::DATE"
                    ),
                    [index_glob],
                ).fetchdf()
                if not bench_df.empty:
                    bench_df["date"] = pd.to_datetime(bench_df["date"])
                    benchmark_prices = {
                        d.strftime("%Y-%m-%d"): p
                        for d, p in zip(bench_df["date"], bench_df["close"], strict=False)
                    }
            except Exception:
                benchmark_prices = {}

            # Fallback: compute market median if CSI 300 unavailable
            if not benchmark_prices:
                try:
                    market_avg = self._conn.execute(
                        (
                            "SELECT date::DATE as date, MEDIAN(close) as avg_close "
                            "FROM read_parquet(?) "
                            "WHERE close IS NOT NULL AND close > 0 "
                            "GROUP BY date::DATE "
                            "ORDER BY date::DATE"
                        ),
                        [market_data_glob],
                    ).fetchdf()
                    if not market_avg.empty:
                        market_avg["date"] = pd.to_datetime(market_avg["date"])
                        benchmark_prices = {
                            d.strftime("%Y-%m-%d"): p
                            for d, p in zip(market_avg["date"], market_avg["avg_close"], strict=False)
                        }
                except Exception:
                    benchmark_prices = {}

            for _, row in judgments_df.iterrows():
                db_sym = _convert_sym_impl(row["symbol"])
                sym_prices = sym_to_prices.get(db_sym)
                if sym_prices is None or len(sym_prices) < 2:
                    continue

                j_date = pd.Timestamp(row["date"])
                base_idx = sym_prices[sym_prices["date"] >= j_date].index
                if len(base_idx) == 0:
                    continue
                base_close = sym_prices.loc[base_idx[0], "close"]
                base_start = sym_prices.loc[base_idx[0], "date"]

                for horizon in horizon_days:
                    target_date = base_start + pd.Timedelta(days=horizon)
                    # Use the last available price up to target_date
                    fwd_prices = sym_prices[sym_prices["date"] <= target_date]
                    if fwd_prices.empty:
                        # Try next available after target_date
                        fwd_prices = sym_prices[sym_prices["date"] >= target_date]
                        if fwd_prices.empty:
                            continue
                    fwd_close = fwd_prices["close"].iloc[-1]
                    fwd_ret = float(fwd_close / base_close - 1)

                    # Compute benchmark return from market average
                    def _get_bench_ret(
                        prices: dict, base: pd.Timestamp, target: pd.Timestamp
                    ) -> float:
                        base_str = base.strftime("%Y-%m-%d")
                        target_str = target.strftime("%Y-%m-%d")
                        base_price = None
                        for delta in range(365):
                            d = (base - pd.Timedelta(days=delta)).strftime("%Y-%m-%d")
                            p = prices.get(d)
                            if p is not None and p > 0:
                                base_price = p
                                base_str = d
                                break
                        if base_price is None or base_price <= 0:
                            return 0.0
                        fwd_price = None
                        for delta in range(370):
                            d = (target + pd.Timedelta(days=delta)).strftime("%Y-%m-%d")
                            p = prices.get(d)
                            if p is not None and p > 0:
                                fwd_price = p
                                break
                            if delta > 0:
                                d_back = (target - pd.Timedelta(days=delta)).strftime(
                                    "%Y-%m-%d"
                                )
                                if d_back > base_str:
                                    p_back = prices.get(d_back)
                                    if p_back is not None and p_back > 0:
                                        fwd_price = p_back
                                        break
                        if fwd_price is None or fwd_price <= 0:
                            return 0.0
                        return float(fwd_price / base_price - 1)

                    bench_ret = _get_bench_ret(
                        benchmark_prices, base_start, target_date
                    )
                    excess = fwd_ret - bench_ret

                    # Estimate max drawdown: min return during the holding period
                    holding_prices = sym_prices[
                        (sym_prices["date"] >= base_start)
                        & (sym_prices["date"] <= target_date)
                    ]
                    if len(holding_prices) > 1:
                        min_close = holding_prices["close"].min()
                        max_dd = float(min_close / base_close - 1)
                    else:
                        max_dd = 0.0

                    rows.append(
                        {
                            "judgment_id": row["id"],
                            "horizon_days": horizon,
                            "forward_return": fwd_ret,
                            "benchmark_return": bench_ret,
                            "excess_return": excess,
                            "max_drawdown": max_dd,
                            "confirmed": 1 if excess > 0 else 0,
                        }
                    )
        else:
            # ── 无行情数据: 不写模拟/随机结果，判断保持未回填状态 ──
            logger.warning(
                "compute_outcomes: no market_data_glob provided; "
                "%d judgment(s) left unfilled (no simulated data written)",
                len(judgments_df),
            )

        outcomes_df = pd.DataFrame(rows)
        if not outcomes_df.empty:
            self._conn.execute("DELETE FROM outcomes")
            for _, r in outcomes_df.iterrows():
                self._conn.execute(
                    """
                    INSERT INTO outcomes
                        (id, judgment_id, horizon_days, forward_return,
                         benchmark_return, excess_return, max_drawdown, confirmed)
                    VALUES (nextval('seq_outcome_id'), ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        int(r["judgment_id"]),
                        int(r["horizon_days"]),
                        float(r["forward_return"]),
                        float(r["benchmark_return"]),
                        float(r["excess_return"]),
                        float(r["max_drawdown"]),
                        int(r["confirmed"]),
                    ],
                )
        return outcomes_df

    def get_by_date(self, date: str) -> pd.DataFrame:
        """按日期查询"""
        return self._conn.execute(
            "SELECT * FROM judgments WHERE date = ?", [date]
        ).fetchdf()

    def get_by_theme(self, theme: str) -> pd.DataFrame:
        """按主题查询"""
        return self._conn.execute(
            "SELECT * FROM judgments WHERE theme = ?", [theme]
        ).fetchdf()

    def get_by_symbol(self, symbol: str) -> pd.DataFrame:
        """按股票查询"""
        return self._conn.execute(
            "SELECT * FROM judgments WHERE symbol = ?", [symbol]
        ).fetchdf()

    def mark_exit(self, judgment_id: int, reason: str) -> None:
        """标记退出原因"""
        self._conn.execute(
            "UPDATE outcomes SET exit_reason = ? WHERE judgment_id = ?",
            [reason, judgment_id],
        )

    def query_df(self, sql: str) -> pd.DataFrame:
        """Execute SQL query and return results as DataFrame"""
        return self._conn.execute(sql).fetchdf()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
