#!/usr/bin/env python3
"""
事件因子评估脚本 — 直接从本地 Parquet 分区构建因子面板并评估 IC / 分组收益。

因子:
    block_premium_rate  — 大宗交易溢价率（加权均值，负 = 折价）
    dt_net_amount        — 龙虎榜净买入金额截面 rank [0,1]
    dt_strength          — 龙虎榜买卖强度 = (buy-sell)/buy
    limit_up_20d_count   — 20 日内涨停次数

mt_buy_ratio 跳过 — margin_trading 是交易所级别，非个股数据。
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.run_context import get_run_context, init_run_context
from analysis_v2.evaluation.statistics.facade import FactorEval

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

START_DATE = "2025-01-01"
END_DATE = "2026-07-15"
DAILY_CACHE_ROOT = Path("data_cache/market_data/daily")


def _read_partition(table: str, dt_str: str) -> pd.DataFrame | None:
    p = DAILY_CACHE_ROOT / table / f"date={dt_str}"
    if not p.is_dir():
        return None
    for fpath in p.glob("*.parquet"):
        try:
            return pd.read_parquet(fpath)
        except Exception:
            continue
    return None


def _norm(s: str) -> str:
    return s.lower().strip().replace("xshg", "sh").replace("xshe", "sz")


def _date_strs(dates: pd.DatetimeIndex) -> list[str]:
    """Convert DatetimeIndex to list of YYYY-MM-DD strings."""
    return [d.strftime("%Y-%m-%d") for d in dates]


def _to_datetime_index(idx):
    """Robustly convert to DatetimeIndex."""
    if isinstance(idx, pd.DatetimeIndex):
        return idx
    return pd.DatetimeIndex(idx)


def _safe_pivot(
    rows: list[dict],
    index_col: str = "date",
    columns_col: str = "symbol",
    values_col: str = "value",
) -> pd.DataFrame:
    """Build pivoted panel with index as DatetimeIndex."""
    if not rows:
        return pd.DataFrame()
    big = pd.DataFrame(rows)
    panel = big.pivot_table(
        index=index_col, columns=columns_col, values=values_col, aggfunc="first"
    )
    panel.index = _to_datetime_index(panel.index)
    return panel.sort_index()


# ── Factor Builders ───────────────────────────────────────────────


def build_block_premium_rate(date_strs: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in date_strs:
        df = _read_partition("block_trade", ds)
        if df is None or df.empty:
            continue
        cols_ok = all(c in df.columns for c in ("symbol", "premium_rate", "amount"))
        if not cols_ok:
            continue
        sub = df[["symbol", "premium_rate", "amount"]].copy()
        sub["symbol"] = sub["symbol"].apply(_norm)
        sub = sub.dropna(subset=["premium_rate", "amount"])
        # Filter zero-weight records
        sub = sub[sub["amount"] > 0]
        if sub.empty:
            continue
        # Weighted average
        for sym, grp in sub.groupby("symbol"):
            try:
                wavg = np.average(grp["premium_rate"], weights=grp["amount"])
            except (ZeroDivisionError, TypeError):
                wavg = grp["premium_rate"].mean()
            rows.append({"date": ds, "symbol": sym, "value": wavg})
    panel = _safe_pivot(rows)
    if not panel.empty:
        panel = panel.fillna(0.0)  # 0 = no block trade signal
    return panel


def build_dt_net_amount(date_strs: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in date_strs:
        df = _read_partition("dragon_tiger", ds)
        if df is None or df.empty:
            continue
        if "net_amount" not in df.columns or "symbol" not in df.columns:
            continue
        sub = df[["symbol", "net_amount"]].dropna()
        sub["symbol"] = sub["symbol"].apply(_norm)
        agg = sub.groupby("symbol")["net_amount"].sum().reset_index()
        if len(agg) < 2:
            continue
        agg["value"] = (agg["net_amount"].rank(method="average") - 1) / (len(agg) - 1)
        agg["date"] = ds
        agg = agg.rename(columns={"net_amount": "_raw"})
        for _, row in agg.iterrows():
            rows.append({"date": ds, "symbol": row["symbol"], "value": row["value"]})
    panel = _safe_pivot(rows)
    if not panel.empty:
        panel = panel.fillna(0.5)  # 0.5 = neutral rank for non-appearing stocks
    return panel


def build_dt_strength(date_strs: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in date_strs:
        df = _read_partition("dragon_tiger", ds)
        if df is None or df.empty:
            continue
        required = ("symbol", "l_buy", "l_sell")
        if not all(c in df.columns for c in required):
            continue
        sub = df[list(required)].copy()
        sub["symbol"] = sub["symbol"].apply(_norm)
        sub = sub.dropna()
        if sub.empty:
            continue
        agg = sub.groupby("symbol").agg({"l_buy": "sum", "l_sell": "sum"})
        buy = agg["l_buy"]
        sell = agg["l_sell"]
        # Strength = (buy - sell) / buy  — capped to [-1, 1]
        strength = (buy - sell) / buy.replace(0, np.nan)
        strength = strength.clip(-1, 1)
        for sym, val in strength.items():
            if not np.isnan(val):
                rows.append({"date": ds, "symbol": sym, "value": val})
    panel = _safe_pivot(rows)
    if not panel.empty:
        panel = panel.fillna(0.0)
    return panel


def build_limit_up_20d_count(date_strs: list[str]) -> pd.DataFrame:
    rows: list[dict] = []
    for ds in date_strs:
        df = _read_partition("limit_up_pool", ds)
        if df is None or df.empty:
            continue
        if "symbol" not in df.columns:
            continue
        for sym in df["symbol"].dropna().apply(_norm).unique():
            rows.append({"date": ds, "symbol": sym, "value": 1.0})
    if not rows:
        return pd.DataFrame()

    big = pd.DataFrame(rows)
    panel = big.pivot_table(
        index="date", columns="symbol", values="value", aggfunc="max"
    )
    # Align to full date range
    full_idx = pd.DatetimeIndex(sorted(set(date_strs) | set(panel.index.astype(str))))
    panel = panel.reindex(full_idx)
    panel = panel.sort_index().fillna(0.0)
    result = panel.rolling(20, min_periods=5).sum()
    result.index = _to_datetime_index(result.index)
    return result


# ── Evaluation ────────────────────────────────────────────────────


def evaluate_factor(
    name: str, factor_panel: pd.DataFrame, returns_panel: pd.DataFrame
) -> dict:
    evaluator = FactorEval()
    result: dict = {"factor": name}

    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)

    if len(common_dates) < 5 or len(common_symbols) < 3:
        result["ic"] = {"error": "insufficient data"}
        result["n_dates"] = len(common_dates)
        result["n_symbols"] = len(common_symbols)
        return result

    fp = factor_panel.loc[common_dates, common_symbols].astype(float)
    rp = returns_panel.loc[common_dates, common_symbols]

    result["n_dates"] = len(common_dates)
    result["n_symbols"] = len(common_symbols)

    # Count non-NaN per date
    non_nan = fp.notna().sum(axis=1)
    result["avg_coverage"] = float(non_nan.mean()) if len(non_nan) > 0 else 0.0

    try:
        ic_series = evaluator.ic(fp, rp)
        summary = evaluator.ic_summary(ic_series)
        result["ic"] = summary
    except Exception as e:
        result["ic"] = {"error": str(e)}

    try:
        grp = FactorEval.group_returns(fp, rp, n_groups=5)
        if not grp.empty:
            ordered_groups: list[dict[str, object]] = []
            for g in sorted(grp.index):
                row = grp.loc[g]
                ordered_groups.append(
                    {
                        "group": int(g),
                        "mean_ret": float(row.get("mean_ret", row.iloc[0])),
                    }
                )
            result["group_returns"] = ordered_groups
    except Exception as e:
        result["group_returns"] = {"error": str(e)}

    return result


# ── Main ──────────────────────────────────────────────────────────


def main() -> None:
    logger.info("Loading OHLCV data...")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START_DATE, END_DATE)
    close = ohlcv["close"]
    returns_panel = close.pct_change().iloc[1:]
    logger.info(
        "Returns: %d dates x %d symbols", returns_panel.shape[0], returns_panel.shape[1]
    )

    trading_dates = pd.bdate_range(
        (pd.Timestamp(START_DATE) - pd.DateOffset(days=60)).strftime("%Y-%m-%d"),
        END_DATE,
    )
    date_strs = _date_strs(trading_dates)
    logger.info("Event date range: %s → %s", date_strs[0], date_strs[-1])

    factors = {
        "block_premium_rate": build_block_premium_rate,
        "dt_net_amount": build_dt_net_amount,
        "dt_strength": build_dt_strength,
        "limit_up_20d_count": build_limit_up_20d_count,
    }

    init_run_context(domain="eval", command="event_factors")
    ctx = get_run_context()
    output_dir = ctx.output_dir(TEMP_EVALUATION_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results: list[dict] = []
    summary_lines: list[str] = []

    for fname, builder in factors.items():
        logger.info("Building: %s...", fname)
        panel = builder(date_strs)
        if panel is None or panel.empty:
            logger.warning("  → %s: empty, skipping", fname)
            all_results.append({"factor": fname, "error": "empty panel"})
            summary_lines.append(f"{fname:<28} {'EMPTY'}")
            continue

        logger.info(
            "  → %s: %d dates x %d symbols", fname, panel.shape[0], panel.shape[1]
        )

        res = evaluate_factor(fname, panel, returns_panel)
        all_results.append(res)

        ic = res.get("ic", {})
        if isinstance(ic, dict) and "mean_ic" in ic and not np.isnan(ic["mean_ic"]):
            line = (
                f"{fname:<28} {ic['mean_ic']:>10.6f} {ic['ir']:>8.4f} "
                f"{ic.get('t_stat', 0):>8.4f} {ic.get('pos_pct', 0):>8.2%} "
                f"{res['n_dates']:>8}"
            )
            logger.info(
                "  → IC: mean=%.6f, IR=%.4f, t=%.4f",
                ic["mean_ic"],
                ic["ir"],
                ic.get("t_stat", 0),
            )
        else:
            line = f"{fname:<28} {'nan':>10} {'nan':>8} {'nan':>8} {'nan':>8} {res['n_dates']:>8}"
            if "error" in ic:
                logger.warning("  → IC: error: %s", ic["error"])
            else:
                logger.warning("  → IC: nan (insufficient data or all NaN)")
        summary_lines.append(line)

    # Write outputs
    with (output_dir / "result.json").open("w") as f:
        now = datetime.now(timezone.utc)
        json.dump(
            {
                "factors": all_results,
                "start": START_DATE,
                "end": END_DATE,
                "time": now.isoformat(),
                "note": "mt_buy_ratio skipped — exchange-level data only",
            },
            f,
            indent=2,
            default=str,
        )

    # Summary table
    print("\n" + "=" * 90)
    print(
        f"{'Factor':<28} {'Mean IC':>10} {'IR':>8} {'t-stat':>8} {'Pos%':>8} {'N D':>6}"
    )
    print("-" * 90)
    for line in summary_lines:
        print(line)
    print("=" * 90)
    print(f"\n结果: {output_dir}")
    print(
        "注意: mt_buy_ratio 跳过 — margin_trading 仅有交易所级别数据 (SSE)，无个股维度。"
    )

    logger.info("Done.")


if __name__ == "__main__":
    main()
