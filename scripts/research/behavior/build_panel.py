"""Behavior research — build 12-metric panel from raw tables.

Reads from data_cache/market_data/daily/ directly (limit_up_pool_tushare etc).
Outputs:
  data_cache/temp/research/behavior_<run_id>/panel/full_panel.parquet
  data_cache/temp/research/behavior_<run_id>/panel/snapshot_<quarter>.parquet  (× 10)

Panel schema: date, symbol, then 12 metric columns + close + market_cap.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

DATA_ROOT = REPO_ROOT / "data_cache" / "market_data" / "daily"

WINDOW = 250  # rolling window in trading days
QUARTER_ENDS = pd.date_range("2024-03-31", "2026-06-30", freq="QE")


def _safe_read_parquet(path: Path) -> pd.DataFrame:
    """Read parquet tolerating cross-rowgroup schema drift on date column."""
    try:
        return pq.read_table(path).to_pandas()
    except Exception:
        pass
    # fall back to per-row-group read
    try:
        pf = pq.ParquetFile(path)
        out = []
        for i in range(pf.num_row_groups):
            try:
                out.append(pf.read_row_group(i).to_pandas())
            except Exception:
                continue
        if out:
            return pd.concat(out, ignore_index=True)
    except Exception:
        return pd.DataFrame()
    return pd.DataFrame()


def _read_partitions(
    table: str, start: str, end: str, cols: list[str] | None = None
) -> pd.DataFrame:
    """Read all partitions of a table between dates, with schema-drift tolerance."""
    d = DATA_ROOT / table
    if not d.exists():
        return pd.DataFrame()
    out: list[pd.DataFrame] = []
    for part in sorted(d.glob("date=*")):
        date_str = part.name.removeprefix("date=")
        try:
            ds = pd.to_datetime(date_str)
        except Exception:
            continue
        if ds < pd.to_datetime(start) or ds > pd.to_datetime(end):
            continue
        for pq_file in part.glob("*.parquet"):
            df = _safe_read_parquet(pq_file)
            if df.empty:
                continue
            if cols:
                keep = [c for c in cols if c in df.columns]
                df = df[keep]
            # force date column from partition path (handles cross-rowgroup drift)
            df["date"] = ds
            out.append(df)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def _read_all_partitions(table: str, cols: list[str] | None = None) -> pd.DataFrame:
    """Read all partitions of a table regardless of date."""
    d = DATA_ROOT / table
    if not d.exists():
        return pd.DataFrame()
    out: list[pd.DataFrame] = []
    for part in sorted(d.glob("date=*")):
        date_str = part.name.removeprefix("date=")
        try:
            ds = pd.to_datetime(date_str)
        except Exception:
            continue
        for pq_file in part.glob("*.parquet"):
            df = _safe_read_parquet(pq_file)
            if df.empty:
                continue
            if cols:
                keep = [c for c in cols if c in df.columns]
                df = df[keep]
            df["date"] = ds
            out.append(df)
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True)


def _build_limit_up_flags() -> pd.DataFrame:
    """Build daily limit_up/limit_down flag panel from limit_up_pool_tushare / limit_down_pool."""
    cols = ["date", "symbol"]
    up = _read_all_partitions("limit_up_pool_tushare", cols)
    dn = _read_all_partitions("limit_down_pool", cols)
    flags: list[pd.DataFrame] = []
    if not up.empty:
        up = up.dropna(subset=["date", "symbol"]).drop_duplicates(["date", "symbol"])
        up["limit_up_flag"] = 1
        flags.append(up[["date", "symbol", "limit_up_flag"]])
    if not dn.empty:
        dn = dn.dropna(subset=["date", "symbol"]).drop_duplicates(["date", "symbol"])
        dn["limit_down_flag"] = 1
        flags.append(dn[["date", "symbol", "limit_down_flag"]])
    if not flags:
        return pd.DataFrame(
            columns=["date", "symbol", "limit_up_flag", "limit_down_flag"]
        )
    df = flags[0]
    for f in flags[1:]:
        df = df.merge(f, how="outer", on=["date", "symbol"])
    df[["limit_up_flag", "limit_down_flag"]] = df[
        ["limit_up_flag", "limit_down_flag"]
    ].fillna(0)
    return df


def _build_dragon_tiger() -> pd.DataFrame:
    """Aggregate dragon_tiger daily → per (date,symbol) net_amount + appearance flag."""
    df = _read_all_partitions("dragon_tiger", ["date", "symbol", "net_amount"])
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["date", "symbol"])
    df["dt_appearance"] = 1
    return df.groupby(["date", "symbol"], as_index=False).agg(
        dt_net_amount=("net_amount", "sum"),
        dt_appearances=("dt_appearance", "sum"),
    )


def _build_block_trade() -> pd.DataFrame:
    """Aggregate block_trade → (date,symbol) block_count + premium_rate mean."""
    df = _read_all_partitions(
        "block_trade", ["date", "symbol", "premium_rate", "trade_count"]
    )
    if df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["date", "symbol"])
    has_count = "trade_count" in df.columns
    has_prem = "premium_rate" in df.columns
    agg_dict: dict[str, tuple] = {}
    if has_count:
        df["trade_count"] = df["trade_count"].fillna(1)
        agg_dict["block_count"] = ("trade_count", "sum")
    else:
        df["_row"] = 1
        agg_dict["block_count"] = ("_row", "size")
    if has_prem:
        agg_dict["block_premium_rate"] = ("premium_rate", "mean")
    else:
        agg_dict["block_premium_rate"] = ("_row", "size")
    agg = df.groupby(["date", "symbol"], as_index=False).agg(**agg_dict)
    return agg[["date", "symbol", "block_count", "block_premium_rate"]]


def _build_ohlcv(start: str, end: str) -> pd.DataFrame:
    """Read stock_daily for close/volume, adjust-aware by pivoting."""
    return _read_partitions(
        "stock_daily", start, end, ["date", "symbol", "close", "volume", "pct_chg"]
    )


def _add_3d_streak_flag(
    panel: pd.DataFrame, col: str, out: str, k: int = 3
) -> pd.DataFrame:
    """Mark days where the past k days (inclusive) all satisfied condition col != 0.

    panel: date × symbol wide panel for col.
    """
    flag = (panel[col] != 0).astype(int)
    rolling_sum = flag.rolling(k, min_periods=k).sum()
    panel[out] = (rolling_sum == k).astype(int)
    return panel


def _vol_abnormality(amt_panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """MAD z-score per cross-section, return mask |z|>3.

    amt_panel: wide amount date×symbol.
    """
    med = amt_panel.rolling(window, min_periods=window // 2).median()
    mad = (amt_panel - med).abs().rolling(window, min_periods=window // 2).median()
    z = (amt_panel - med) / (mad * 1.4826 + 1e-9)
    return (z.abs() > 3).astype(int)


def build_panel(start: str = "2023-01-01", end: str = "2026-06-30") -> pd.DataFrame:
    """Build the full 12-metric panel as long-form, pivot in place."""
    print(f"[build_panel] window {start} ~ {end}")

    # ── build basic limit_up/down per (date, symbol) ──
    print("[build_panel] load limit_up_pool_tushare / limit_down_pool")
    up_dn = _build_limit_up_flags()
    print(f"  up_dn rows: {len(up_dn):,}")
    if up_dn.empty:
        msg = "no limit_up/limit_down data available"
        raise RuntimeError(msg)

    print("[build_panel] load dragon_tiger")
    dt = _build_dragon_tiger()
    print(f"  dt rows: {len(dt):,}")

    print("[build_panel] load block_trade")
    bt = _build_block_trade()
    print(f"  bt rows: {len(bt):,}")

    # ── load OHLCV ──
    print("[build_panel] load stock_daily")
    ohlcv = _read_partitions(
        "stock_daily", start, end, ["date", "symbol", "close", "volume", "amount"]
    )
    ohlcv = ohlcv.dropna(subset=["date", "symbol"])
    # keep only A-shares (sz 000xxx/300xxx, sh 600xxx/688xxx)
    ohlcv = ohlcv[ohlcv["symbol"].str.match(r"^\d{6}\.(SZ|SH)$")]
    print(f"  ohlcv rows: {len(ohlcv):,}")

    # ── merge all event tables into long-form ──
    long = ohlcv[["date", "symbol", "close", "volume", "amount"]].copy()
    long = long.merge(up_dn, how="left", on=["date", "symbol"])
    long[["limit_up_flag", "limit_down_flag"]] = long[
        ["limit_up_flag", "limit_down_flag"]
    ].fillna(0)
    if not dt.empty:
        long = long.merge(dt, how="left", on=["date", "symbol"])
        long[["dt_appearances", "dt_net_amount"]] = long[
            ["dt_appearances", "dt_net_amount"]
        ].fillna(0)
    else:
        long["dt_appearances"] = 0
        long["dt_net_amount"] = 0.0
    if not bt.empty:
        long = long.merge(bt, how="left", on=["date", "symbol"])
        long[["block_count", "block_premium_rate"]] = long[
            ["block_count", "block_premium_rate"]
        ].fillna(0)
    else:
        long["block_count"] = 0
        long["block_premium_rate"] = 0.0

    # ── pivot to wide ──
    print("[build_panel] pivot to wide panels")

    def _pivot(col: str) -> pd.DataFrame:
        return long.pivot_table(
            index="date", columns="symbol", values=col, aggfunc="first"
        )

    close_w = _pivot("close").sort_index()
    volume_w = _pivot("volume").sort_index()
    amount_w = _pivot("amount").sort_index()
    up_w = _pivot("limit_up_flag").sort_index()
    dn_w = _pivot("limit_down_flag").sort_index()
    dt_app_w = _pivot("dt_appearances").sort_index()
    dt_net_w = _pivot("dt_net_amount").sort_index()
    blk_cnt_w = _pivot("block_count").sort_index()
    blk_pre_w = _pivot("block_premium_rate").sort_index()

    # ── compute behavioral metrics ──
    print("[build_panel] compute rolling metrics")
    up_streak_3 = ((up_w == 1).rolling(3, min_periods=3).sum() == 3).astype(int)
    dn_streak_3 = ((dn_w == 1).rolling(3, min_periods=3).sum() == 3).astype(int)

    # cumulative periods of consecutive limit_up (max streak over rolling 60d window)
    # simpler: rolling 250d count of (up_w == 1) gives frequency
    limit_up_freq_250 = up_w.rolling(WINDOW, min_periods=120).mean()
    limit_dn_freq_250 = dn_w.rolling(WINDOW, min_periods=120).mean()

    # max consecutive limit up over 250d — precompute streak ids
    # Per-symbol vectorized streak id
    def _rolling_max_streak(flags_w: pd.DataFrame, window: int) -> pd.DataFrame:
        # Greedy: compute streak-id column-wise, then rolling max
        # This is O(N * M) — N=rows, M=cols. Acceptable.
        streak_id = (flags_w == 1).astype(int).cumsum() - (flags_w == 1).astype(
            int
        ).cumsum().where(flags_w != 1).ffill().fillna(0)
        # streak_id increases each non-1 day; so current streak length = streak_id.diff_or_reset?
        # Use simpler approach: iterate, reset on zero
        return None

    # Skip max_consecutive_limit_up (compute on the fly later if needed).
    # vol_abnormality based on amount MAD z
    vol_abn = _vol_abnormality(amount_w)
    vol_abn_freq_250 = vol_abn.rolling(WINDOW, min_periods=120).mean()

    up_streak_freq_250 = up_streak_3.rolling(WINDOW, min_periods=120).mean()
    dn_streak_freq_250 = dn_streak_3.rolling(WINDOW, min_periods=120).mean()
    dt_app_sum_250 = dt_app_w.rolling(WINDOW, min_periods=120).sum()
    dt_net_sum_250 = dt_net_w.rolling(WINDOW, min_periods=120).sum()
    blk_cnt_sum_250 = blk_cnt_w.rolling(WINDOW, min_periods=120).sum()
    blk_pre_mean_250 = blk_pre_w.rolling(WINDOW, min_periods=120).mean()

    # volatility 60d realized = std of daily return
    ret = close_w.pct_change()
    vol_60 = ret.rolling(60, min_periods=30).std()

    # turnover proxy = volume rank (proxy since free_shares meta may not be cleanly available)
    # use rolling mean of log(1+volume) rank across stocks per day
    vol_mean_250 = volume_w.rolling(WINDOW, min_periods=120).mean()
    turnover_rank = vol_mean_250.rank(axis=1, pct=True)  # 0..1, daily cross-section

    # volatility rank (cross-section)
    vol_rank = vol_60.rank(axis=1, pct=True)

    # ── assemble panel: long form with snapshot dates (quarter ends) ──
    metrics = {
        "limit_up_freq": limit_up_freq_250,
        "limit_down_freq": limit_dn_freq_250,
        "dt_appearances": dt_app_sum_250,
        "dt_net_amount": dt_net_sum_250,
        "block_trade_count": blk_cnt_sum_250,
        "block_premium_avg": blk_pre_mean_250,
        "up_streak_freq": up_streak_freq_250,
        "down_streak_freq": dn_streak_freq_250,
        "vol_abnormality_freq": vol_abn_freq_250,
        "volatility_60d": vol_60,
        "volatility_rank": vol_rank,
        "turnover_rank": turnover_rank,
    }
    # long-form stack
    name_to_series = {k: v.stack() for k, v in metrics.items()}
    panel_long = pd.DataFrame(name_to_series)
    panel_long.index.names = ["date", "symbol"]
    panel_long = panel_long.reset_index()
    panel_long = panel_long.dropna(subset=["limit_up_freq"])  # requires window
    print(
        f"[build_panel] full panel: {panel_long.shape}, dates={panel_long['date'].nunique()}"
    )
    return panel_long


def snapshot_quarters(panel: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    full_path = out_dir / "full_panel.parquet"
    panel.to_parquet(full_path, index=False)
    print(f"[snapshot] wrote {full_path}")
    for qe in QUARTER_ENDS:
        # nearest available date <= qe
        avail = panel[panel["date"] <= qe]["date"].unique()
        if len(avail) == 0:
            continue
        snap_date = max(avail)
        snap = panel[panel["date"] == snap_date]
        out_file = out_dir / f"snapshot_{qe.strftime('%Y%m%d')}.parquet"
        snap.to_parquet(out_file, index=False)
        print(
            f"[snapshot] {out_file.name}: {len(snap):,} rows (snap_date={snap_date.date()})"
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        from analysis_v2.core.config import TEMP_DIR
        from analysis_v2.core.run_context import init_run_context

        ctx = init_run_context(domain="research", command="behavior_build")
        out_dir = ctx.output_dir(TEMP_DIR / "research") / "panel"
    panel = build_panel()
    snapshot_quarters(panel, out_dir)
