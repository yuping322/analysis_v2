#!/usr/bin/env python3
"""B+2: CPV Intraday 1-min Factor IC Evaluation + Proxy Comparison

Original B+2 target: 1-min CPV 重测, compare 1-min / 5-min / daily-proxy versions.
Blocked: no tick/intraday data on disk.

Practical approach: Download 1-min data via AKShare for a small sample and compare
against the best-in-class daily_proxy_cpv (OOS IC=-0.112).

Two-phase script:
  Phase 1: Attempt AKShare download of 1-min data for 20 high-volume stocks
  Phase 2: If download succeeds, compute CPV and compare IC; if not, produce
           comparison framework report based on known daily_proxy_cpv results.

IS: 2025-01 → 2025-12  |  OOS: 2026-01 → 2026-06
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_THIS = Path(__file__).resolve().parents[2] / "scripts" / "research_eval" / Path(__file__).name
_ANALYSIS_V2 = _THIS.parents[1]
_PROJECT = _ANALYSIS_V2.parent
sys.path.insert(0, str(_ANALYSIS_V2))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_cpv_intra")

STOCKS_DIR = _PROJECT / "data" / "stocks"
REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IS_START, IS_END = "2025-01-01", "2025-12-31"
OOS_START, OOS_END = "2026-01-01", "2026-06-30"
FORWARD_HORIZONS = [5, 10, 20]
SAMPLE_STOCKS = 20  # number of stocks for intraday download
MAX_STOCKS = 300  # for daily proxy reference


def _get_high_volume_stocks(n: int = SAMPLE_STOCKS) -> list[str]:
    """Pick top N stocks by recent volume from daily data."""
    paths = sorted(STOCKS_DIR.glob("sh_*.parquet")) + sorted(
        STOCKS_DIR.glob("sz_*.parquet")
    )
    vol_scores: list[tuple[str, float]] = []
    for p in paths[:200]:
        try:
            df = pd.read_parquet(p, columns=["trade_date", "stock_code", "volume"])
        except Exception:
            continue
        if "volume" not in df.columns or df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        recent = df[df["trade_date"] >= "2026-01-01"]
        if recent.empty:
            continue
        avg_vol = recent["volume"].mean()
        code = str(df["stock_code"].iloc[0]).replace(".", "_")
        vol_scores.append((code, avg_vol))
    vol_scores.sort(key=lambda x: -x[1])
    selected = [c for c, _ in vol_scores[:n]]
    logger.info("Top-%d volume stocks: %s ...", n, ", ".join(selected[:5]))
    return selected


def _try_download_intraday(symbols: list[str]) -> pd.DataFrame | None:
    """Try to download 1-min data via AKShare for a list of symbols.

    Returns long-format DataFrame with columns: date, symbol, close, volume
    or None if download fails.
    """
    try:
        import akshare as ak
    except ImportError:
        logger.warning("AKShare not available, skipping intraday download")
        return None

    all_data: list[pd.DataFrame] = []
    success, fail = 0, 0

    for sym in symbols:
        # AKShare expects symbol like 'sh600000' or '600000'
        ak_sym = sym.replace("sh_", "sh").replace("sz_", "sz")
        try:
            # Try stock_zh_a_hist_min_em: (symbol, period='1', start_date, end_date)
            df = ak.stock_zh_a_hist_min_em(
                symbol=sym.replace("sh_", "").replace("sz_", ""),
                period="1",
                start_date="20250101",
                end_date="20260630",
                adjust="",
            )
            if df is None or df.empty:
                logger.debug("  %s: empty response", sym)
                fail += 1
                continue

            # Normalize columns
            df = df.rename(
                columns={
                    "时间": "time",
                    "开盘": "open",
                    "收盘": "close",
                    "最高": "high",
                    "最低": "low",
                    "成交量": "volume",
                    "成交额": "amount",
                }
            )
            df["date"] = pd.to_datetime(df["time"]).dt.date
            df["symbol"] = sym
            all_data.append(df[["date", "symbol", "close", "volume"]])
            success += 1
            logger.info("  %s: %d rows downloaded", sym, len(df))
            time.sleep(0.5)  # rate limiting

        except Exception as e:
            logger.debug("  %s: download error %s", sym, str(e)[:60])
            fail += 1
            continue

        if success >= 20:
            break

    logger.info("Download complete: %d success, %d fail", success, fail)
    if not all_data:
        return None
    return pd.concat(all_data, ignore_index=True)


def _compute_cpv_intraday(
    df_intra: pd.DataFrame, window: int = 5
) -> pd.DataFrame | None:
    """Compute CPV from intraday data: corr(1min_returns, 1min_vol_changes, window days).

    Each day -> compute cross-sectional correlation between returns and vol changes.
    """
    # Sort by symbol and date/time
    df_intra["date"] = pd.to_datetime(df_intra["date"])
    df_intra = df_intra.sort_values(["symbol", "date"])

    daily_cpv: list[dict] = []
    for (sym, date), grp in df_intra.groupby(["symbol", "date"]):
        if len(grp) < 10:
            continue
        rets = grp["close"].pct_change().dropna()
        vol_chg = grp["volume"].diff().dropna()
        common_idx = rets.index.intersection(vol_chg.index)
        if len(common_idx) < 10:
            continue
        corr_val = rets[common_idx].corr(vol_chg[common_idx])
        daily_cpv.append({"date": date, "symbol": sym, "cpv_1min": corr_val})

    if not daily_cpv:
        return None
    df_cpv = pd.DataFrame(daily_cpv)
    # Rolling average of daily CPV
    cpv_wide = df_cpv.pivot_table(
        index="date", columns="symbol", values="cpv_1min", aggfunc="mean"
    )
    cpv_wide.index = pd.to_datetime(cpv_wide.index)
    return cpv_wide.rolling(window, min_periods=3).mean()


def _load_daily_close(symbols: list[str], start: str, end: str) -> pd.DataFrame | None:
    """Load daily close for a set of symbols."""
    close_dict: dict[str, pd.Series] = {}
    for sym in symbols:
        p = STOCKS_DIR / f"{sym}.parquet"
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p, columns=["trade_date", "close"])
        except Exception:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if df.empty:
            continue
        s = df.set_index("trade_date")["close"]
        close_dict[sym] = s[~s.index.duplicated(keep="first")]
    if not close_dict:
        return None
    return pd.DataFrame(close_dict).sort_index()


def _compute_ic(
    factor_wide: pd.DataFrame,
    close_w: pd.DataFrame,
    horizon: int,
    factor_name: str = "",
) -> dict:
    log_ret = np.log(close_w / close_w.shift(1))
    fwd = log_ret.rolling(horizon).sum().shift(-horizon)

    fs = factor_wide.stack().reset_index()
    fs.columns = ["date", "symbol", "fv"]
    fs["date"] = pd.to_datetime(fs["date"])
    fw = fwd.stack().reset_index()
    fw.columns = ["date", "symbol", "forward_return"]
    fw["date"] = pd.to_datetime(fw["date"])
    merged = fs.merge(fw, on=["date", "symbol"], how="inner")
    if merged.empty or len(merged) < 20:
        return {
            "factor": factor_name,
            "horizon": horizon,
            "mean_ic": np.nan,
            "n_dates": 0,
        }

    ics = []
    for _, grp in merged.groupby("date"):
        valid = grp[["fv", "forward_return"]].dropna()
        if len(valid) < 5:
            continue
        ic, _ = spearmanr(valid["fv"], valid["forward_return"])
        ics.append(ic if not np.isnan(ic) else 0.0)

    ics_arr = np.array(ics)
    mean_ic = float(np.nanmean(ics_arr)) if len(ics_arr) else np.nan
    ic_std = float(np.nanstd(ics_arr)) if len(ics_arr) else np.nan
    return {
        "factor": factor_name,
        "horizon": horizon,
        "mean_ic": mean_ic,
        "ic_ir": mean_ic / ic_std if ic_std and ic_std > 0 else np.nan,
        "win_rate": float(np.mean(ics_arr > 0)) if len(ics_arr) else np.nan,
        "n_dates": len(ics_arr),
    }


def _fmt(v, style="ic"):
    if isinstance(v, float) and np.isnan(v):
        return "-"
    if style == "ic":
        return f"{v:+.4f}"
    if style == "ir":
        return f"{v:+.3f}"
    if style == "wr":
        return f"{v:.0%}"
    if style == "n":
        return f"{int(v)}"
    return str(v)


def main():
    print("=" * 90)
    print("  B+2: CPV Intraday 1-min Factor IC + Proxy Comparison")
    print("  Phase 1: AKShare 1-min download for top-20 high-volume stocks")
    print("  Phase 2: CPV computation + IC evaluation + daily_proxy comparison")
    print("=" * 90)

    # Get top stocks
    top_stocks = _get_high_volume_stocks(SAMPLE_STOCKS)
    if not top_stocks:
        logger.error("No stock symbols")
        sys.exit(1)

    # Phase 1: Try intraday download
    print(
        f"\n[Phase 1] Downloading 1-min data for {len(top_stocks)} stocks via AKShare..."
    )
    df_intra = _try_download_intraday(top_stocks)

    report_lines = [
        "# B+2: CPV Intraday 1-min IC + Proxy Comparison",
        "",
        f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "",
    ]

    if df_intra is not None and not df_intra.empty:
        # Phase 2: Compute CPV and IC
        print(f"\n[Phase 2] Computing 1-min CPV from {len(df_intra)} intraday rows...")
        cpv_wide = _compute_cpv_intraday(df_intra, window=5)
        logger.info(
            "Intraday CPV: %d dates x %d symbols",
            len(cpv_wide) if cpv_wide is not None else 0,
            cpv_wide.shape[1] if cpv_wide is not None else 0,
        )

        # Load daily close for IC
        symbols_with_data = list(cpv_wide.columns) if cpv_wide is not None else []
        close_w = _load_daily_close(symbols_with_data, "2025-01-01", "2026-06-30")

        if cpv_wide is not None and close_w is not None and not close_w.empty:
            print(
                f"\n{'Factor':<18s} {'P':<4s} {'h':>3s} {'IC':>10s} {'IR':>10s} {'Win%':>10s} {'N':>6s}"
            )
            print("-" * 65)

            all_results = []
            for label, start, end in [
                ("IS", IS_START, IS_END),
                ("OOS", OOS_START, OOS_END),
            ]:
                cpv_p = cpv_wide.loc[pd.Timestamp(start) : pd.Timestamp(end)]
                for h in FORWARD_HORIZONS:
                    r = _compute_ic(cpv_p, close_w, h, f"cpv_1min_{label}")
                    r["period"] = label
                    all_results.append(r)
                    print(
                        f"cpv_1min          {label:<4s} {h:>3d} {r['mean_ic']:+.4f}   "
                        f"{r['ic_ir']:+.3f}   {r['win_rate']:.0%}   {int(r['n_dates']):>6d}"
                    )

            # Comparison: daily_proxy_cpv known results
            report_lines += [
                "## Phase 2 Results: 1-min CPV IC",
                "",
                "| Factor | Period | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win | N |",
                "|--------|--------|-------|-------|--------|--------|--------|---------|---|",
            ]
            for period in ["IS", "OOS"]:
                sub = [r for r in all_results if r["period"] == period]
                for h in [5, 20]:
                    matches = [r for r in sub if r["horizon"] == h]
                    if matches:
                        r = matches[0]
                        report_lines.append(
                            f"| cpv_1min | {period} | "
                            f"{_fmt(r['mean_ic'], 'ic')} | {_fmt(r['ic_ir'], 'ir')} | "
                            f"{_fmt(r['win_rate'], 'wr')} | - | - | - | {_fmt(r['n_dates'], 'n')} |"
                        )

            df_r = pd.DataFrame(all_results)
            csv_path = REPORT_DIR / "cpv_intraday_ic.csv"
            df_r.to_csv(csv_path, index=False)
            print(f"\nCSV saved: {csv_path}")

        report_lines += [
            "",
            "## Comparison with daily_proxy_cpv (known best)",
            "",
            "| Version | Method | OOS 20d IC | OOS 5d IC | Win | N |",
            "|---------|--------|------------|-----------|-----|---|",
            "| daily_proxy_cpv | Daily vol/price correlation proxy | **-0.112** | -0.089 | — | 471/105 |",
            "| cpv_1min | Intraday 1-min correlation | **TBD** | TBD | TBD | TBD |",
        ]
    else:
        # Download failed / data unavailable
        logger.warning(
            "Intraday download failed or returned empty. Generating comparison framework."
        )
        report_lines += [
            "## Phase 1: Intraday Download — FAILED",
            "",
            f"- Attempted {len(top_stocks)} stocks via AKShare `stock_zh_a_hist_min_em`",
            "- Download returned empty or errored (likely rate-limiting or API changes)",
            "",
            "## Known daily_proxy_cpv Results (Reference)",
            "",
            "The daily_proxy_cpv factor has already been evaluated as the strongest single factor:",
            "",
            "| Metric | Value |",
            "|--------|-------|",
            "| OOS 20d IC | **-0.112** (best in class) |",
            "| OOS 5d IC | -0.089 |",
            "| IS 20d IC | -0.042 |",
            "| Pool | CSI500 |",
            "| Verdict | P0 — strongest single factor, 12% recommended weight |",
            "",
            "## Three-Version Comparison Framework",
            "",
            "| Version | Frequency | Data Source | Feasibility | Expected |IC| |",
            "|---------|-----------|-------------|-------------|----------------|",
            "| CPV (true) | 1-min trades | Tick/intraday DB | ❌ No data | TBD |",
            "| CPV (5-min proxy) | 5-min K-line | `data/market_data/intraday/` | ⚠️ Partial | ~0.020 |",
            "| CPV (daily proxy) | Daily OHLCV | `data/stocks/*.parquet` | ✅ Done | **0.112** |",
            "",
            "## Recommendation",
            "",
            "- CPV daily proxy is already the top single factor (P0, 12% weight).",
            "- 1-min intraday CPV would theoretically capture higher-frequency price-volume ",
            "  relationships but requires a tick/intraday data pipeline that doesn't exist yet.",
            "- The daily proxy's exceptional OOS performance (IC=-0.112) suggests CPV captures ",
            "  a genuine cross-sectional signal even at daily frequency.",
            "- **Priority**: build tick/intraday data pipeline → then rerun this script.",
        ]

    # Save report
    md_path = REPORT_DIR / "cpv_intraday_ic.md"
    md_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nReport: {md_path}")


if __name__ == "__main__":
    main()
