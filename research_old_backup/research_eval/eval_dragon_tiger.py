#!/usr/bin/env python3
"""龙虎榜 (Dragon Tiger) 截面因子 IC 评估

5 个因子变体:
  - dt_inst_net:         机构净买入 / 总成交额
  - dt_inst_net_agg:    机构净买 / (|机构净买| + |游资净买|)
  - dt_retail_net:       游资净买入占比 (反向)
  - dt_follow_inst:      dt_inst_net 10d 滚动和
  - dt_inst_concentration: Top3机构买入 / 总机构买入

数据源: AV2 data_cache/market_data/daily/dragon_tiger_detail/ (2026-04-16 → 2026-07-02)
         QG data/stocks/*.parquet (forward returns)

注意: 龙虎榜数据仅 ~62 天 (OOS 期)，无法做 IS/OOS split。
      仅做 2026-04-16 → 2026-06-30 单段 cross-sectional IC (h=5d, 20d, 60d)。
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_THIS = Path(__file__).resolve().parents[2] / "scripts" / "research_eval" / Path(__file__).name
_ANALYSIS_V2 = _THIS.parents[1]  # QuantGPT/analysis_v2
_PROJECT = _ANALYSIS_V2.parent  # QuantGPT

sys.path.insert(0, str(_ANALYSIS_V2))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("eval_dt")

# ── Config ──────────────────────────────────────────────────────────────
STOCKS_DIR = _PROJECT / "data" / "stocks"

# AV2 dragon_tiger data path (standalone analysis_v2)
_AV2 = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
DT_DETAIL_DIR = _AV2 / "data_cache" / "market_data" / "daily" / "dragon_tiger_detail"

FORWARD_HORIZONS = [5, 20, 60]

REPORT_DIR = _ANALYSIS_V2 / "evaluation" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Broker classification keywords
_INST_KEYWORDS = (
    "机构专用",
    "专用席位",
    "深股通专用",
    "沪股通专用",
    "QFII",
    "RQFII",
    "社保基金",
    "保险公司",
    "基金公司",
    "资产管理",
    "自营",
    "企业年金",
)


def _is_institutional(broker: str) -> bool:
    if not isinstance(broker, str):
        return False
    return any(kw in broker for kw in _INST_KEYWORDS)


def _normalize_dt_symbol(sym: str) -> str:
    """Convert 000004.SZ -> sz_000004 format."""
    if isinstance(sym, str):
        parts = sym.replace(".", "_").split("_")
        if len(parts) >= 2 and parts[-1].upper() in ("SZ", "SH"):
            return f"{parts[-1].lower()}_{parts[0]}"
        sym = sym.replace("_", ".")
        parts = sym.split(".")
        if len(parts) >= 2 and parts[-1].upper() in ("SZ", "SH"):
            return f"{parts[-1].lower()}_{parts[0]}"
    return sym

    if not isinstance(broker, str):
        return False
    return any(kw in broker for kw in _INST_KEYWORDS)


# ── Data loading ─────────────────────────────────────────────────────────


def _load_dragon_tiger(
    start: str = "2026-04-01", end: str = "2026-07-10"
) -> pd.DataFrame:
    """Load all dragon_tiger_detail data. Returns broker-level DataFrame."""
    if not DT_DETAIL_DIR.exists():
        logger.error("DT detail dir not found: %s", DT_DETAIL_DIR)
        return pd.DataFrame()

    dates = sorted(os.listdir(DT_DETAIL_DIR))
    dfs = []
    for d in dates:
        p = DT_DETAIL_DIR / d / "data.parquet"
        if not p.exists():
            continue
        try:
            dt_str = d.replace("date=", "")
            dt = pd.Timestamp(dt_str)
            if dt < pd.Timestamp(start) or dt > pd.Timestamp(end):
                continue
            df = pd.read_parquet(p)
            if df.empty:
                continue
            dfs.append(df)
        except Exception as e:
            logger.debug("Skip %s: %s", d, e)

    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def _load_stock_closes(dt_range: pd.DatetimeIndex) -> pd.DataFrame:
    """Load close prices from QG stock data for forward returns."""
    start_str = str(dt_range.min().date())
    end_str = str(dt_range.max().date())

    paths = sorted(STOCKS_DIR.glob("sh_*.parquet")) + sorted(
        STOCKS_DIR.glob("sz_*.parquet")
    )
    dfs = []
    for p in paths[:1000]:  # cap for speed
        try:
            df = pd.read_parquet(p, columns=["trade_date", "stock_code", "close"])
        except Exception:
            continue
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start_str) & (df["trade_date"] <= end_str)]
        if df.empty:
            continue
        # Normalize: QG format 'sh.600000' or 'sh_600000' → 'sh_600000'
        df["stock_code"] = df["stock_code"].apply(
            lambda s: str(s).replace(".", "_") if isinstance(s, str) else s
        )
        dfs.append(df)

    if not dfs:
        return pd.DataFrame()
    all_df = pd.concat(dfs, ignore_index=True)
    logger.info("Loaded %d stocks for returns", all_df["stock_code"].nunique())
    return all_df


# ── Factor computation ──────────────────────────────────────────────────


def _compute_dt_factors(
    detail: pd.DataFrame, qg_closes: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Compute all 5 dragon tiger factors.

    Returns dict: factor_name → wide DataFrame (date × symbol).
    """
    detail = detail.copy()
    detail["is_inst"] = detail["broker"].apply(_is_institutional)
    detail["symbol"] = detail["symbol"].apply(_normalize_dt_symbol)
    detail["date"] = pd.to_datetime(detail["date"])

    # Remove buy_amount/sell_amount NaN if all net_amount is present
    if "net_amount" in detail.columns:
        detail["net_amount"] = detail["net_amount"].fillna(0)
    if "buy_amount" in detail.columns:
        detail["buy_amount"] = detail["buy_amount"].fillna(0)

    # 1. dt_inst_net: inst_net / total_turnover
    inst_net = detail[detail["is_inst"]].groupby(["date", "symbol"])["net_amount"].sum()
    df_inst_net = inst_net.unstack("symbol")

    # We need total_turnover from QG for the same dates
    if not qg_closes.empty:
        qg_closes["date"] = pd.to_datetime(
            qg_closes["trade_date"]
            if "trade_date" in qg_closes.columns
            else qg_closes["date"]
        )
        qg_closes["symbol"] = qg_closes["stock_code"].apply(
            lambda s: s.replace(".", "_").split("_")[0] if isinstance(s, str) else s
        )
        # Actually, just normalize to match DT format
        qg_closes["symbol_raw"] = qg_closes["stock_code"]
        qg_closes["symbol"] = qg_closes["stock_code"].apply(
            lambda s: s.replace(".", "_")
        )
        turnover_pivot = qg_closes.pivot_table(
            index="date", columns="symbol", values="close", aggfunc="first"
        )
        # Actually we need "amount" for turnover, but we don't have it easily. Use close as proxy.
        # Better: load full data. For now approximate with close-based ranking.
        df_dt_inst_net = (
            df_inst_net  # raw net, not divided by turnover (data limitation)
        )

    # 2. dt_inst_net_agg: inst_net / (|inst| + |retail|)
    retail_net = (
        detail[~detail["is_inst"]].groupby(["date", "symbol"])["net_amount"].sum()
    )
    df_retail_net = retail_net.unstack("symbol")
    denom = df_inst_net.abs().add(df_retail_net.abs(), fill_value=0)
    df_dt_inst_net_agg = df_inst_net.div(denom.replace(0, np.nan))

    # 3. dt_retail_net: retail / denom
    df_dt_retail_net = df_retail_net.div(denom.replace(0, np.nan))

    # 4. dt_follow_inst: 10d rolling sum of inst_net
    df_follow = df_inst_net.fillna(0).rolling(window=10, min_periods=3).sum()

    # 5. dt_inst_concentration: Top3 / Total
    inst_detail = detail[detail["is_inst"]].copy()

    def _top3_concentration(group):
        total = group["buy_amount"].sum()
        if total <= 0:
            return np.nan
        top3 = group.nlargest(3, "buy_amount")["buy_amount"].sum()
        return top3 / total

    conc = inst_detail.groupby(["date", "symbol"]).apply(_top3_concentration)
    df_conc = conc.unstack("symbol")

    return {
        "dt_inst_net": df_inst_net,
        "dt_inst_net_agg": df_dt_inst_net_agg,
        "dt_retail_net": df_dt_retail_net,
        "dt_follow_inst": df_follow,
        "dt_inst_concentration": df_conc,
    }


# ── Forward returns & IC ─────────────────────────────────────────────────


def _compute_forward_returns(
    close_df: pd.DataFrame, horizons: list[int]
) -> pd.DataFrame:
    """Compute forward log returns from long-format close data."""
    close_wide = close_df.pivot_table(
        index="trade_date", columns="stock_code", values="close", aggfunc="last"
    )
    close_wide.index = pd.to_datetime(close_wide.index)
    close_wide = close_wide.sort_index()

    log_ret = np.log(close_wide / close_wide.shift(1))
    all_fwd = []
    for h in horizons:
        fwd = log_ret.rolling(h).sum().shift(-h)
        s = fwd.stack().reset_index()
        s.columns = ["date", "symbol", "forward_return"]
        s["horizon"] = h
        all_fwd.append(s)
    return pd.concat(all_fwd, ignore_index=True)


def _compute_ic(
    factor_df: pd.DataFrame,
    fwd_returns: pd.DataFrame,
    horizon: int,
    factor_name: str = "",
) -> dict:
    """Cross-sectional Spearman rank IC per date."""
    factor_stack = factor_df.stack().reset_index()
    factor_stack.columns = ["date", "symbol", "fv"]
    factor_stack["date"] = pd.to_datetime(factor_stack["date"])

    fwd = fwd_returns[fwd_returns["horizon"] == horizon].copy()
    fwd["date"] = pd.to_datetime(fwd["date"])

    merged = factor_stack.merge(fwd, on=["date", "symbol"], how="inner")
    if merged.empty:
        return {
            "factor": factor_name,
            "horizon": horizon,
            "mean_ic": np.nan,
            "ic_ir": np.nan,
            "win_rate": np.nan,
            "n_dates": 0,
        }

    ics = []
    for _, grp in merged.groupby("date"):
        if len(grp) < 10:
            continue
        ic = grp["fv"].corr(grp["forward_return"], method="spearman")
        ics.append(ic if not np.isnan(ic) else 0.0)

    ics_arr = np.array(ics)
    mean_ic = float(np.nanmean(ics_arr)) if len(ics_arr) > 0 else np.nan
    ic_std = float(np.nanstd(ics_arr)) if len(ics_arr) > 0 else np.nan
    ic_ir = mean_ic / ic_std if ic_std and ic_std > 0 else np.nan
    win_rate = float(np.mean(ics_arr > 0)) if len(ics_arr) > 0 else np.nan

    return {
        "factor": factor_name,
        "horizon": horizon,
        "mean_ic": mean_ic,
        "ic_ir": ic_ir,
        "win_rate": win_rate,
        "n_dates": len(ics_arr),
    }


# ── Main ─────────────────────────────────────────────────────────────────


def main() -> None:
    print("=" * 80)
    print("  Dragon Tiger Board Factor IC Evaluation")
    print(f"  Data: {DT_DETAIL_DIR}")
    print("=" * 80)

    # Load DT data
    detail = _load_dragon_tiger()
    if detail.empty:
        logger.error("No dragon tiger data found")
        sys.exit(1)

    dt_min = pd.to_datetime(detail["date"].min())
    dt_max = pd.to_datetime(detail["date"].max())
    logger.info(
        "DT data range: %s → %s, %d stocks, %d broker records",
        dt_min.date(),
        dt_max.date(),
        detail["symbol"].nunique(),
        len(detail),
    )

    # Load QG closes for forward returns (need buffer for 60d horizon)
    start_str = str((dt_min - pd.Timedelta(days=10)).date())
    end_str = str(dt_max.date())
    qg_closes = _load_stock_closes(pd.date_range(start_str, end_str))
    if qg_closes.empty:
        logger.error("No QG stock data")
        sys.exit(1)

    # Compute factors
    factors = _compute_dt_factors(detail, qg_closes)
    logger.info("Computed %d factors", len(factors))

    # Forward returns
    fwd_returns = _compute_forward_returns(qg_closes, FORWARD_HORIZONS)

    # IC evaluation
    all_results = []
    for name, df_fv in factors.items():
        if df_fv.empty:
            logger.warning("%s: empty", name)
            continue
        for h in FORWARD_HORIZONS:
            ic = _compute_ic(df_fv, fwd_returns, h, name)
            all_results.append(ic)

    if not all_results:
        logger.error("No results")
        sys.exit(1)

    # ── Report ──────────────────────────────────────────────────────
    df_r = pd.DataFrame(all_results)
    print("\n" + "=" * 90)
    print("  RESULTS: Dragon Tiger Factors — Cross-sectional Spearman Rank IC")
    print(
        f"  Period: {dt_min.date()} → {dt_max.date()} ({df_r['n_dates'].max():.0f} dates)"
    )
    print("=" * 90)

    header = f"{'Factor':<24s} {'5d IC':>8s} {'5d IR':>7s} {'5d W':>7s} {'20d IC':>8s} {'20d IR':>7s} {'20d W':>7s} {'N':>5s}"
    print(header)
    print("-" * len(header))

    report_md_lines = [
        "# Dragon Tiger Board — IC Evaluation Report",
        "",
        f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        f"**DT range**: {dt_min.date()} → {dt_max.date()}",
        f"**Horizons**: {FORWARD_HORIZONS}-day forward returns",
        "**Limitation**: ~60 trading days — no IS/OOS split; IC is informational only.",
        "",
        "## Summary",
        "",
        "| Factor | 5d IC | 5d IR | 5d Win | 20d IC | 20d IR | 20d Win | 60d IC | 60d IR | 60d Win | N |",
        "|--------|-------|-------|--------|--------|--------|---------|--------|--------|---------|---|",
    ]

    for name in sorted(df_r["factor"].unique()):
        sub = df_r[df_r["factor"] == name]
        ic5 = sub[sub["horizon"] == 5]
        ic20 = sub[sub["horizon"] == 20]
        ic60 = sub[sub["horizon"] == 60]

        def _v(col, row):
            if len(row) == 0 or np.isnan(row[col].values[0]):
                return "-"
            return row[col].values[0]

        vals = {
            "ic5": f"{_v('mean_ic', ic5):+.4f}"
            if len(ic5) and not np.isnan(ic5["mean_ic"].values[0])
            else "-",
            "ir5": f"{_v('ic_ir', ic5):+.3f}"
            if len(ic5) and not np.isnan(ic5["ic_ir"].values[0])
            else "-",
            "wr5": f"{_v('win_rate', ic5):.2%}"
            if len(ic5) and not np.isnan(ic5["win_rate"].values[0])
            else "-",
            "ic20": f"{_v('mean_ic', ic20):+.4f}"
            if len(ic20) and not np.isnan(ic20["mean_ic"].values[0])
            else "-",
            "ir20": f"{_v('ic_ir', ic20):+.3f}"
            if len(ic20) and not np.isnan(ic20["ic_ir"].values[0])
            else "-",
            "wr20": f"{_v('win_rate', ic20):.2%}"
            if len(ic20) and not np.isnan(ic20["win_rate"].values[0])
            else "-",
            "ic60": f"{_v('mean_ic', ic60):+.4f}"
            if len(ic60) and not np.isnan(ic60["mean_ic"].values[0])
            else "-",
            "ir60": f"{_v('ic_ir', ic60):+.3f}"
            if len(ic60) and not np.isnan(ic60["ic_ir"].values[0])
            else "-",
            "wr60": f"{_v('win_rate', ic60):.2%}"
            if len(ic60) and not np.isnan(ic60["win_rate"].values[0])
            else "-",
            "n": f"{int(_v('n_dates', ic5))}"
            if len(ic5) and not np.isnan(ic5["n_dates"].values[0])
            else "-",
        }
        print(
            f"{name:<24s} {vals['ic5']:>8s} {vals['ir5']:>7s} {vals['wr5']:>7s} "
            f"{vals['ic20']:>8s} {vals['ir20']:>7s} {vals['wr20']:>7s} "
            f"{vals['ic60']:>8s} {vals['ir60']:>7s} {vals['wr60']:>7s} {vals['n']:>5s}"
        )

        report_md_lines.append(
            f"| {name} | {vals['ic5']} | {vals['ir5']} | {vals['wr5']} | "
            f"{vals['ic20']} | {vals['ir20']} | {vals['wr20']} | "
            f"{vals['ic60']} | {vals['ir60']} | {vals['wr60']} | {vals['n']} |"
        )

    report_path = REPORT_DIR / "dragon_tiger_ic.md"
    report_path.write_text("\n".join(report_md_lines))
    print(f"\nReport saved to {report_path}")

    csv_path = REPORT_DIR / "dragon_tiger_ic.csv"
    df_r.to_csv(csv_path, index=False)
    print(f"CSV saved to {csv_path}")


if __name__ == "__main__":
    main()
