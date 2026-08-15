"""事件研究：上涨过程中摸新高后是否大概率回调，回调后能否积累能量再创新高。

用法:
    uv run python3 scripts/research/new_high_pullback.py [--start 2018-01-01] [--end 2026-08-03] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportions_ztest

from analysis_v2.core.config import TEMP_DIR

INDEX_SYMBOLS = [
    "000001.SH",  # 上证指数
    "000300.SH",  # 沪深300
    "000905.SH",  # 中证500
    "000016.SH",  # 上证50
    "000852.SH",  # 中证1000
    "399006.SZ",  # 创业板指
]
ETF_SYMBOLS = [
    "510300.SH",  # 沪深300ETF
    "510500.SH",  # 中证500ETF
    "510050.SH",  # 上证50ETF
    "512100.SH",  # 中证1000ETF
    "159915.SZ",  # 创业板ETF
]

HORIZONS = [20, 60, 120, 250]  # 新高窗口（交易日）
LOOKAHEAD_DAYS = [5, 10, 20]  # 回调观察期
PULLBACK_THRESHOLDS = [0.02, 0.05]  # 回调幅度阈值
REBREAK_WINDOWS = [10, 20, 60]  # 重新创新高的观察窗口
UP_MA = 20
TREND_MA = 60


@dataclass
class EventStudyResult:
    summary: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    events: pd.DataFrame = field(default_factory=pd.DataFrame)


def load_table(table: str) -> pd.DataFrame:
    """从分区路径提取日期加载表，兼容 date 列缺失/为 None 的 partition 与 schema drift。"""
    parts = []
    sym_col = {"index_daily": "index_code", "etf_hist": "etf_code"}.get(table, "symbol")
    need = ["open", "high", "low", "close", "volume"]
    for f in sorted(
        Path("data_cache/market_data/daily").glob(f"{table}/date=*/data.parquet")
    ):
        date_str = f.parent.name.split("=", 1)[1]
        df = pd.read_parquet(f).reset_index(drop=True)
        if sym_col in df.columns:
            df["symbol"] = df[sym_col]
        if "symbol" not in df.columns:
            continue
        for col in [*need, "date"]:
            if col not in df.columns:
                df[col] = np.nan
        df["_pdate"] = pd.to_datetime(date_str)
        parts.append(df[["symbol", "date", "_pdate", *need]])
    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=["symbol"])
    df["symbol"] = df["symbol"].astype(str).str.upper()
    if df["date"].notna().any():
        d = pd.to_datetime(df["date"], errors="coerce")
        df["date"] = d.where(d.notna(), df["_pdate"])
    else:
        df["date"] = df["_pdate"]
    df = df.drop(columns=["_pdate"])
    df = df.sort_values(["symbol", "date"]).drop_duplicates(
        ["symbol", "date"], keep="last"
    )
    return df[["symbol", "date", "open", "high", "low", "close", "volume"]].reset_index(
        drop=True
    )


def build_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    """返回 {symbol: OHLCV DataFrame}，index=date。"""
    idx = load_table("index_daily")
    etf = load_table("etf_hist")
    raw = pd.concat([idx, etf], ignore_index=True)
    raw = raw[raw["symbol"].isin(INDEX_SYMBOLS + ETF_SYMBOLS)]
    raw = raw[(raw["date"] >= start) & (raw["date"] <= end)]
    panels: dict[str, pd.DataFrame] = {}
    for sym, grp in raw.groupby("symbol"):
        g = grp.set_index("date").sort_index()
        for col in ["open", "high", "low", "close", "volume"]:
            g[col] = pd.to_numeric(g[col], errors="coerce")
        panels[sym] = g
    return panels


def compute_features(close: pd.Series, up_ma: int, trend_ma: int) -> pd.DataFrame:
    """上涨过程判定：close > MA(up_ma) 且 MA(up_ma) > MA(trend_ma)。"""
    ma_up = close.rolling(up_ma).mean()
    ma_tr = close.rolling(trend_ma).mean()
    feat = pd.DataFrame({"close": close, "ma_up": ma_up, "ma_tr": ma_tr})
    up = (close > ma_up) & (ma_up > ma_tr)
    feat["uptrend"] = up.fillna(value=False).astype(bool)
    return feat


def detect_new_high(close: pd.Series, horizon: int) -> pd.Series:
    """close 突破过去 horizon 日最高收盘价 => 新高日（严格新高，不含当日）。"""
    prior_max = close.shift(1).rolling(horizon).max()
    return close > prior_max


def max_drawdown_fwd(close: pd.Series, n: int) -> pd.Series:
    """未来 n 日内的最大回撤（相对当日收盘）。"""
    fwd_min = close.shift(-1).rolling(n).min().shift(-(n - 1))
    return 1.0 - fwd_min / close


def fwd_return(close: pd.Series, n: int) -> pd.Series:
    return close.shift(-n) / close - 1.0


def time_to_rebreak(close: pd.Series, event_high: float, n: int) -> pd.Series:
    """未来 n 日内重新站上 event_high 所需的交易日数（1-indexed），未突破为 NaN。"""
    fwd = close.shift(-1).head(n)
    fwd = fwd.reset_index(drop=True)
    idx = fwd.index[fwd > event_high]
    if len(idx) > 0:
        return idx[0] + 1
    return np.nan


def run_event_study(panels: dict[str, pd.DataFrame]) -> EventStudyResult:
    rows = []
    for sym, g in panels.items():
        close = g["close"]
        feat = compute_features(close, UP_MA, TREND_MA)
        for h in HORIZONS:
            nh = detect_new_high(close, h)
            for d in LOOKAHEAD_DAYS:
                mdd = max_drawdown_fwd(close, d)
                fwd20 = fwd_return(close, 20)
                fwd60 = fwd_return(close, 60)
                hit = nh & feat["uptrend"]
                base = feat["uptrend"] & ~nh
                for lbl, mask in [("new_high", hit), ("baseline", base)]:
                    m = mask & nh.notna() & mdd.notna()
                    if m.sum() == 0:
                        continue
                    sub = pd.DataFrame(
                        {
                            "symbol": sym,
                            "horizon": h,
                            "lookahead": d,
                            "group": lbl,
                            "max_drawdown": mdd[m],
                            "fwd20": fwd20[m],
                            "fwd60": fwd60[m],
                            "close": close[m],
                        }
                    )
                    rows.append(sub)
    ev = pd.concat(rows, ignore_index=True)
    ev["close"] = ev["close"].astype(float)

    summary_rows = []
    for (h, d, lbl), grp in ev.groupby(["horizon", "lookahead", "group"]):
        summary_rows.append(
            {
                "horizon": h,
                "lookahead": d,
                "group": lbl,
                "n": len(grp),
                "pullback_2pct": float((grp["max_drawdown"] >= 0.02).mean()),
                "pullback_5pct": float((grp["max_drawdown"] >= 0.05).mean()),
                "avg_max_drawdown": float(grp["max_drawdown"].mean()),
                "median_max_drawdown": float(grp["max_drawdown"].median()),
                "avg_fwd20": float(grp["fwd20"].mean()),
                "win_rate20": float((grp["fwd20"] > 0).mean()),
                "avg_fwd60": float(grp["fwd60"].mean()),
                "win_rate60": float((grp["fwd60"] > 0).mean()),
            }
        )
    summary = pd.DataFrame(summary_rows)

    return EventStudyResult(
        summary=summary.to_dict("records"), tables={"summary": summary}, events=ev
    )


def compare_groups(ev: pd.DataFrame) -> pd.DataFrame:
    """H1 显著性：new_high vs baseline 的回调率与后续收益差异 + z 检验。"""
    out = []
    for (h, d), grp in ev.groupby(["horizon", "lookahead"]):
        nh = grp[grp["group"] == "new_high"]
        bl = grp[grp["group"] == "baseline"]
        if len(nh) < 30 or len(bl) < 30:
            continue
        for col, thresh in [("pullback_2pct", 0.02), ("pullback_5pct", 0.05)]:
            n1, n2 = len(nh), len(bl)
            p1 = float((nh["max_drawdown"] >= thresh).mean())
            p2 = float((bl["max_drawdown"] >= thresh).mean())
            z, pval = proportions_ztest(
                count=[
                    int((nh["max_drawdown"] >= thresh).sum()),
                    int((bl["max_drawdown"] >= thresh).sum()),
                ],
                nobs=[n1, n2],
            )
            out.append(
                {
                    "horizon": h,
                    "lookahead": d,
                    "metric": col,
                    "p_new_high": round(p1, 4),
                    "p_baseline": round(p2, 4),
                    "diff": round(p1 - p2, 4),
                    "z": round(float(z), 3),
                    "p_value": round(float(pval), 4),
                    "significant": bool(pval < 0.05),
                }
            )
    return pd.DataFrame(out)


def by_symbol(ev: pd.DataFrame) -> pd.DataFrame:
    """稳健性：每个标的单独看新高 vs 基线的回调率差异。"""
    out = []
    for sym, grp in ev.groupby("symbol"):
        nh = grp[grp["group"] == "new_high"]
        bl = grp[grp["group"] == "baseline"]
        if len(nh) < 20 or len(bl) < 20:
            continue
        out.append(
            {
                "symbol": sym,
                "n_events": len(nh),
                "p_new_high_2pct": float((nh["max_drawdown"] >= 0.02).mean()),
                "p_baseline_2pct": float((bl["max_drawdown"] >= 0.02).mean()),
                "diff_2pct": float(
                    (nh["max_drawdown"] >= 0.02).mean()
                    - (bl["max_drawdown"] >= 0.02).mean()
                ),
                "avg_fwd20_nh": float(nh["fwd20"].mean()),
                "avg_fwd20_bl": float(bl["fwd20"].mean()),
            }
        )
    return pd.DataFrame(out)


def run_rebreak_study(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """H2：新高事件后，若出现 ≥x% 回调，未来重新创新高的概率与天数。"""
    rows = []
    for h in HORIZONS:
        for d in LOOKAHEAD_DAYS:
            for x in PULLBACK_THRESHOLDS:
                rcount = 0
                rdays = []
                n_events = 0
                for g in panels.values():
                    close = g["close"]
                    nh = detect_new_high(close, h)
                    feat = compute_features(close, UP_MA, TREND_MA)
                    mdd = max_drawdown_fwd(close, d)
                    hit = nh & feat["uptrend"]
                    ev_dates = hit.index[hit]
                    for t in ev_dates:
                        n_events += 1
                        if mdd.get(t, np.nan) < x:
                            continue
                        rcount += 1
                        days = time_to_rebreak(close.loc[t:], close[t], 120)
                        if not np.isnan(days):
                            rdays.append(days)
                rows.append(
                    {
                        "horizon": h,
                        "lookahead": d,
                        "pullback_threshold": x,
                        "n_events": n_events,
                        "n_pullback": rcount,
                        "pullback_rate": rcount / n_events if n_events else np.nan,
                        "rebreak_rate_120d": len(rdays) / rcount if rcount else np.nan,
                        "avg_days_to_rebreak": float(np.mean(rdays))
                        if rdays
                        else np.nan,
                        "median_days_to_rebreak": float(np.median(rdays))
                        if rdays
                        else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def first_pullback_day(
    close: pd.Series, event_high: float, threshold: float, n: int
) -> int:
    """新高后未来 n 日内首个收盘价相对 event_high 回撤 >= threshold 的交易日数（1-indexed），无则 NaN。"""
    fwd = close.shift(-1).head(n).reset_index(drop=True)
    idx = fwd.index[(fwd / event_high - 1.0) <= -threshold]
    if len(idx) > 0:
        return int(idx[0] + 1)
    return np.nan


def _is_valid_day(day: float) -> bool:
    return not np.isnan(day)


def run_strategy(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:  # noqa: C901
    """H3：三种入场策略对比——新高即买 / 回调 -5% 买入（自回调点计）/ 回调后再创新高买入。"""
    results = []
    for h in HORIZONS:
        for d in LOOKAHEAD_DAYS:
            strat_returns: dict[str, list[float]] = {
                "new_high": [],
                "pullback_buy": [],
                "rebreak_buy": [],
            }
            for g in panels.values():
                close = g["close"]
                nh = detect_new_high(close, h)
                feat = compute_features(close, UP_MA, TREND_MA)
                hit = nh & feat["uptrend"] & nh.notna()
                events = close.index[hit]
                for t in events:
                    fwd60 = fwd_return(close, 60).get(t, np.nan)
                    if not np.isnan(fwd60):
                        strat_returns["new_high"].append(float(fwd60))
                    pb = first_pullback_day(close.loc[t:], close[t], 0.05, d)
                    if not np.isnan(pb):
                        t_pb = close.index[close.index.get_loc(t) + int(pb)]
                        fwd_pb = fwd_return(close, 60).get(t_pb, np.nan)
                        if not np.isnan(fwd_pb):
                            strat_returns["pullback_buy"].append(float(fwd_pb))
                    rebreak_days = time_to_rebreak(close.loc[t:], close[t], 120)
                    if not np.isnan(rebreak_days):
                        t_rb = close.index[close.index.get_loc(t) + int(rebreak_days)]
                        fwd_rb = fwd_return(close, 60).get(t_rb, np.nan)
                        if not np.isnan(fwd_rb):
                            strat_returns["rebreak_buy"].append(float(fwd_rb))
            for name, rets in strat_returns.items():
                if rets:
                    r = np.array(rets)
                    results.append(
                        {
                            "horizon": h,
                            "lookahead": d,
                            "strategy": name,
                            "n": len(r),
                            "avg_fwd60": float(r.mean()),
                            "win_rate60": float((r > 0).mean()),
                            "median_fwd60": float(np.median(r)),
                            "std": float(r.std()),
                        }
                    )
    return pd.DataFrame(results)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--end", default="2026-08-03")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    panels = build_panels(args.start, args.end)
    if not panels:
        print("no data", file=sys.stderr)
        sys.exit(1)

    res = run_event_study(panels)
    rebreak = run_rebreak_study(panels)
    strat = run_strategy(panels)
    sig = compare_groups(res.events)
    bysym = by_symbol(res.events)

    run_dir = (
        TEMP_DIR / "research" / f"new_high_pullback_{pd.Timestamp.now():%Y%m%d_%H%M%S}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(res.summary)
    summary_df.to_csv(run_dir / "h1_summary.csv", index=False)
    rebreak.to_csv(run_dir / "h2_rebreak.csv", index=False)
    strat.to_csv(run_dir / "h3_strategy.csv", index=False)
    sig.to_csv(run_dir / "h1_significance.csv", index=False)
    bysym.to_csv(run_dir / "robustness_by_symbol.csv", index=False)

    result = {
        "run_dir": str(run_dir),
        "instruments": list(panels.keys()),
        "date_range": [args.start, args.end],
        "h1_summary": res.summary,
        "h1_significance": sig.to_dict("records"),
        "h2_rebreak": rebreak.to_dict("records"),
        "h3_strategy": strat.to_dict("records"),
        "robustness_by_symbol": bysym.to_dict("records"),
    }
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str)
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, default=str))
    else:
        print(f"run_dir: {run_dir}")
        print("\n=== H1 回调概率（new_high vs baseline，horizon=60 为主） ===")
        s = summary_df[summary_df["horizon"] == 60]
        print(
            s[
                [
                    "lookahead",
                    "group",
                    "n",
                    "pullback_2pct",
                    "pullback_5pct",
                    "avg_max_drawdown",
                    "avg_fwd20",
                    "avg_fwd60",
                ]
            ].to_string(index=False)
        )
        print("\n=== H1 显著性检验（new_high - baseline） ===")
        print(
            sig[
                ["horizon", "lookahead", "metric", "diff", "p_value", "significant"]
            ].to_string(index=False)
        )
        print("\n=== H2 重新创新高（pullback_threshold=0.05） ===")
        r = rebreak[rebreak["pullback_threshold"] == 0.05]
        print(
            r[
                [
                    "horizon",
                    "lookahead",
                    "n_events",
                    "pullback_rate",
                    "rebreak_rate_120d",
                    "avg_days_to_rebreak",
                ]
            ].to_string(index=False)
        )
        print("\n=== H3 策略对比（avg_fwd60） ===")
        print(strat.to_string(index=False))
        print("\n=== 稳健性：分标的 2pct 回调率差异（新高-基线） ===")
        print(
            bysym[
                ["symbol", "n_events", "diff_2pct", "avg_fwd20_nh", "avg_fwd20_bl"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
