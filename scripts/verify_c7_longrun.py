"""C7 Long-Run Validation — 2018-2026, 3 rebalance freqs, 6 strategies, year-by-year + bear-market segments.

Key questions this answers:
  1. Does C7_Adaptive outperform simple 5F_Equal OUTSIDE the 2024H2 bull run?
  2. Does Adaptive provide meaningful drawdown protection in bear markets?
  3. Is the IC blend (AlphaForge) worth the complexity?
  4. Is performance consistent year-over-year or driven by 1-2 periods?

Usage:
    uv run python3 scripts/verify_c7_longrun.py
"""

from __future__ import annotations

import importlib
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("verify_c7_longrun")

# Direct imports to bypass broken __init__ chain
from analysis_v2.factors.cross_section_ops import build_composite

c7_mod = importlib.import_module("analysis_v2.ml.platform.components.strategy.c7")
ALPHA_FACTORS = c7_mod.ALPHA_FACTORS
compute_regime_series = c7_mod.compute_regime_series
build_adaptive_composite_from_panels = c7_mod.build_adaptive_composite_from_panels
build_adaptive_composite_alphaforge = c7_mod.build_adaptive_composite_alphaforge

bt_mod = importlib.import_module(
    "analysis_v2.ml.platform.components.backtest.long_only"
)
run_bt = bt_mod.run_bt

BASE = Path("data_cache")
FACTOR_DIR = BASE / "factors"
MARKET_DIR = BASE / "market_data" / "daily" / "stock_daily"
INDEX_DIR = BASE / "market_data" / "daily" / "index_daily"
OUT_DIR = BASE / "temp" / "research"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FACTOR_NAMES = [
    "corr_c10_amt20",
    "dim_quality",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
]

BASELINE_5F = {
    "corr_c10_amt20": 0.25,
    "dim_quality": 0.25,
    "val_pb_amt_corr": 0.25,
    "xa_qvix500_mom10_amt_corr": 0.25,
}

S4_WEIGHTS = {
    "corr_c10_amt20": 0.40,
    "dim_quality": 0.35,
    "val_pb_amt_corr": 0.35,
    "xa_qvix500_mom10_amt_corr": 0.20,
    "llr_low_corr_amt": 0.05,
}

STRATEGIES = {
    "EW": "等权基准(EW)",
    "5F_Equal": "5因子等权",
    "S4": "S4多因子",
    "C7_Adaptive": "C7自适应(逐日regime)",
    "C7_Adaptive_IC": "C7自适应+IC动态权重(70%)",
    "C7_Adaptive_IC_50": "C7自适应+IC动态权重(50%)",
}

FULL_START, FULL_END = "2018-01-01", "2026-06-30"

PERIODS = [
    ("全样本(2018-2026)", FULL_START, FULL_END),
    ("2018 熊市", "2018-01-02", "2018-12-28"),
    ("2019 反弹", "2019-01-02", "2019-12-31"),
    ("2020 疫情+反弹", "2020-01-02", "2020-12-31"),
    ("2021 震荡分化", "2021-01-04", "2021-12-31"),
    ("2022 大跌", "2022-01-04", "2022-12-30"),
    ("2023 震荡", "2023-01-03", "2023-12-29"),
    ("2024H1 震荡", "2024-01-02", "2024-06-28"),
    ("2024H2 牛市启动", "2024-07-01", "2024-12-31"),
    ("2025 震荡分化", "2025-01-02", "2025-12-31"),
    ("2026H1 下跌", "2026-01-05", "2026-06-30"),
]

BEAR_SEGMENTS = [
    ("2018 熊市(2018-01~2018-12)", "2018-01-02", "2018-12-28"),
    ("2022 大跌(2022-01~2022-12)", "2022-01-04", "2022-12-30"),
    ("2024H1 震荡回撤(2024-01~2024-06)", "2024-01-02", "2024-06-28"),
    ("2026H1 下跌(2026-01~2026-06)", "2026-01-05", "2026-06-30"),
]

REBALANCE_FREQS = ["5d", "10d", "20d"]

# ── Data Loading ─────────────────────────────────────────────────────────


def load_close_panel(start: str, end: str) -> pd.DataFrame:
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    records = []
    for d in sorted(MARKET_DIR.iterdir()):
        if not d.is_dir():
            continue
        try:
            dt = pd.to_datetime(d.name.replace("date=", ""))
        except Exception:
            continue
        if dt < s_dt or dt > e_dt:
            continue
        parq = next(d.glob("*.parquet"), None)
        if parq is None:
            continue
        try:
            df = pd.read_parquet(parq, columns=["symbol", "close"])
            df["date"] = dt
            records.append(
                df[["date", "symbol", "close"]].drop_duplicates(subset=["symbol"])
            )
        except Exception:
            continue
    if not records:
        return pd.DataFrame()
    panel = pd.concat(records, ignore_index=True).pivot(
        index="date", columns="symbol", values="close"
    )
    panel.index = pd.to_datetime(panel.index)
    panel = panel.sort_index().ffill()
    panel = panel.dropna(how="all", axis=1)
    logger.info(
        "Close panel: %d dates x %d stocks (%s to %s)",
        len(panel),
        panel.shape[1],
        panel.index[0].date(),
        panel.index[-1].date(),
    )
    return panel


def load_index_close(index_symbol: str = "000300.SH") -> pd.Series:
    records = []
    for d in sorted(INDEX_DIR.iterdir()):
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.parquet")):
            try:
                df = pd.read_parquet(fp, columns=["index_code", "close"])
                row = df[df["index_code"] == index_symbol]
                if not row.empty:
                    dt = pd.to_datetime(d.name.replace("date=", ""))
                    records.append({"date": dt, "close": float(row["close"].iloc[0])})
                break
            except Exception:
                continue
    if not records:
        return pd.Series(dtype=float)
    s = pd.DataFrame(records).sort_values("date").set_index("date")["close"]
    logger.info(
        "Index %s: %d records (%s to %s)",
        index_symbol,
        len(s),
        s.index[0].date(),
        s.index[-1].date(),
    )
    return s


def load_factors(needed: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    factor_set = set(needed)
    date_dirs = []
    for yr in range(s_dt.year, e_dt.year + 1):
        yr_dir = FACTOR_DIR / str(yr)
        if not yr_dir.is_dir():
            continue
        for d in sorted(yr_dir.iterdir()):
            if not d.is_dir():
                continue
            try:
                dt = pd.to_datetime(d.name)
                if s_dt <= dt <= e_dt:
                    date_dirs.append(d)
            except Exception:
                continue
    logger.info(
        "Scanning %d date dirs for %d factors...", len(date_dirs), len(factor_set)
    )
    rows = []
    for dd in date_dirs:
        dt = pd.to_datetime(dd.name)
        for fp in sorted(dd.glob("factors_strategy_a*.parquet")):
            try:
                import pyarrow.parquet as pq

                schema = pq.read_schema(fp)
            except Exception:
                continue
            avail = factor_set & set(schema.names)
            if not avail:
                continue
            cols = ["symbol", *list(avail)]
            try:
                df = pd.read_parquet(fp, columns=cols)
            except Exception:
                continue
            df["symbol"] = df["symbol"].astype(str).str.upper()
            for fname in avail:
                col = df[["symbol", fname]].dropna()
                for _, r in col.iterrows():
                    rows.append(
                        {
                            "date": dt,
                            "symbol": r["symbol"],
                            "factor": fname,
                            "value": r[fname],
                        }
                    )
    if not rows:
        return {}
    all_df = pd.DataFrame(rows)
    panels = {}
    for fname in needed:
        sub = all_df[all_df["factor"] == fname]
        if sub.empty:
            continue
        p = sub.pivot(index="date", columns="symbol", values="value").sort_index()
        p.index = pd.to_datetime(p.index)
        panels[fname] = p
    logger.info(
        "Loaded %d/%d factors: %s", len(panels), len(needed), list(panels.keys())
    )
    return panels


def compute_returns(close: pd.DataFrame) -> pd.DataFrame:
    ret = close.pct_change().shift(-1)
    return ret.iloc[:-1]


# ── Strategy Builders ───────────────────────────────────────────────────


def build_ew_score(panel: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(0.5, index=panel.index, columns=panel.columns)


def build_5f_equal_composite(factor_panels: dict, close: pd.DataFrame) -> pd.DataFrame:
    avail = {k: v for k, v in factor_panels.items() if k in BASELINE_5F}
    if not avail:
        return pd.DataFrame()
    weights = {k: 1.0 / len(avail) for k in avail}
    return build_composite(avail, weights, close)


def build_s4_composite(factor_panels: dict, close: pd.DataFrame) -> pd.DataFrame:
    avail = {k: v for k, v in factor_panels.items() if k in S4_WEIGHTS}
    if not avail:
        return pd.DataFrame()
    total = sum(S4_WEIGHTS[k] for k in avail)
    weights = {k: S4_WEIGHTS[k] / total for k in avail}
    return build_composite(avail, weights, close)


def build_c7_adaptive_composite(regime_series, factor_panels, close):
    c7_factors = {
        k: v
        for k, v in factor_panels.items()
        if k in ALPHA_FACTORS and k != "c7_reversal"
    }
    if len(c7_factors) < 3:
        return pd.DataFrame()
    return build_adaptive_composite_from_panels(
        regime_series=regime_series, factor_panels=c7_factors, close_panel=close
    )


def build_c7_ic_composite(regime_series, factor_panels, returns, close, ic_blend=0.70):
    c7_factors = {
        k: v
        for k, v in factor_panels.items()
        if k in ALPHA_FACTORS and k != "c7_reversal"
    }
    if len(c7_factors) < 3:
        return pd.DataFrame()
    return build_adaptive_composite_alphaforge(
        regime_series=regime_series,
        factor_panels=c7_factors,
        returns_panel=returns,
        close_panel=close,
        ic_blend_ratio=ic_blend,
    )


# ── Main Comparison ─────────────────────────────────────────────────────


def main():
    t0 = time.time()

    logger.info("=" * 60)
    logger.info("Loading data (full range 2017-01 → 2026-07)...")
    close = load_close_panel("2017-01-01", FULL_END)
    index_close = load_index_close()
    logger.info("Loading factors: %s", FACTOR_NAMES)
    factor_panels = load_factors(FACTOR_NAMES, FULL_START, FULL_END)
    returns = compute_returns(close)
    logger.info("Data loading complete in %.1fs", time.time() - t0)

    all_results = {}

    for plabel, pstart, pend in PERIODS:
        logger.info("\n%s", "=" * 60)
        logger.info("Period: %s (%s → %s)", plabel, pstart, pend)

        c_slice = close.loc[pstart:pend].copy()
        c_slice = c_slice.dropna(how="all", axis=1).dropna(how="all", axis=0)
        if c_slice.empty or len(c_slice) < 5:
            logger.warning("  No close data for %s, skipping", plabel)
            continue

        r_slice = (
            returns.loc[c_slice.index[0] : c_slice.index[-1]]
            if not returns.empty
            else pd.DataFrame()
        )
        regime_dates = c_slice.index
        rs = compute_regime_series(index_close, regime_dates)
        regime_counts = rs.value_counts()
        logger.info("  Regime: %s", {k: int(v) for k, v in regime_counts.items()})

        c7_adaptive = build_c7_adaptive_composite(rs, factor_panels, c_slice)
        c7_adaptive_ic = build_c7_ic_composite(
            rs, factor_panels, r_slice, c_slice, 0.70
        )
        c7_adaptive_ic_50 = build_c7_ic_composite(
            rs, factor_panels, r_slice, c_slice, 0.50
        )

        for rfreq in REBALANCE_FREQS:
            logger.info("  Rebalance: %s", rfreq)

            ew_score = build_ew_score(c_slice)
            all_results[(plabel, rfreq, "EW")] = run_bt(
                c_slice, ew_score, top_k=30, rebalance=rfreq, cost_bp=0.8
            )

            f5 = build_5f_equal_composite(factor_panels, c_slice)
            if not f5.empty:
                all_results[(plabel, rfreq, "5F_Equal")] = run_bt(
                    c_slice, f5, top_k=30, rebalance=rfreq, cost_bp=0.8
                )

            s4 = build_s4_composite(factor_panels, c_slice)
            if not s4.empty:
                all_results[(plabel, rfreq, "S4")] = run_bt(
                    c_slice, s4, top_k=30, rebalance=rfreq, cost_bp=0.8
                )

            if not c7_adaptive.empty:
                all_results[(plabel, rfreq, "C7_Adaptive")] = run_bt(
                    c_slice, c7_adaptive, top_k=30, rebalance=rfreq, cost_bp=0.8
                )

            if not c7_adaptive_ic.empty:
                all_results[(plabel, rfreq, "C7_Adaptive_IC")] = run_bt(
                    c_slice, c7_adaptive_ic, top_k=30, rebalance=rfreq, cost_bp=0.8
                )

            if not c7_adaptive_ic_50.empty:
                all_results[(plabel, rfreq, "C7_Adaptive_IC_50")] = run_bt(
                    c_slice, c7_adaptive_ic_50, top_k=30, rebalance=rfreq, cost_bp=0.8
                )

    generate_report(all_results, index_close)
    elapsed = time.time() - t0
    logger.info("\nLong-run validation complete in %.1fs", elapsed)


# ── Report Generation ───────────────────────────────────────────────────


def _fmt_pct(v):
    if v is None:
        return "N/A"
    return f"{v * 100:+.2f}%"


def _fmt_val(v, dec=2):
    if v is None:
        return "N/A"
    return f"{v:.{dec}f}"


def generate_report(results, index_close=None):
    report_path = OUT_DIR / "C7_longrun_validation_report.md"
    strategies_seen = sorted(set(k[2] for k in results))

    lines = []
    lines.append("# C7 Long-Run Validation Report (2018-2026)")
    lines.append("")
    lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append(
        f"Backtest: top-k=30, cost_bp=0.8, rebalance frequencies: {', '.join(REBALANCE_FREQS)}"
    )
    lines.append("")
    lines.append("## Strategy List")
    lines.append("")
    lines.append("| Strategy | Description |")
    lines.append("|----------|-------------|")
    for sname in strategies_seen:
        desc = STRATEGIES.get(sname, "")
        lines.append(f"| {sname} | {desc} |")
    lines.append("")

    lines.append("## Periods Analyzed")
    lines.append("")
    lines.append("| Period | Date Range | Note |")
    lines.append("|--------|------------|------|")
    period_notes = {
        "全样本(2018-2026)": "完整 8.5 年验证",
        "2018 熊市": "全年单边下跌",
        "2019 反弹": "大幅反弹年",
        "2020 疫情+反弹": "疫情冲击+V型反转",
        "2021 震荡分化": "结构市",
        "2022 大跌": "全年深度回撤",
        "2023 震荡": "弱震荡市",
        "2024H1 震荡": "震荡筑底",
        "2024H2 牛市启动": "快速拉升",
        "2025 震荡分化": "震荡分化",
        "2026H1 下跌": "近期下跌",
    }
    for plabel, pstart, pend in PERIODS:
        note = period_notes.get(plabel, "")
        lines.append(f"| {plabel} | {pstart} → {pend} | {note} |")
    lines.append("")

    # 1. Full sample
    lines.append("## 1. 全样本总览 (20d 换仓)")
    lines.append("")
    lines.append(
        "| Strategy | Ann. Return | Sharpe | Max DD | Calmar | Win Rate | Turnover |"
    )
    lines.append(
        "|----------|-----------|--------|--------|--------|----------|----------|"
    )
    for sname in strategies_seen:
        bt = results.get(("全样本(2018-2026)", "20d", sname))
        if bt:
            lines.append(
                f"| {STRATEGIES.get(sname, sname)} | {_fmt_pct(bt.annual_return)} | {_fmt_val(bt.sharpe_ratio)} | {_fmt_pct(bt.max_drawdown)} | {_fmt_val(bt.calmar_ratio)} | {_fmt_val(bt.win_rate, 3)} | {_fmt_val(bt.avg_turnover, 3)} |"
            )
    lines.append("")

    for rfreq in ["5d", "10d"]:
        lines.append(f"## 1.{'5d' if rfreq == '5d' else '10d'}. 全样本 ({rfreq} 换仓)")
        lines.append("")
        lines.append("| Strategy | Ann. Return | Sharpe | Max DD | Calmar |")
        lines.append("|----------|-----------|--------|--------|--------|")
        for sname in strategies_seen:
            bt = results.get(("全样本(2018-2026)", rfreq, sname))
            if bt:
                lines.append(
                    f"| {STRATEGIES.get(sname, sname)} | {_fmt_pct(bt.annual_return)} | {_fmt_val(bt.sharpe_ratio)} | {_fmt_pct(bt.max_drawdown)} | {_fmt_val(bt.calmar_ratio)} |"
                )
        lines.append("")

    # 2. Year-by-year Sharpe
    yearly_periods = [
        p
        for p in PERIODS
        if p[0]
        not in ("全样本(2018-2026)", "2024H1 震荡", "2024H2 牛市启动", "2026H1 下跌")
    ]
    lines.append("## 2. 逐年 Sharpe (20d 换仓)")
    lines.append("")
    hdr = "| Strategy |"
    for p in yearly_periods:
        hdr += f" {p[0]:>10s} |"
    hdr += " Mean | Std | Min/Max |"
    lines.append(hdr)
    lines.append(
        "|"
         "----------|"
        + "|".join(":" * 12 for _ in yearly_periods)
        + "|:---:|:---:|:---:|"
    )
    for sname in strategies_seen:
        vals = [results.get((p[0], "20d", sname)) for p in yearly_periods]
        vs = [bt.sharpe_ratio for bt in vals if bt]
        mean_s = np.mean(vs) if vs else None
        std_s = np.std(vs) if vs else None
        min_s = min(vs) if vs else None
        max_s = max(vs) if vs else None
        row = f"| {STRATEGIES.get(sname, sname):<15s} |"
        for bt in vals:
            row += f" {_fmt_val(bt.sharpe_ratio if bt else None):>10s} |"
        row += f" {_fmt_val(mean_s):>5s} | {_fmt_val(std_s):>5s} | {_fmt_val(min_s)}/{_fmt_val(max_s):>5s} |"
        lines.append(row)
    lines.append("")

    # 3. Bear market analysis
    lines.append("## 3. 熊市/下跌段回撤保护分析 (20d 换仓)")
    lines.append("")
    lines.append(
        "| Strategy | 2018熊市 | 2022大跌 | 2024H1震荡 | 2026H1下跌 | 熊市平均 |"
    )
    lines.append(
        "|----------|----------|----------|------------|------------|----------|"
    )
    for sname in strategies_seen:
        vals = [results.get((label, "20d", sname)) for label, _, _ in BEAR_SEGMENTS]
        vs = [bt.annual_return for bt in vals if bt]
        mean_v = np.mean(vs) if vs else None
        row = f"| {STRATEGIES.get(sname, sname):<15s} |"
        for bt in vals:
            row += f" {_fmt_pct(bt.annual_return if bt else None):>10s} |"
        row += f" {_fmt_pct(mean_v):>10s} |"
        lines.append(row)
    lines.append("")

    lines.append("### 熊市最大回撤 (20d 换仓)")
    lines.append("")
    lines.append("| Strategy | 2018熊市 | 2022大跌 | 2024H1震荡 | 2026H1下跌 |")
    lines.append("|----------|----------|----------|------------|------------|")
    for sname in strategies_seen:
        row = f"| {STRATEGIES.get(sname, sname):<15s} |"
        for label, _, _ in BEAR_SEGMENTS:
            bt = results.get((label, "20d", sname))
            row += f" {_fmt_pct(bt.max_drawdown if bt else None):>10s} |"
        lines.append(row)
    lines.append("")

    # 4. Regime distribution
    lines.append("## 4. 全样本 Regime 分布")
    lines.append("")
    lines.append("| Period | QUIET_NORMAL | QUIET_UP | HIGH_VOL | BEAR |")
    lines.append("|--------|-------------|----------|----------|------|")
    for plabel, pstart, pend in PERIODS:
        regime_dates = pd.bdate_range(pstart, pend)
        regime_dates = regime_dates[regime_dates <= pd.to_datetime(FULL_END)]
        if index_close is None or len(regime_dates) == 0:
            continue
        rs = compute_regime_series(index_close, regime_dates)
        rd = {k: int(v) for k, v in rs.value_counts().items()}
        lines.append(
            f"| {plabel:<30s} | {rd.get('QUIET_NORMAL', 0):>5d} | {rd.get('QUIET_UP', 0):>5d} | {rd.get('HIGH_VOL', 0):>5d} | {rd.get('BEAR', 0):>5d} |"
        )
    lines.append("")

    # 5. Year-by-year per rebalance
    for rfreq in REBALANCE_FREQS:
        lines.append(f"## 5. 逐年明细 — {rfreq} 换仓")
        lines.append("")

        for mlabel, mkey, mfmt_fn in [
            ("Annual Return", "annual_return", _fmt_pct),
            ("Sharpe Ratio", "sharpe_ratio", _fmt_val),
            ("Max Drawdown", "max_drawdown", _fmt_pct),
            ("Calmar Ratio", "calmar_ratio", _fmt_val),
        ]:
            lines.append(f"### {mlabel}")
            lines.append("")
            yearly_ps = [p for p in PERIODS if p[0] != "全样本(2018-2026)"]
            hdr = f"| {'Strategy':>20s} |"
            for p in yearly_ps:
                hdr += f" {p[0]:>12s} |"
            lines.append(hdr)
            lines.append(
                "|" + "-" * 22 + "|" + "|".join("-" * 14 for _ in yearly_ps) + "|"
            )
            for sname in strategies_seen:
                row = f"| {STRATEGIES.get(sname, sname):>20s} |"
                for p in yearly_ps:
                    bt = results.get((p[0], rfreq, sname))
                    row += f" {mfmt_fn(getattr(bt, mkey, None) if bt else None):>12s} |"
                lines.append(row)
            lines.append("")

    # 6. IC blend
    lines.append("## 6. AlphaForge IC Blend 对比 (20d 换仓)")
    lines.append("")
    lines.append("| Period | C7_Adaptive | IC(70%) | IC(50%) | Best |")
    lines.append("|--------|-------------|---------|---------|------|")
    for plabel, _, _ in PERIODS:
        bt0 = results.get((plabel, "20d", "C7_Adaptive"))
        bt7 = results.get((plabel, "20d", "C7_Adaptive_IC"))
        bt5 = results.get((plabel, "20d", "C7_Adaptive_IC_50"))
        candidates = [
            (b, l)
            for b, l in [(bt0, "C7"), (bt7, "IC70"), (bt5, "IC50")]
            if b is not None
        ]
        best = (
            max(candidates, key=lambda x: x[0].sharpe_ratio)[1] if candidates else "—"
        )
        lines.append(
            f"| {plabel:<30s} | {_fmt_val(bt0.sharpe_ratio if bt0 else None):>8s} | {_fmt_val(bt7.sharpe_ratio if bt7 else None):>8s} | {_fmt_val(bt5.sharpe_ratio if bt5 else None):>8s} | {best:<5s} |"
        )
    lines.append("")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Report saved: %s", report_path.resolve())


if __name__ == "__main__":
    main()
