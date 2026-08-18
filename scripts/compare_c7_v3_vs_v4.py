"""C7 v3 vs v4 comparison — long-run 2018-2026, 20d rebalance.

v4 changes:
  1. detect_regime_v2: MA60 slope + ER 0.3 + HIGH_VOL_BULL/BEAR split
  2. ALPHA_FAMILIES_V4: removed 3 redundant factors (ρ>0.90), added
     gs_rolling_volatility (pure low-vol) + dividend_yield_ratio (defensive)
  3. REGIME_WEIGHT_PRIORS_V4: 5-state weight templates

Usage:
    uv run python3 scripts/compare_c7_v3_vs_v4.py
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("compare_c7_v3_vs_v4")

from analysis_v2.factors.cross_section_ops import safe_rank

# ═════════════════════════════════════════════════════════════════════════
#  Self-contained backtester (avoids broken import chain)
# ═════════════════════════════════════════════════════════════════════════


@dataclass
class BTResult:
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    avg_turnover: float = 0.0
    avg_names: float = 0.0
    total_trades: int = 0
    n_days: int = 0
    total_cost: float = 0.0


def run_bt(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    *,
    top_k: int = 30,
    rebalance: str = "5d",
    cost_bp: float = 0.8,
    min_stocks: int = 10,
) -> BTResult:
    """Minimal top-K equal-weight backtester — T+1 execution, turnover cost."""
    common_symbols = sorted(set(close.columns) & set(factor.columns))
    common_dates = sorted(set(close.index) & set(factor.index))
    close = close.loc[common_dates, common_symbols].sort_index()
    factor = factor.loc[common_dates, common_symbols].sort_index()

    rebalance_map = {"5d": 5, "10d": 10, "20d": 20}
    rb_days = rebalance_map.get(rebalance, 5)
    rebalance_mask = np.zeros(len(close), dtype=bool)
    rebalance_mask[::rb_days] = True

    daily_ret = close.pct_change()
    weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    prev_weights = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    for i, dt in enumerate(close.index):
        if rebalance_mask[i]:
            f = factor.loc[dt]
            top = f.nlargest(top_k).index
            w = pd.Series(0.0, index=close.columns)
            valid = [s for s in top if s in close.columns]
            if len(valid) >= min_stocks:
                w[valid] = 1.0 / len(valid)
            weights.loc[dt] = w
        else:
            weights.loc[dt] = (
                weights.loc[close.index[i - 1]] if i > 0 else weights.loc[dt]
            )
        prev_weights.loc[dt] = (
            weights.loc[close.index[i - 1]] if i > 0 else weights.loc[dt]
        )

    exec_weights = weights.shift(1).fillna(0.0)
    turnover = exec_weights.diff().abs().sum(axis=1)
    cost = turnover * cost_bp * 0.0001
    gross = (exec_weights * daily_ret).sum(axis=1)
    net = gross - cost
    equity = (1 + net).cumprod()

    n_days = len(net.dropna())
    total_ret = float(equity.iloc[-1] - 1) if n_days > 0 else 0.0
    ann_ret = float((1 + total_ret) ** (252 / n_days) - 1) if n_days > 0 else 0.0
    ann_vol = float(net.dropna().std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    mdd = float((equity / equity.cummax() - 1).min())
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0.0
    win_rate = float((net.dropna() > 0).mean())
    avg_turn = float(turnover[rebalance_mask].mean()) if rebalance_mask.any() else 0.0
    avg_n = float((weights > 0).sum(axis=1).mean())

    return BTResult(
        total_return=total_ret,
        annual_return=ann_ret,
        sharpe_ratio=sharpe,
        max_drawdown=mdd,
        calmar_ratio=calmar,
        win_rate=win_rate,
        avg_turnover=avg_turn,
        avg_names=avg_n,
        total_trades=n_days,
        n_days=n_days,
        total_cost=float(cost.sum()),
    )


# ═════════════════════════════════════════════════════════════════════════
#  Regime Detection (copied from c7.py to avoid import chain)
# ═════════════════════════════════════════════════════════════════════════

ALPHA_FAMILIES_V3 = {
    "low_vol": {"factor": "corr_c10_amt20", "direction": 1},
    "quality": {"factor": "dim_quality", "direction": 1},
    "value": {"factor": "val_pb_amt_corr", "direction": 1},
    "momentum": {"factor": "xa_qvix500_mom10_amt_corr", "direction": 1},
    "reversal": {"factor": "c7_reversal", "direction": -1},
}

ALPHA_FAMILIES_V4 = {
    "momentum": {"factor": "xa_qvix500_mom10_amt_corr", "direction": 1},
    "quality": {"factor": "dim_quality", "direction": 1},
    "low_vol": {"factor": "gs_rolling_volatility", "direction": -1},
    "defensive_value": {"factor": "dividend_yield_ratio", "direction": 1},
    "reversal": {"factor": "c7_reversal", "direction": -1},
}

REGIME_PRIORS_V3 = {
    "QUIET_UP": {
        "momentum": 0.30,
        "value": 0.25,
        "low_vol": 0.20,
        "quality": 0.15,
        "reversal": 0.10,
    },
    "QUIET_NORMAL": {
        "low_vol": 0.20,
        "quality": 0.20,
        "value": 0.20,
        "momentum": 0.20,
        "reversal": 0.20,
    },
    "HIGH_VOL": {
        "quality": 0.30,
        "low_vol": 0.30,
        "value": 0.20,
        "reversal": 0.10,
        "momentum": 0.10,
    },
    "BEAR": {
        "quality": 0.35,
        "low_vol": 0.35,
        "reversal": 0.15,
        "value": 0.10,
        "momentum": 0.05,
    },
}

REGIME_PRIORS_V4 = {
    "QUIET_UP": {
        "momentum": 0.35,
        "quality": 0.20,
        "low_vol": 0.10,
        "defensive_value": 0.15,
        "reversal": 0.20,
    },
    "QUIET_NORMAL": {
        "momentum": 0.20,
        "quality": 0.20,
        "low_vol": 0.20,
        "defensive_value": 0.20,
        "reversal": 0.20,
    },
    "HIGH_VOL": {
        "momentum": 0.15,
        "quality": 0.25,
        "low_vol": 0.25,
        "defensive_value": 0.20,
        "reversal": 0.15,
    },
    "BEAR": {
        "momentum": 0.05,
        "quality": 0.25,
        "low_vol": 0.35,
        "defensive_value": 0.25,
        "reversal": 0.10,
    },
}

V3_FACTOR_NAMES = [
    "corr_c10_amt20",
    "dim_quality",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "llr_low_corr_amt",
]
V4_FACTOR_NAMES = [
    "xa_qvix500_mom10_amt_corr",
    "dim_quality",
    "gs_rolling_volatility",
    "dividend_yield_ratio",
]


def compute_efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    direction = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window).sum()
    return direction / path.replace(0, np.nan)


def detect_regime_v1(index_close: pd.Series) -> str:
    if len(index_close) < 65:
        return "QUIET_NORMAL"
    log_ret = np.log(index_close / index_close.shift(1))
    rolling_vol = log_ret.rolling(60).std()
    vol_ref = rolling_vol.dropna()
    if len(vol_ref) < 2:
        return "QUIET_NORMAL"
    current_vol = vol_ref.iloc[-1]
    vol_pct = (vol_ref < current_vol).mean() * 100
    is_high_vol = vol_pct > 80.0
    er = compute_efficiency_ratio(index_close, 20)
    current_er = er.iloc[-1] if not er.empty else 0.0
    if current_er > 0.5:
        recent_ret = index_close.iloc[-1] / index_close.iloc[-21] - 1
        trend = "DOWN" if recent_ret < 0 else "UP"
    else:
        trend = "NORMAL"
    if is_high_vol:
        return "HIGH_VOL"
    if trend == "DOWN":
        return "BEAR"
    if trend == "UP":
        return "QUIET_UP"
    return "QUIET_NORMAL"


def detect_regime_v2(index_close: pd.Series) -> str:
    """Fixed regime detection — MA60 slope + ER 0.3 + HIGH_VOL direction split."""
    if len(index_close) < 60:
        return "QUIET_NORMAL"
    log_ret = np.log(index_close / index_close.shift(1))
    rolling_vol = log_ret.rolling(60).std()
    vol_ref = rolling_vol.dropna()
    current_vol = vol_ref.iloc[-1] if len(vol_ref) > 0 else 0
    vol_pct = (vol_ref < current_vol).mean() * 100 if len(vol_ref) > 0 else 50
    is_high_vol = vol_pct > 80.0

    ma60 = index_close.rolling(60).mean()
    ma60_slope_20d = (
        (ma60.iloc[-1] / ma60.iloc[-21] - 1) * 100 if len(ma60) >= 21 else 0
    )
    ma60_slope_60d = (
        (ma60.iloc[-1] / ma60.iloc[-61] - 1) * 100 if len(ma60) >= 61 else 0
    )

    er = compute_efficiency_ratio(index_close, 20)
    current_er = er.iloc[-1] if not er.empty else 0.0
    recent_ret_20d = (
        float(index_close.iloc[-1] / index_close.iloc[-21] - 1)
        if len(index_close) >= 21
        else 0.0
    )

    is_ma60_decline = ma60_slope_20d < -0.5
    is_ma60_trend_decline = ma60_slope_60d < -3.0
    is_er_bear = current_er > 0.3 and recent_ret_20d < 0
    is_sustained_bear = is_ma60_decline and recent_ret_20d < 0

    is_ma60_rise = ma60_slope_20d > 0.5
    is_er_bull = current_er > 0.3 and recent_ret_20d > 0

    is_bear = is_sustained_bear or is_er_bear or is_ma60_trend_decline
    is_bull = (is_er_bull or is_ma60_rise) and not is_bear

    if is_high_vol:
        return "HIGH_VOL_BULL" if is_bull else "HIGH_VOL_BEAR"
    if is_bear:
        return "BEAR"
    if is_bull:
        return "QUIET_UP"
    return "QUIET_NORMAL"


def compute_regime_series(
    detect_fn, index_close: pd.Series, dates: pd.Index
) -> pd.Series:
    regimes = {}
    for dt in sorted(dates):
        hist = index_close[index_close.index < dt].dropna()
        regimes[dt] = detect_fn(hist) if len(hist) >= 60 else "QUIET_NORMAL"
    return pd.Series(regimes, name="regime")


def compute_reversal(close: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    return close.pct_change(window).shift(1) * -1


# ═════════════════════════════════════════════════════════════════════════
#  Adaptive composite builders (simplified, no family abstraction)
# ═════════════════════════════════════════════════════════════════════════


def build_adaptive_composite_generic(
    regime_series: pd.Series,
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    weight_templates: dict[str, dict[str, float]],
    families: dict[str, dict],
    reversal_panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    panels = dict(factor_panels)
    rev_name = families["reversal"]["factor"]
    if reversal_panel is not None:
        panels[rev_name] = reversal_panel
    elif "c7_reversal" not in panels:
        panels[rev_name] = compute_reversal(close_panel)

    ranked = {fn: safe_rank(fp) for fn, fp in panels.items()}

    dates_by_regime = {}
    for dt, regime in regime_series.items():
        lk = "HIGH_VOL" if regime.startswith("HIGH_VOL") else regime
        dates_by_regime.setdefault(lk, []).append(dt)

    composite = pd.DataFrame(0.5, index=close_panel.index, columns=close_panel.columns)
    for regime, regime_dates in dates_by_regime.items():
        idx = composite.index.intersection(pd.DatetimeIndex(sorted(regime_dates)))
        if len(idx) == 0:
            continue
        fw = weight_templates.get(regime, weight_templates["QUIET_NORMAL"])
        factor_weights = {}
        for fam, w in fw.items():
            if fam in families:
                factor_weights[families[fam]["factor"]] = w
        rc = pd.DataFrame(0.5, index=idx, columns=composite.columns)
        for fname, fw in factor_weights.items():
            if fname not in ranked:
                continue
            rk = ranked[fname].reindex(index=idx, columns=composite.columns)
            rc += (rk.fillna(0.5) - 0.5) * fw
        composite.loc[idx] = rc.values
    return composite.sort_index()


# ═════════════════════════════════════════════════════════════════════════
#  Data loading
# ═════════════════════════════════════════════════════════════════════════

BASE = Path("data_cache")
MARKET_DIR = BASE / "market_data" / "daily" / "stock_daily"
INDEX_DIR = BASE / "market_data" / "daily" / "index_daily"
FACTOR_DIR = BASE / "factors"
OUT_DIR = BASE / "temp" / "research"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
    logger.info("Close: %d dates x %d stocks", len(panel), panel.shape[1])
    return panel


def load_index_close(sym: str = "000300.SH") -> pd.Series:
    records = []
    for d in sorted(INDEX_DIR.iterdir()):
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("*.parquet")):
            try:
                df = pd.read_parquet(fp, columns=["index_code", "close"])
                row = df[df["index_code"] == sym]
                if not row.empty:
                    records.append(
                        {
                            "date": pd.to_datetime(d.name.replace("date=", "")),
                            "close": float(row["close"].iloc[0]),
                        }
                    )
                break
            except Exception:
                continue
    if not records:
        return pd.Series(dtype=float)
    s = pd.DataFrame(records).sort_values("date").set_index("date")["close"]
    logger.info("Index %s: %d records", sym, len(s))
    return s


def load_factors(names: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    panels = {}
    for name in names:
        try:
            p = cache.get(name, start, end)
            if p is not None and not p.empty:
                panels[name] = p
        except Exception:
            pass
    missing = [n for n in names if n not in panels]
    logger.info("Loaded %d/%d factors via FactorCache", len(panels), len(names))
    for n in missing:
        logger.warning("  MISSING: %s", n)
    return panels


# ═════════════════════════════════════════════════════════════════════════
#  Periods
# ═════════════════════════════════════════════════════════════════════════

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
    ("2018 熊市", "2018-01-02", "2018-12-28"),
    ("2022 大跌", "2022-01-04", "2022-12-30"),
    ("2024H1 震荡", "2024-01-02", "2024-06-28"),
    ("2026H1 下跌", "2026-01-05", "2026-06-30"),
]


# ═════════════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════════════


def main():
    t0 = time.time()

    logger.info("Loading data...")
    close = load_close_panel("2017-01-01", FULL_END)
    index_close = load_index_close()

    logger.info("Loading V3 factors: %s", V3_FACTOR_NAMES)
    v3_panels = load_factors(V3_FACTOR_NAMES, FULL_START, FULL_END)

    logger.info("Loading V4 factors: %s", V4_FACTOR_NAMES)
    v4_panels = load_factors(V4_FACTOR_NAMES, FULL_START, FULL_END)

    logger.info("Data loaded in %.1fs", time.time() - t0)

    results = {}

    for plabel, pstart, pend in PERIODS:
        logger.info("\n%s (%s → %s)", plabel, pstart, pend)
        c = close.loc[pstart:pend].copy()
        c = c.dropna(how="all", axis=1).dropna(how="all", axis=0)
        if c.empty or len(c) < 5:
            continue

        # EW
        ew = pd.DataFrame(0.5, index=c.index, columns=c.columns)
        results[(plabel, "20d", "EW_基准")] = run_bt(
            c, ew, top_k=30, rebalance="20d", cost_bp=0.8
        )

        # V3: detect_regime_v1 + REGIME_PRIORS_V3 + V3 factors
        rs = compute_regime_series(detect_regime_v1, index_close, c.index)
        v3_c7_f = {
            k: v
            for k, v in v3_panels.items()
            if k in [x["factor"] for x in ALPHA_FAMILIES_V3.values()]
        }
        if len(v3_c7_f) >= 3:
            score = build_adaptive_composite_generic(
                rs, v3_c7_f, c, REGIME_PRIORS_V3, ALPHA_FAMILIES_V3
            )
            if not score.empty:
                results[(plabel, "20d", "V3_C7_v1")] = run_bt(
                    c, score, top_k=30, rebalance="20d", cost_bp=0.8
                )

        # V4: detect_regime_v2 + REGIME_PRIORS_V4 + V4 factors
        rs2 = compute_regime_series(detect_regime_v2, index_close, c.index)
        v4_c7_f = {
            k: v
            for k, v in v4_panels.items()
            if k in [x["factor"] for x in ALPHA_FAMILIES_V4.values()]
        }
        if len(v4_c7_f) >= 3:
            score2 = build_adaptive_composite_generic(
                rs2, v4_c7_f, c, REGIME_PRIORS_V4, ALPHA_FAMILIES_V4
            )
            if not score2.empty:
                results[(plabel, "20d", "V4_C7_v2")] = run_bt(
                    c, score2, top_k=30, rebalance="20d", cost_bp=0.8
                )

        # DEBUG: compare V3 vs V4 score correlation for full sample
        if plabel == "全样本(2018-2026)":
            common_syms = sorted(set(score.columns) & set(score2.columns))
            common_dates = sorted(set(score.index) & set(score2.index))
            s3 = score.loc[common_dates, common_syms]
            s4 = score2.loc[common_dates, common_syms]
            corr = s3.stack().corr(s4.stack())
            max_abs_diff = (s3 - s4).abs().max().max()
            equals = s3.equals(s4)
            logger.info(
                "DEBUG V3vsV4: score corr=%.4f, equals=%s, max_abs_diff=%.6f, shapes=%s/%s",
                corr,
                equals,
                max_abs_diff,
                s3.shape,
                s4.shape,
            )
            # also check top-30 overlap for the last date
            last_dt = common_dates[-1]
            top3 = set(s3.loc[last_dt].nlargest(30).index)
            top4 = set(s4.loc[last_dt].nlargest(30).index)
            overlap = len(top3 & top4)
            logger.info("DEBUG V3vsV4: last date top-30 overlap=%d/30", overlap)
            logger.info(
                "DEBUG V3vsV4: v3_factors=%s, v4_factors=%s",
                list(v3_c7_f.keys()),
                list(v4_c7_f.keys()),
            )
            # count dates where regimes disagree
            reg_agree = (rs.reindex(common_dates) == rs2.reindex(common_dates)).mean()
            logger.info(
                "DEBUG V3vsV4: regime agreement=%.2f%% (v1=%s, v2=%s)",
                reg_agree * 100,
                sorted(rs.value_counts().to_dict().items()),
                sorted(
                    rs2.apply(lambda x: "HIGH_VOL" if x.startswith("HIGH_VOL") else x)
                    .value_counts()
                    .to_dict()
                    .items()
                ),
            )
            if equals:
                logger.warning(
                    "BUG DETECTED: score and score2 are identical despite different regimes/factors/weights!"
                )

    generate_report(results, index_close)
    logger.info("Done in %.1fs", time.time() - t0)


# ═════════════════════════════════════════════════════════════════════════
#  Report
# ═════════════════════════════════════════════════════════════════════════


def _fmt_pct(v):
    if v is None:
        return "N/A"
    return f"{v * 100:+.2f}%"


def _fmt_val(v, d=2):
    if v is None:
        return "N/A"
    return f"{v:.{d}f}"


def generate_report(results, index_close):
    rp = OUT_DIR / "C7_v3_vs_v4_comparison.md"
    ss = sorted(set(k[2] for k in results))

    def full(d):
        return f"| {'Strategy':<20s} | Ann.Ret | Sharpe | MaxDD | Calmar | WinRate |"

    def sep():
        return "|" + "-" * 22 + "|:------:|:-----:|:-----:|:-----:|:------:|"

    lines = []
    lines.append("# C7 v3 vs v4 — Long-Run Comparison (2018-2026, 20d)")
    lines.append("")
    lines.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("| Strategy | Description |")
    lines.append("|----------|-------------|")
    lines.append(
        "| V3_C7_v1 | Original: 4-state v1 regime + 5 redundant factors (ρ>0.90) |"
    )
    lines.append(
        "| V4_C7_v2 | Fixed: 5-state v2 regime (MA60+ER+.3) + de-correlated factors + defensive |"
    )
    lines.append("| EW_基准 | Equal-weight top-30 |")
    lines.append("")

    # ── 1. Full sample ──
    lines.append("## 1. 全样本")
    lines.append("")
    lines.append(full(None))
    lines.append(sep())
    for s in ss:
        bt = results.get(("全样本(2018-2026)", "20d", s))
        if bt:
            lines.append(
                f"| {s:<20s} | {_fmt_pct(bt.annual_return):>7s} | {_fmt_val(bt.sharpe_ratio):>5s} | {_fmt_pct(bt.max_drawdown):>5s} | {_fmt_val(bt.calmar_ratio):>5s} | {_fmt_val(bt.win_rate, 3):>5s} |"
            )
    lines.append("")

    # ── 2. Yearly Sharpe ──
    yearly = [p for p in PERIODS if p[0] != "全样本(2018-2026)"]
    lines.append("## 2. 逐年 Sharpe")
    lines.append("")
    hdr = "| Strategy |"
    for p in yearly:
        hdr += f" {p[0]:>12s} |"
    hdr += " Mean | Std | Min/Max |"
    lines.append(hdr)
    lines.append(
        "|"
        + "-" * 20
        + "|"
        + "|".join("-" * 14 for _ in yearly)
        + "|:---:|:---:|:---:|"
    )
    for s in ss:
        vals = [results.get((p[0], "20d", s)) for p in yearly]
        vs = [v.sharpe_ratio for v in vals if v]
        row = f"| {s:<20s} |"
        for v in vals:
            row += f" {_fmt_val(v.sharpe_ratio if v else None):>12s} |"
        row += f" {_fmt_val(np.mean(vs) if vs else None):>5s} | {_fmt_val(np.std(vs) if vs else None):>5s} | {_fmt_val(min(vs) if vs else None)}/{_fmt_val(max(vs) if vs else None):>5s} |"
        lines.append(row)
    lines.append("")

    # ── 3. Bear market ──
    lines.append("## 3. 熊市/下跌段收益")
    lines.append("")
    hdr = "| Strategy |"
    for label, _, _ in BEAR_SEGMENTS:
        hdr += f" {label:>10s} |"
    hdr += " 熊市均值 |"
    lines.append(hdr)
    lines.append(
        "|"
        + "-" * 20
        + "|"
        + "|".join("-" * 12 for _ in BEAR_SEGMENTS)
        + "|:--------:|"
    )
    for s in ss:
        row = f"| {s:<20s} |"
        vals = []
        for label, _, _ in BEAR_SEGMENTS:
            bt = results.get((label, "20d", s))
            row += f" {_fmt_pct(bt.annual_return if bt else None):>10s} |"
            if bt:
                vals.append(bt.annual_return)
        row += f" {_fmt_pct(np.mean(vals) if vals else None):>10s} |"
        lines.append(row)
    lines.append("")

    lines.append("### 最大回撤")
    lines.append("")
    hdr = "| Strategy |"
    for label, _, _ in BEAR_SEGMENTS:
        hdr += f" {label:>10s} |"
    lines.append(hdr)
    lines.append("|" + "-" * 20 + "|" + "|".join("-" * 12 for _ in BEAR_SEGMENTS) + "|")
    for s in ss:
        row = f"| {s:<20s} |"
        for label, _, _ in BEAR_SEGMENTS:
            bt = results.get((label, "20d", s))
            row += f" {_fmt_pct(bt.max_drawdown if bt else None):>10s} |"
        lines.append(row)
    lines.append("")

    # ── 4. Regime distribution ──
    lines.append("## 4. Regime 分布对比")
    lines.append("")
    lines.append("### V1 (detect_regime v1)")
    lines.append("")
    lines.append("| Period | QUIET_NORMAL | QUIET_UP | HIGH_VOL | BEAR |")
    lines.append("|--------|-------------|----------|----------|------|")
    for plabel, pstart, pend in PERIODS:
        rd = pd.bdate_range(pstart, pend)
        rd = rd[rd <= pd.to_datetime(FULL_END)]
        if index_close is None or len(rd) == 0:
            continue
        rs = compute_regime_series(detect_regime_v1, index_close, rd)
        cnt = {k: int(v) for k, v in rs.value_counts().items()}
        lines.append(
            f"| {plabel:<30s} | {cnt.get('QUIET_NORMAL', 0):>5d} | {cnt.get('QUIET_UP', 0):>5d} | {cnt.get('HIGH_VOL', 0):>5d} | {cnt.get('BEAR', 0):>5d} |"
        )
    lines.append("")

    lines.append("### V2 (detect_regime_v2)")
    lines.append("")
    lines.append("| Period | QUIET_NORMAL | QUIET_UP | HV_BULL | HV_BEAR | BEAR |")
    lines.append("|--------|-------------|----------|---------|---------|------|")
    for plabel, pstart, pend in PERIODS:
        rd = pd.bdate_range(pstart, pend)
        rd = rd[rd <= pd.to_datetime(FULL_END)]
        if index_close is None or len(rd) == 0:
            continue
        rs = compute_regime_series(detect_regime_v2, index_close, rd)
        cnt = {k: int(v) for k, v in rs.value_counts().items()}
        lines.append(
            f"| {plabel:<30s} | {cnt.get('QUIET_NORMAL', 0):>5d} | {cnt.get('QUIET_UP', 0):>5d} | {cnt.get('HIGH_VOL_BULL', 0):>5d} | {cnt.get('HIGH_VOL_BEAR', 0):>5d} | {cnt.get('BEAR', 0):>5d} |"
        )
    lines.append("")

    # ── 5. Detail ──
    lines.append("## 5. 逐年明细")
    lines.append("")
    for ml, mk, mf in [
        ("Annual Return", "annual_return", _fmt_pct),
        ("Sharpe", "sharpe_ratio", _fmt_val),
        ("Max DD", "max_drawdown", _fmt_pct),
    ]:
        lines.append(f"### {ml}")
        lines.append("")
        hdr = f"| {'Strategy':>20s} |"
        for p in yearly:
            hdr += f" {p[0]:>12s} |"
        lines.append(hdr)
        lines.append("|" + "-" * 22 + "|" + "|".join("-" * 14 for _ in yearly) + "|")
        for s in ss:
            row = f"| {s:>20s} |"
            for p in yearly:
                bt = results.get((p[0], "20d", s))
                row += f" {mf(getattr(bt, mk, None) if bt else None):>12s} |"
            lines.append(row)
        lines.append("")

    rp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Report: %s", rp.resolve())


if __name__ == "__main__":
    main()
