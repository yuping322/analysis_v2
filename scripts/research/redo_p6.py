#!/usr/bin/env python3
"""
Redo P6 — 重算 P6 的 4 个 prod_* 因子，2018-2025 全回测 + 交易成本分析。

P6 因子（第二工资V1）:
  w=[0.30, 0.25, 0.25, 0.20]
  1. prod_low_close_var:    rank(-1 * Vari(close, 20))
  2. prod_low_volume_var:   rank(-1 * Vari(volume, 20))
  3. prod_low_turnover_20d: rank(-1 * ts_mean(volume / adv20, 20))
  4. prod_close_rank_std:   -1 * rank(ts_std(rank(close), 15))

对照:
  ML_S1_YoyOnly: yoy_eps_q 单因子

输出: data_cache/temp/research/redo_p6/
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.WARNING, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.factors.expression.evaluator import evaluate_panel_expression

START = "2018-01-01"
END = "2025-12-31"
OUT_DIR = Path("data_cache") / "temp" / "research" / "redo_p6"

P6_EXPRESSIONS = {
    "prod_low_close_var": "rank(-1 * power(ts_std(close, 20), 2))",
    "prod_low_volume_var": "rank(-1 * power(ts_std(volume, 20), 2))",
    "prod_low_turnover_20d": "rank(-1 * ts_mean(volume / adv20, 20))",
    "prod_close_rank_std": "-1 * rank(ts_std(rank(close), 15))",
}

P6_WEIGHTS = [0.30, 0.25, 0.25, 0.20]

COST_SCENARIOS = {"nocost": 0.0, "c1": 0.001, "c2": 0.002, "c3": 0.003}


def load_data():
    cache = FactorCache()
    print("Loading market panel 2018-2025 ...")
    mp = cache.load_market_panel(START, END)
    close = mp["close"]
    volume = mp["volume"]
    print(f"  close: {close.shape}, volume: {volume.shape}")

    print("Loading returns ...")
    returns = cache.daily_returns(START, END)
    print(f"  returns: {returns.shape}")

    print("Loading yoy_eps_q ...")
    yoy = cache.get("yoy_eps_q", START, END)
    if yoy.empty:
        yoy = cache.get("yoy_eps", START, END)
    print(f"  yoy_eps_q: {yoy.shape}")

    return close, volume, returns, yoy


def build_panel_df(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Build MultiIndex (date, symbol) × columns=[close, volume] panel."""
    names = ["date", "symbol"]
    ci = close.stack().reorder_levels(names).sort_index()
    vi = volume.stack().reorder_levels(names).sort_index()
    panel = pd.DataFrame({"close": ci, "volume": vi})
    return panel.dropna(how="all")


def compute_p6_factors(
    close: pd.DataFrame, volume: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    panel = build_panel_df(close, volume)
    out_dir_counts = OUT_DIR / "factor_counts"
    out_dir_counts.mkdir(parents=True, exist_ok=True)

    # Pre-compute adv20 from raw volume panel
    adv20 = volume.rolling(20, min_periods=5).mean()
    adv20_stacked = adv20.stack().reorder_levels(["date", "symbol"]).sort_index()
    raw_columns = {"adv20": adv20_stacked}

    factors = {}
    for name, expr in P6_EXPRESSIONS.items():
        print(f"  Computing {name} ...")
        try:
            result = evaluate_panel_expression(expr, panel, raw_columns=raw_columns)
            if result.isna().all():
                msg = "all NaN"
                raise ValueError(msg)
        except Exception as e:
            print(
                f"    evaluate_panel_expression failed ({e}), falling back to manual ..."
            )
            result = _manual_compute(name, close, volume, adv20, out_dir_counts)
        result.name = name
        unstacked = result.unstack()
        unstacked.index = (
            unstacked.index.astype(str)
            if not isinstance(unstacked.index[0], str)
            else unstacked.index
        )
        factors[name] = sort_panel(unstacked)
        print(
            f"    -> {factors[name].shape}, NaN%={factors[name].isna().mean().mean():.1%}"
        )

    return factors


def sort_panel(panel: pd.DataFrame) -> pd.DataFrame:
    panel.index = pd.to_datetime(panel.index)
    panel = panel.sort_index()
    cols = sorted(panel.columns)
    return panel[cols]


def _manual_compute(
    name: str,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    adv20: pd.DataFrame,
    count_dir: Path,
) -> pd.Series:
    us_close = close.unstack() if isinstance(close.index, pd.MultiIndex) else close
    us_vol = volume.unstack() if isinstance(volume.index, pd.MultiIndex) else volume
    us_adv20 = adv20.unstack() if isinstance(adv20.index, pd.MultiIndex) else adv20

    if name == "prod_low_close_var":
        raw = us_close.rolling(20, min_periods=5).var()
    elif name == "prod_low_volume_var":
        raw = us_vol.rolling(20, min_periods=5).var()
    elif name == "prod_low_turnover_20d":
        ratio = us_vol / us_adv20.replace(0, np.nan)
        raw = (-1) * ratio.rolling(20, min_periods=5).mean()
    elif name == "prod_close_rank_std":
        rank_pct = us_close.rank(axis=1, pct=True)
        raw = (-1) * rank_pct.rolling(15, min_periods=5).std()
    else:
        raw = us_close * np.nan

    raw = raw.replace([np.inf, -np.inf], np.nan)
    # Cross-sectional rank
    ranked = raw.rank(axis=1, pct=True)
    # Convert to Series
    return ranked.stack().reorder_levels(["date", "symbol"]).sort_index()


def compute_signal(factor: pd.DataFrame, weight: float) -> pd.DataFrame:
    """Monthly (20d) rebalance: signal = weight * zscore(factor)."""
    dates = factor.index
    rebal_dates = dates[::20]
    signal = pd.DataFrame(0.0, index=dates, columns=factor.columns)
    for rd in rebal_dates:
        if rd not in factor.index:
            continue
        row = factor.loc[rd]
        valid = row.dropna()
        if len(valid) < 30:
            continue
        z = (valid - valid.mean()) / max(valid.std(), 1e-12)
        z = z.clip(-3, 3)
        idx = signal.index.get_loc(rd)
        if idx < len(signal) - 1:
            next_idx = min(idx + 20, len(signal) - 1)
            signal.iloc[idx:next_idx] = weight * z
        else:
            signal.iloc[idx] = weight * z

    return signal


def run_backtest(
    signal: pd.DataFrame, returns: pd.DataFrame, cost: float = 0.0
) -> pd.Series:
    common_symbols = signal.columns.intersection(returns.columns)
    signal = signal[common_symbols]
    ret = returns[common_symbols]
    common_dates = signal.index.intersection(ret.index)
    signal = signal.loc[common_dates]
    ret = ret.loc[common_dates]
    signal = signal.div(signal.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    port_ret = (signal.shift(1) * ret).sum(axis=1)
    if cost > 0:
        turnover = signal.diff().abs().sum(axis=1)
        port_ret -= turnover * cost
    return port_ret


def compute_metrics(returns: pd.Series) -> dict:
    cum = (1 + returns).cumprod()
    n_years = len(returns) / 252
    ann_ret = (
        float(cum.iloc[-1] ** (1 / n_years) - 1)
        if n_years > 0 and cum.iloc[-1] > 0
        else 0.0
    )
    ann_vol = float(returns.std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    dd = cum / cum.cummax() - 1
    mdd = float(dd.min())
    calmar = ann_ret / abs(mdd) if mdd < 0 else 0.0
    win_rate = float((returns > 0).mean())
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "mdd": mdd,
        "calmar": calmar,
        "win_rate": win_rate,
    }


def split_year(ret: pd.Series) -> dict[str, pd.Series]:
    years = {}
    for y in range(2018, 2026):
        yr = ret[ret.index.year == y]
        if len(yr) > 0:
            years[str(y)] = yr
    return years


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    close, volume, returns, yoy = load_data()

    print("\n[1] Computing P6 expression factors ...")
    p6_raw = compute_p6_factors(close, volume)

    print("\n[2] Common alignment ...")
    all_factors = list(p6_raw.keys())
    # Align all P6 factors + yoy to common dates/symbols
    common_symbols = set(yoy.columns)
    for f in p6_raw.values():
        common_symbols &= set(f.columns)
    common_symbols = sorted(common_symbols)
    common_dates = yoy.index
    for f in p6_raw.values():
        common_dates = common_dates.intersection(f.index)
    common_dates = pd.to_datetime(common_dates).sort_values()
    print(f"  common dates: {len(common_dates)}, common symbols: {len(common_symbols)}")

    yoy_a = yoy.loc[common_dates, common_symbols]
    p6_a = {k: v.loc[common_dates, common_symbols] for k, v in p6_raw.items()}
    ret_a = returns.loc[common_dates, common_symbols]

    print("\n[3] Building composite signals ...")
    # P6 signal
    p6_signal = pd.DataFrame(0.0, index=common_dates, columns=common_symbols)
    for name, w in zip(all_factors, P6_WEIGHTS, strict=False):
        p6_signal += compute_signal(p6_a[name], w)

    # ML_S1_YoyOnly signal (single factor zscore)
    yoy_signal = compute_signal(yoy_a, 1.0)

    # Market benchmark (equal weight)
    ew_signal = pd.DataFrame(
        1.0 / len(common_symbols), index=common_dates, columns=common_symbols
    )

    print("\n[4] Running backtests ...")
    # P6 with different costs
    p6_results = {}
    for label, cost in COST_SCENARIOS.items():
        r = run_backtest(p6_signal, ret_a, cost=cost)
        p6_results[label] = r

    # ML_S1
    ml_ret = run_backtest(yoy_signal, ret_a, cost=0.0)

    # Benchmark
    ew_ret = run_backtest(ew_signal, ret_a, cost=0.0)

    print("\n[5] Performance summary ...")
    lines = []
    lines.append("# P6 Redo — Full Backtest 2018-2025")
    lines.append("")
    lines.append(f"P6 权重: dict(zip({all_factors}, {P6_WEIGHTS}))")
    lines.append("")
    lines.append("ML_S1_YoyOnly: yoy_eps_q（单因子等权）")
    lines.append("基准: 全市场等权")
    lines.append("")

    # 8-year annual + summary table
    years_all = [str(y) for y in range(2018, 2026)]
    col_hdr = "| Strategy | Cost | " + " | ".join(years_all) + " | Summary Sharpe |"
    sep = "|" + ":---|" * (3 + len(years_all))
    lines.append("### 年化收益对比")
    lines.append("")
    lines.append(col_hdr)
    lines.append(sep)

    for label, cost in COST_SCENARIOS.items():
        r = p6_results[label]
        yr_map = split_year(r)
        yr_ann = []
        for y in years_all:
            yr = yr_map.get(y, pd.Series(dtype=float))
            if len(yr) == 0:
                yr_ann.append("N/A")
            else:
                ann = (1 + yr).prod() ** (252 / len(yr)) - 1
                yr_ann.append(f"{ann:.2%}")
        full_metrics = compute_metrics(r)
        cost_label = f"P6_{label}"
        lines.append(
            f"| {cost_label:16s} | {cost:>5.1%} | "
            + " | ".join(yr_ann)
            + f" | {full_metrics['sharpe']:.3f} |"
        )

    # ML_S1
    ml_yr = split_year(ml_ret)
    ml_ann = []
    for y in years_all:
        yr = ml_yr.get(y, pd.Series(dtype=float))
        if len(yr) == 0:
            ml_ann.append("N/A")
        else:
            ann = (1 + yr).prod() ** (252 / len(yr)) - 1
            ml_ann.append(f"{ann:.2%}")
    ml_m = compute_metrics(ml_ret)
    lines.append(
        f"| {'ML_S1_YoyOnly':16s} | {'0.0%':>5} | "
        + " | ".join(ml_ann)
        + f" | {ml_m['sharpe']:.3f} |"
    )

    # EW Benchmark
    ew_yr = split_year(ew_ret)
    ew_ann = []
    for y in years_all:
        yr = ew_yr.get(y, pd.Series(dtype=float))
        if len(yr) == 0:
            ew_ann.append("N/A")
        else:
            ann = (1 + yr).prod() ** (252 / len(yr)) - 1
            ew_ann.append(f"{ann:.2%}")
    ew_m = compute_metrics(ew_ret)
    lines.append(
        f"| {'EW_Benchmark':16s} | {'0.0%':>5} | "
        + " | ".join(ew_ann)
        + f" | {ew_m['sharpe']:.3f} |"
    )

    lines.append("")
    lines.append("### 汇总指标")
    lines.append("")
    lines.append(
        "| Strategy | Cost | AnnRet | Sharpe | Vol | MaxDD | Calmar | WinRate |"
    )
    lines.append("|:---|:---:|---:|---:|---:|---:|---:|---:|")
    for label, cost in COST_SCENARIOS.items():
        m = compute_metrics(p6_results[label])
        lines.append(
            f"| P6_{label} | {cost:.1%} | {m['ann_ret']:.2%} | {m['sharpe']:.3f} | {m['ann_vol']:.2%} | {m['mdd']:.2%} | {m['calmar']:.3f} | {m['win_rate']:.2%} |"
        )
    lines.append(
        f"| ML_S1_YoyOnly | 0.0% | {ml_m['ann_ret']:.2%} | {ml_m['sharpe']:.3f} | {ml_m['ann_vol']:.2%} | {ml_m['mdd']:.2%} | {ml_m['calmar']:.3f} | {ml_m['win_rate']:.2%} |"
    )
    lines.append(
        f"| EW_Benchmark | 0.0% | {ew_m['ann_ret']:.2%} | {ew_m['sharpe']:.3f} | {ew_m['ann_vol']:.2%} | {ew_m['mdd']:.2%} | {ew_m['calmar']:.3f} | {ew_m['win_rate']:.2%} |"
    )

    lines.append("")
    lines.append("### 交易成本对 P6 Sharpe 的影响")
    lines.append("")
    for label, cost in COST_SCENARIOS.items():
        m = compute_metrics(p6_results[label])
        lines.append(
            f"- **{label}** (cost={cost:.1%}): Sharpe={m['sharpe']:.4f}, AnnRet={m['ann_ret']:.2%}"
        )
    lines.append("")
    lines.append(
        f"**Sharp drop from nocost to c3**: {compute_metrics(p6_results['nocost'])['sharpe'] - compute_metrics(p6_results['c3'])['sharpe']:.4f}"
    )

    # Write report
    report_path = OUT_DIR / "report.md"
    report_path.write_text("\n".join(lines) + "\n")
    print(f"\nReport: {report_path}")

    # Result JSON
    result = {
        "strategies": {},
        "factors": {},
        "n_common_dates": len(common_dates),
        "n_common_symbols": len(common_symbols),
    }
    for label, cost in COST_SCENARIOS.items():
        m = compute_metrics(p6_results[label])
        result["strategies"][f"P6_{label}"] = {**m, "cost": cost}

    ml_m = compute_metrics(ml_ret)
    result["strategies"]["ML_S1_YoyOnly"] = {**ml_m, "cost": 0.0}

    ew_m = compute_metrics(ew_ret)
    result["strategies"]["EW_Benchmark"] = {**ew_m, "cost": 0.0}

    for name, panel in p6_a.items():
        q = FactorEval.quality(panel)
        result["factors"][name] = q

    q_yoy = FactorEval.quality(yoy_a)
    result["factors"]["yoy_eps_q"] = q_yoy

    json_path = OUT_DIR / "result.json"
    json_path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"JSON:   {json_path}")


if __name__ == "__main__":
    main()
