#!/usr/bin/env python3
"""Beta domain — ETF Beta rotation CLI

基于多因子合成得分的 ETF 轮动策略。
最佳配置: risk_mom_dom (risk_mom20×0.5 + rel_strength×0.25 + r2_20d×0.25)
样本外 Sharpe +0.80 (2024-01→2026-06)。

Subcommands:
  run       Run Beta rotation backtest with configurable parameters
  list      List available Beta configurations
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.config import TEMP_BETA_DIR, TEMP_HSN300_INDUSTRY
from analysis_v2.core.run_context import get_run_context

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "513180.SH": "恒生科技",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}

# COMM*2 + SLIP_E*2 = 0.002 = 20bps/roundtrip
ETF_COST = 0.0005 * 2 + 0.0005 * 2

BETA_CONFIGS: OrderedDict[str, OrderedDict[str, float]] = OrderedDict(
    [
        (
            "risk_mom_dom",
            OrderedDict(
                [("risk_mom20", 0.50), ("rel_strength", 0.25), ("r2_20d", 0.25)]
            ),
        ),
        ("v3_simple", OrderedDict([("risk_mom20", 1.0)])),
        (
            "trend_boosted",
            OrderedDict(
                [
                    ("mom20", 0.35),
                    ("rel_strength", 0.20),
                    ("r2_20d", 0.25),
                    ("lowvol_20d", 0.20),
                ]
            ),
        ),
        ("r2_20d_alone", OrderedDict([("r2_20d", 1.0)])),
        ("mom20", OrderedDict([("mom20", 1.0)])),
        ("mom60", OrderedDict([("mom60", 1.0)])),
        ("mom10", OrderedDict([("mom10", 1.0)])),
        ("lowvol_20d", OrderedDict([("lowvol_20d", 1.0)])),
        ("lowvol_60d", OrderedDict([("lowvol_60d", 1.0)])),
        ("rel_strength", OrderedDict([("rel_strength", 1.0)])),
        ("rsi_14", OrderedDict([("rsi_14", 1.0)])),
        ("volume_20d", OrderedDict([("volume_20d", 1.0)])),
        (
            "stability_plus",
            OrderedDict(
                [
                    ("lowvol_20d", 0.30),
                    ("vol_regime", 0.20),
                    ("r2_20d", 0.25),
                    ("rel_strength", 0.25),
                ]
            ),
        ),
        (
            "trend_divergence",
            OrderedDict(
                [
                    ("r2_20d", 0.30),
                    ("pv_corr_20d", 0.25),
                    ("risk_mom20", 0.25),
                    ("vol_trend_20d", 0.20),
                ]
            ),
        ),
        (
            "all_trend",
            OrderedDict(
                [
                    ("risk_mom20", 0.30),
                    ("r2_20d", 0.25),
                    ("skew_20d", 0.15),
                    ("pv_corr_20d", 0.15),
                    ("vol_trend_20d", 0.15),
                ]
            ),
        ),
        (
            "volume_momentum",
            OrderedDict(
                [
                    ("risk_mom20", 0.30),
                    ("volume_20d", 0.25),
                    ("vol_trend_20d", 0.25),
                    ("pv_corr_20d", 0.20),
                ]
            ),
        ),
    ]
)

CONFIG_DESCRIPTIONS: dict[str, str] = {
    "risk_mom_dom": "[Best] Risk-adjusted momentum + relative strength + trend quality (OOS Sharpe +0.80)",
    "v3_simple": "[Baseline] Single risk_mom20 factor",
    "trend_boosted": "Momentum + relative strength + trend quality + low volatility blend",
    "r2_20d_alone": "Pure trend quality (R² of log-linear fit)",
    "mom20": "Simple 20-day momentum",
    "mom60": "Simple 60-day momentum",
    "mom10": "Simple 10-day momentum",
    "lowvol_20d": "Low volatility (20d)",
    "lowvol_60d": "Low volatility (60d)",
    "rel_strength": "Relative strength vs HS300 (20d)",
    "rsi_14": "RSI-14 mean reversion",
    "volume_20d": "Volume ratio (20d)",
    "stability_plus": "[Stable] Low vol + vol regime + trend quality + rel strength (lowest STD, 7/8 win)",
    "trend_divergence": "[Growth] R2 + pv corr + risk mom + vol trend (highest peak performance)",
    "all_trend": "Multi-trend: risk mom + R2 + skew + pv corr + vol trend",
    "volume_momentum": "Volume-enhanced: risk mom + volume ratio + vol trend + pv corr",
}

DEFAULT_TOP_N = 3


# ── Factor Functions ──────────────────────────────────────────────────────────


def _risk_mom(arr: np.ndarray) -> float:
    """Risk-adjusted momentum: growth rate * R²."""
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        ss_res = np.sum((y - p) ** 2)
        ss_tot = max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        r2 = 1 - ss_res / ss_tot
        return (np.exp(s * 250) - 1) * r2
    except np.linalg.LinAlgError:
        return np.nan


def _r2(arr: np.ndarray) -> float:
    """R² of log-linear trend — trend consistency."""
    if len(arr) < 5:
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        ss_res = np.sum((y - p) ** 2)
        ss_tot = max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        return 1 - ss_res / ss_tot
    except np.linalg.LinAlgError:
        return np.nan


def _volume_ratio(arr: np.ndarray) -> float:
    """Recent volume / median volume."""
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    return arr[-1] / max(np.nanmedian(arr[:-1]), 1e-10)


def _rsi(arr: np.ndarray) -> float:
    """RSI-14."""
    if len(arr) < 15:
        return np.nan
    deltas = np.diff(arr)
    gains = np.maximum(deltas, 0)
    losses = -np.minimum(deltas, 0)
    avg_g = np.mean(gains[-14:])
    avg_l = np.mean(losses[-14:])
    if avg_l == 0:
        return 100.0
    rs = avg_g / avg_l
    return 100.0 - 100.0 / (1.0 + rs)


def _skew(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return np.nan
    r = np.diff(arr) / np.abs(arr[:-1] + 1e-10)
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return np.nan
    return float(pd.Series(r).skew())


def _vol_trend(arr: np.ndarray) -> float:
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, _ = np.polyfit(x, y, 1)
        return s * 250
    except np.linalg.LinAlgError:
        return np.nan


def _vol_regime(arr: np.ndarray) -> float:
    if len(arr) < 60:
        return np.nan
    r = np.diff(arr) / np.abs(arr[:-1] + 1e-10)
    r = r[np.isfinite(r)]
    if len(r) < 60:
        return np.nan
    cur_vol = np.std(r[-20:]) * np.sqrt(250)
    hist_vol = np.std(r[-60:]) * np.sqrt(250)
    return cur_vol / max(hist_vol, 1e-10)


def compute_beta_scores(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    config: dict,
    hs300_close: pd.Series | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Compute Beta factor composite score.

    Returns:
        (composite_score_df, {factor_name: rank_df})
    """
    result: dict[str, pd.DataFrame] = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "risk_mom20":
            fv = close.rolling(20, min_periods=5).apply(_risk_mom, raw=True)
        elif factor == "mom20":
            fv = close / close.shift(20) - 1
            fv = fv.clip(-1, 10)
        elif factor == "mom60":
            fv = close / close.shift(60) - 1
            fv = fv.clip(-1, 10)
        elif factor == "mom10":
            fv = close / close.shift(10) - 1
            fv = fv.clip(-1, 10)
        elif factor == "lowvol_20d":
            vol = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "lowvol_60d":
            vol = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "r2_20d":
            fv = close.rolling(20, min_periods=5).apply(_r2, raw=True)
        elif factor == "volume_20d":
            if volume is not None:
                fv = volume.rolling(20, min_periods=5).apply(_volume_ratio, raw=True)
            else:
                continue
        elif factor == "rsi_14":
            fv = close.rolling(20, min_periods=16).apply(_rsi, raw=True)
            fv = (fv - 50) / 50
        elif factor == "rel_strength":
            if hs300_close is not None:
                etf_ret = close / close.shift(20) - 1
                bench_ret = hs300_close / hs300_close.shift(20) - 1
                fv = etf_ret.sub(bench_ret, axis=0)
            else:
                continue
        elif factor == "skew_20d":
            fv = close.rolling(20, min_periods=6).apply(_skew, raw=True)
        elif factor == "vol_trend_20d":
            if volume is not None:
                fv = volume.rolling(20, min_periods=5).apply(_vol_trend, raw=True)
            else:
                continue
        elif factor == "vol_regime":
            fv = close.rolling(60, min_periods=60).apply(_vol_regime, raw=True)
        elif factor == "pv_corr_20d":
            if volume is not None:
                p_ret = close.pct_change()
                v_ret = volume.pct_change()
                fv = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
                for col in close.columns:
                    if col not in volume.columns:
                        continue
                    fv[col] = p_ret[col].rolling(20, min_periods=10).corr(v_ret[col])
            else:
                continue
        else:
            continue

        if factor in ("lowvol_20d", "lowvol_60d", "vol_regime"):
            result[factor] = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
        else:
            result[factor] = fv.rank(axis=1, pct=True).fillna(0)

    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            score += result[factor] * w
    return score, result


def run_beta_backtest(
    etf_close: pd.DataFrame, beta_scores: pd.DataFrame, top_n: int = 3
) -> pd.Series:
    """Simple Beta backtest using pre-computed scores.

    Monthly rebalance, top-N equal-weight, 1-day lag on score.
    """
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions: list[tuple[str, float]] = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]
        if positions:
            dret = 0.0
            for item, weight in positions:
                if today in etf_close.index and yesterday in etf_close.index:
                    p_ret = (
                        etf_close.loc[today, item] / etf_close.loc[yesterday, item] - 1
                    )
                    dret += weight * p_ret if np.isfinite(p_ret) else 0.0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if today in rebal_dates:
            top = (
                beta_scores.loc[yesterday]
                .dropna()
                .sort_values(ascending=False)
                .head(top_n)
                .index.tolist()
            )
            if top:
                w = 1.0 / len(top)
                if positions:
                    nav.iloc[i] *= 1 - ETF_COST
                positions = [(e, w) for e in top]
    return nav


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    """Compute performance metrics from NAV series."""
    if len(nav) < 5:
        return {}
    rets = nav.pct_change().dropna()
    if len(rets) < 2:
        return {}
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(250)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    monthly = (1 + rets).resample("ME").prod() - 1
    monthly_win = float((monthly > 0).mean())
    result: dict = {
        "ann_ret": round(ann_ret, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4),
        "monthly_win": round(monthly_win, 4),
    }
    if bench is not None:
        brets = bench.pct_change().dropna()
        ix = rets.index.intersection(brets.index)
        ex = rets.loc[ix] - brets.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        bench_ann = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(brets)) - 1
        result["ir"] = round(ir, 4)
        result["bench_ann"] = round(bench_ann, 4)

    # Yearly returns
    yr: dict = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn) > 1:
            yr[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    result["year_ret"] = yr
    return result


def _generate_report(
    config_name: str,
    config: dict,
    start: str,
    end: str,
    top_n: int,
    metrics: dict,
    bench_metrics: dict,
) -> str:
    """Generate text report."""
    ar = metrics.get("ann_ret", 0) * 100
    sp = metrics.get("sharpe", 0)
    av = metrics.get("ann_vol", 0) * 100
    mdd = metrics.get("max_dd", 0) * 100
    cm = metrics.get("calmar", 0)
    mw = metrics.get("monthly_win", 0) * 100
    ir = metrics.get("ir", 0)
    ba = bench_metrics.get("ann_ret", 0) * 100

    lines = [
        f"# Beta Rotation Report: {config_name}",
        "",
        f"**Period:** {start} → {end} | **Top-N:** {top_n} | **Cost:** {ETF_COST * 10000:.1f} bps/rt",
        "",
        "## Strategy",
        "| Metric | Value |",
        "|---|---|",
        f"| Ann. Return | {ar:+.2f}% |",
        f"| Ann. Vol | {av:.2f}% |",
        f"| Sharpe | {sp:+.3f} |",
        f"| Max DD | {mdd:.2f}% |",
        f"| Calmar | {cm:.3f} |",
        f"| Monthly Win Rate | {mw:.1f}% |",
        f"| Info Ratio | {ir:+.3f} |",
        "",
        "## Benchmark (HS300)",
        "| Metric | Value |",
        "|---|---|",
        f"| Ann. Return | {ba:+.2f}% |",
        "",
        "## Yearly Returns",
        "| Year | Strategy |",
        "|---|---|",
    ]
    for y, yr_val in sorted(metrics.get("year_ret", {}).items()):
        lines.append(f"| {y} | {yr_val * 100:+.2f}% |")
    lines.append("")
    lines.append("## Factor Weights")
    for fn, fw in config.items():
        lines.append(f"- {fn}: {fw}")
    return "\n".join(lines)


# ── CLI Handlers ──────────────────────────────────────────────────────────────


def _cmd_run(args: argparse.Namespace) -> int:
    """Run Beta rotation backtest."""
    ctx = get_run_context()
    t0 = time.time()

    config_name = args.config
    config = dict(BETA_CONFIGS[config_name])
    top_n = args.top_n
    start = args.start
    end = args.end

    print(f"Beta rotation — config={config_name} top_n={top_n} {start}→{end}")

    # 1. Load ETF data
    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    # allowlisted: ETF 历史行情读取（FactorCache 未覆盖 ETF 域）
    con = duckdb.connect()
    df = (
        con.execute(f"""
        SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{start}' AND date <= '{end}'
    """)
        .fetchdf()
        .drop_duplicates(["date", "symbol"])
    )
    con.close()

    close = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    volume = (
        df.pivot(index="date", columns="symbol", values="volume")
        .sort_index()
        .astype(float)
    )
    hs300_close = close.get("510300.SH")

    print(f"  ETF panel: {close.shape} | Dates: {close.index[0]} → {close.index[-1]}")

    # 2. Compute scores
    scores, _ = compute_beta_scores(close, volume, config, hs300_close)
    print(f"  Scores panel: {scores.shape}")

    # 3. Run backtest
    nav = run_beta_backtest(close, scores, top_n)

    # 4. Bench
    if hs300_close is not None:
        bench_nav = hs300_close / hs300_close.iloc[0]
    else:
        bench_nav = None

    # 5. Metrics
    m = compute_metrics(nav, bench_nav)
    bm = compute_metrics(bench_nav) if bench_nav is not None else {}

    # 6. Output directory
    output_dir = ctx.output_dir(TEMP_BETA_DIR)
    elapsed = time.time() - t0

    # Manifest
    manifest = {
        "run_id": ctx.run_id,
        "domain": "beta",
        "command": f"run --config {config_name}",
        "timestamp": datetime.now().isoformat(),
        "args": {
            "config": config_name,
            "top_n": top_n,
            "start": start,
            "end": end,
            "config_weights": config,
        },
        "exit_code": 0,
        "elapsed_sec": round(elapsed, 1),
    }
    result_data = {
        "config": {
            "name": config_name,
            "weights": config,
            "top_n": top_n,
            "start": start,
            "end": end,
            "cost_bps": round(ETF_COST * 10000, 1),
        },
        "strategy": m,
        "benchmark": bm,
    }

    (output_dir / "result.json").write_text(
        json.dumps(result_data, indent=2, ensure_ascii=False, default=str)
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str)
    )
    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(
        output_dir / "report.md",
        _generate_report(config_name, config, start, end, top_n, m, bm),
    )

    # Console summary
    print(
        f"\n  [{config_name}] Sharpe={m.get('sharpe', 0):+.3f}  "
        f"AnnRet={m.get('ann_ret', 0) * 100:+.2f}%  "
        f"DD={m.get('max_dd', 0) * 100:.2f}%  "
        f"Calmar={m.get('calmar', 0):.3f}  "
        f"IR={m.get('ir', 0):+.3f}"
    )
    print(f"  HS300: {bm.get('ann_ret', 0) * 100:+.2f}%")
    print(f"\nOutput: {output_dir}")
    print(f"Time: {elapsed:.0f}s")

    # JSON output if requested
    if args.json:
        print(json.dumps(result_data, indent=2, ensure_ascii=False, default=str))

    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    """List available Beta configurations."""
    if args.json:
        configs: dict = {}
        for name, weights in BETA_CONFIGS.items():
            configs[name] = {
                "weights": dict(weights),
                "description": CONFIG_DESCRIPTIONS.get(name, ""),
            }
        print(json.dumps(configs, indent=2, ensure_ascii=False))
    else:
        print(f"{'Config':<22} {'Weights':<42} Description")
        print("-" * 110)
        for name, weights in BETA_CONFIGS.items():
            w_str = ", ".join(f"{k}={v}" for k, v in weights.items())
            desc = CONFIG_DESCRIPTIONS.get(name, "")
            print(f"{name:<22} {w_str:<42} {desc}")
    return 0


# ── ETF+Alpha subcommand ──────────────────────────────────────────────────────


def _cmd_etf_alpha(args: argparse.Namespace) -> int:
    """Run ETF+Alpha two-layer backtest."""
    import time
    from pathlib import Path

    import duckdb

    from analysis_v2.strategies.etf_alpha_two_layer import (
        DEFAULT_ETF_CODES,
        DEFAULT_ETF2IND,
        ETFAlphaTwoLayer,
    )
    from analysis_v2.core.config import TEMP_BETA_DIR, TEMP_HSN300_INDUSTRY
    from analysis_v2.core.run_context import get_run_context

    ctx = get_run_context()
    t0 = time.time()
    start, end = args.start, args.end

    # allowlisted: ETF + 股票历史行情读取（FactorCache 未覆盖 ETF 域；hs300_industry 为 ETF alpha 输入）
    C = duckdb.connect()
    cs = ",".join(repr(c) for c in DEFAULT_ETF_CODES)
    df = C.execute(f"""SELECT etf_code AS s,date AS d,close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet',union_by_name=True)
        WHERE etf_code IN ({cs}) AND date>='{start}' AND date<='{end}'""").fetchdf()
    ec = (
        df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .ffill()
    )
    ec.index = pd.to_datetime(ec.index)

    # allowlisted: ETF alpha 计算读 hs300_industry 单文件产物（CLI 已生成）
    ind_df = pd.read_parquet(str(TEMP_HSN300_INDUSTRY))
    im = {k: v for k, v in zip(ind_df["symbol"], ind_df["industry_l1"]) if pd.notna(v)}
    ss = ",".join(repr(s.upper()) for s in sorted(im))
    df = C.execute(f"""SELECT UPPER(symbol) AS s,date AS d,close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date>='{start}' AND date<='{end}'""").fetchdf()
    sc = (
        df.drop_duplicates(["d", "s"])
        .pivot(index="d", columns="s", values="close")
        .sort_index()
        .ffill()
    )
    sc = sc.reindex(ec.index).ffill()
    sc.index = pd.to_datetime(sc.index)

    strategy = ETFAlphaTwoLayer()
    strategy.on_init(
        {
            "etf_close": ec,
            "stock_close": sc,
            "hs300_industry": im,
            "top_n_etf": args.top_n_etf,
            "top_n_stock": args.top_n_stock,
            "stop_loss": args.stop_loss,
        }
    )
    result = strategy.run()
    t = time.time() - t0

    output_dir = ctx.output_dir(TEMP_BETA_DIR)
    from datetime import datetime

    m = result
    print(f"\n{'=' * 60}")
    print(f"ETF+Alpha 两层策略 (止损{args.stop_loss:.0%})")
    print(f"{'=' * 60}")
    print(f"  AnnRet:     {m['annual_return']:.2%}")
    print(f"  Sharpe:     {m['sharpe_ratio']:.2f}")
    print(f"  MaxDD:      {m['max_drawdown']:.2%}")
    print(f"  Calmar:     {m['calmar_ratio']:.2f}")
    print(f"  IR:         {m['ir']:.2f}")
    print(f"  HS300:      {m.get('benchmark_return', 0):.2%}")
    nav_series = m.get("nav")
    if nav_series is not None and len(nav_series) > 0:
        print(f"  NAV:        {nav_series.iloc[-1]:.2f}")
    print(f"  Time:       {t:.0f}s")

    result_data = {
        "strategy": "etf_alpha_two_layer",
        "config": {
            "start": start,
            "end": end,
            "top_n_etf": args.top_n_etf,
            "top_n_stock": args.top_n_stock,
            "stop_loss": args.stop_loss,
        },
        "metrics": {
            "annual_return": m["annual_return"],
            "sharpe_ratio": m["sharpe_ratio"],
            "max_drawdown": m["max_drawdown"],
            "calmar_ratio": m["calmar_ratio"],
            "ir": m["ir"],
            "benchmark_return": m.get("benchmark_return"),
        },
    }
    manifest = {
        "run_id": ctx.run_id,
        "domain": "beta",
        "command": "etf-alpha",
        "timestamp": datetime.now().isoformat(),
        "args": vars(args),
        "exit_code": 0,
        "elapsed_sec": round(t, 1),
    }
    (output_dir / "result.json").write_text(
        json.dumps(result_data, indent=2, ensure_ascii=False, default=str)
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str)
    )
    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(
        output_dir / "report.md",
        f"# ETF+Alpha Two-Layer\n\n"
        f"Period: {start} \u2192 {end}\n\n"
        f"| Metric | Value |\n|--------|------|\n"
        f"| AnnRet | {m['annual_return']:.2%} |\n"
        f"| Sharpe | {m['sharpe_ratio']:.2f} |\n"
        f"| MaxDD  | {m['max_drawdown']:.2%} |\n"
        f"| Calmar | {m['calmar_ratio']:.2f} |\n"
        f"| IR     | {m['ir']:.2f} |\n",
    )
    print(f"\nOutput: {output_dir}")
    if args.json:
        print(json.dumps(result_data, indent=2, ensure_ascii=False, default=str))
    return 0


# ── Registration ──────────────────────────────────────────────────────────────


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register beta subcommands."""
    p = subparsers.add_parser("beta", help="ETF Beta 轮动策略：多因子动量评分轮动")
    sub = p.add_subparsers(dest="beta_action", required=True)

    # run
    r = sub.add_parser("run", help="运行 Beta 轮动回测")
    r.add_argument(
        "--config",
        default="risk_mom_dom",
        choices=list(BETA_CONFIGS.keys()),
        help="Beta 配置名 (default: risk_mom_dom)",
    )
    r.add_argument("--top-n", type=int, default=3, help="Top-N 持仓数 (default: 3)")
    r.add_argument(
        "--start", default="2020-01-01", help="回测起始日期 (default: 2020-01-01)"
    )
    r.add_argument(
        "--end", default="2026-06-30", help="回测结束日期 (default: 2026-06-30)"
    )
    r.add_argument("--json", action="store_true", help="同时输出 JSON 到 stdout")
    r.set_defaults(handler=_cmd_run)

    # list
    l = sub.add_parser("list", help="列出可用 Beta 配置")
    l.add_argument("--json", action="store_true", help="JSON 格式输出")
    l.set_defaults(handler=_cmd_list)

    # etf-alpha
    ea = sub.add_parser(
        "etf-alpha", help="ETF+Alpha 两层策略回测 (ETF轮动→行业→选股+止损)"
    )
    ea.add_argument(
        "--start", default="2020-06-01", help="回测起始日期 (default: 2020-06-01)"
    )
    ea.add_argument(
        "--end", default="2026-06-30", help="回测结束日期 (default: 2026-06-30)"
    )
    ea.add_argument("--top-n-etf", type=int, default=3, help="ETF Top-N (default: 3)")
    ea.add_argument(
        "--top-n-stock", type=int, default=5, help="个股 Top-K/行业 (default: 5)"
    )
    ea.add_argument(
        "--stop-loss", type=float, default=0.10, help="个股止损比例 (default: 0.10)"
    )
    ea.add_argument("--json", action="store_true", help="同时输出 JSON 到 stdout")
    ea.set_defaults(handler=_cmd_etf_alpha)
