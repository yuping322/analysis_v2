#!/usr/bin/env python3
"""
Strategy A — 独立回测脚本

不依赖 CLI，可直接运行:
  uv run python scripts/strategy_a/backtest.py --start 2024-01-01 --end 2026-06-30

输出:
  - 回测指标 (总收益/Sharpe/MaxDD/Calmar)
  - 月度表现 vs CSI300
  - 净值曲线 CSV
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)
from analysis_v2.evaluation.eight_dimensions import add_eight_dim_composites
from analysis_v2.evaluation.evaluate_defense_alpha_theme import (
    KNOWN_BAD_DATES,
    _load_cached_factors,
    add_blocktrade_factors,
    add_defense_composite,
    add_defense_quality,
    add_dividend_factors,
    add_dragontiger_factors,
    add_fund_flow_factors,
    add_growth_composite,
    add_limitup_factors,
    add_liquidity_factors,
    add_macro_factors,
    add_sector_industry_factors,
    add_sector_rotation_factors,
    add_sentiment_composite,
    add_vpin_factors,
    build_dividend_ttm_panel,
    drop_bad_dates,
    make_factors,
)
from analysis_v2.evaluation.fast_batch_evaluator import load_raw_data

warnings.filterwarnings("ignore")


def _build_panels(
    start_date: str,
    end_date: str,
    warmup_months: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Build all factor panels for the given period."""
    from datetime import datetime
    from dateutil.relativedelta import relativedelta

    eval_start = datetime.strptime(start_date, "%Y-%m-%d")
    load_start = (eval_start - relativedelta(months=warmup_months)).strftime("%Y-%m-%d")

    print(f"[Backtest] Loading data {load_start} ~ {end_date} ...")
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data("data_cache", load_start, end_date)
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = drop_bad_dates(
        KNOWN_BAD_DATES, c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc
    )

    # Valuation
    market_dir = "data_cache/market_data/daily"
    base = Path(market_dir) / "stock_valuation"
    vdirs = sorted([
        d for d in base.glob("date=*")
        if load_start <= d.name.split("=")[1] <= end_date
    ])
    val_dfs = []
    for vd in vdirs:
        for fn in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fp = vd / fn
            if fp.exists():
                try:
                    df = pd.read_parquet(fp)
                    df["date"] = vd.name.split("=")[1]
                    val_dfs.append(df)
                    break
                except Exception:
                    continue
    val_all = pd.concat(val_dfs, ignore_index=True)
    val_all["symbol"] = val_all["symbol"].str.lower()

    def _vp(col: str) -> pd.DataFrame:
        return (
            val_all.pivot_table(index="date", columns="symbol", values=col, aggfunc="first")
            .sort_index()
            .astype(float)
            .pipe(lambda x: x.set_index(pd.to_datetime(x.index)))
        )

    pb = _vp("pb_ratio").reindex(index=concurrent_rets.index, columns=concurrent_rets.columns)
    ps = _vp("ps_ratio").reindex(index=concurrent_rets.index, columns=concurrent_rets.columns)
    pcf = _vp("pcf_ratio").reindex(index=concurrent_rets.index, columns=concurrent_rets.columns)
    dv_ratio = _vp("dv_ratio").reindex(index=concurrent_rets.index, columns=concurrent_rets.columns)
    dv_ttm = _vp("dv_ttm").reindex(index=concurrent_rets.index, columns=concurrent_rets.columns)
    turnover_ratio = _vp("turnover_ratio").reindex(index=concurrent_rets.index, columns=concurrent_rets.columns)

    new_dv = build_dividend_ttm_panel("data_cache", close=c, start_date=load_start, end_date=end_date)
    if new_dv is not None and not new_dv.empty:
        dv_ttm = new_dv.reindex(index=concurrent_rets.index, columns=concurrent_rets.columns)
        dv_ratio = dv_ttm

    for p in [pb, ps, pcf, dv_ratio, dv_ttm, turnover_ratio]:
        if isinstance(p, pd.DataFrame) and not p.empty:
            p = p.reindex(index=concurrent_rets.index, columns=concurrent_rets.columns).ffill()

    # Build panels
    print(f"[Backtest] Building factor panels ...")
    panels = make_factors(c, o, h, l, v, a_amt, pe, mc)
    panels = _load_cached_factors("data_cache", c, panels, load_start, end_date)
    panels = add_defense_quality(
        panels, c, o, h, l, v, a_amt, pe, mc, pb, ps, pcf,
        dv_ratio, dv_ttm, turnover_ratio, None, concurrent_rets,
    )
    panels = add_dividend_factors(panels, dv_ttm, dv_ratio, concurrent_rets)
    panels = add_defense_composite(panels)
    panels = add_vpin_factors(panels, c, o, h, l, v, a_amt, concurrent_rets)
    panels = add_sentiment_composite(panels, c, o, h, l, v, a_amt, concurrent_rets, turnover_ratio, mc)
    panels = add_blocktrade_factors(panels, "data_cache", load_start, end_date, c, v)
    panels = add_dragontiger_factors(panels, "data_cache", load_start, end_date, c)
    panels = add_limitup_factors(panels, "data_cache", load_start, end_date, c, concurrent_rets)
    panels = add_liquidity_factors(panels, c, v, a_amt, concurrent_rets, turnover_ratio, None)
    panels = add_macro_factors(panels, "data_cache", load_start, end_date, concurrent_rets)
    panels = add_sector_rotation_factors(panels, "data_cache", load_start, end_date, concurrent_rets)
    panels = add_sector_industry_factors(panels, "data_cache", c, concurrent_rets, start_date)
    panels = add_fund_flow_factors(panels, "data_cache", load_start, end_date, concurrent_rets, v, c)
    panels = add_growth_composite(panels)
    panels = add_eight_dim_composites(panels)
    print(f"[Backtest] {len(panels)} panels built")

    return c, concurrent_rets, panels


def _build_composite(
    panels: dict[str, pd.DataFrame],
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Build rank-normalized composite score."""
    w = weights or {
        "defense_profitability": 0.40,
        "dim_quality": 0.30,
        "liquidity_amihud": 0.15,
        "flow_net_mom_20": 0.15,
    }
    existing = {n: panels[n] for n in w if n in panels and isinstance(panels[n], pd.DataFrame)}
    if not existing:
        raise ValueError("No valid factor panels found")

    ref = next(iter(existing.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, weight in w.items():
        if name not in existing:
            continue
        fp = existing[name]
        rk = fp.rank(axis=1, pct=True)
        comp += (rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5) * weight
    return comp


def _load_csi300_benchmark(start_date: str, end_date: str) -> pd.Series | None:
    """Load CSI300 daily returns as benchmark."""
    idx_dir = Path("data_cache/market_data/daily/index_daily")
    idx_dirs = sorted([
        d for d in idx_dir.glob("date=*")
        if d.name.split("=")[1] >= "2020-01-01"
    ])
    idx_dfs = []
    for id_ in idx_dirs:
        try:
            df = pd.read_parquet(id_ / "data.parquet")
            df["date"] = id_.name.split("=")[1]
            idx_dfs.append(df)
        except Exception:
            continue
    if not idx_dfs:
        return None
    idx_all = pd.concat(idx_dfs, ignore_index=True)
    csi = idx_all[idx_all["index_code"] == "000300.SH"].copy()
    if len(csi) == 0:
        return None
    csi = csi.drop_duplicates("date").set_index("date").sort_index()
    csi.index = pd.to_datetime(csi.index)
    return csi["close"].pct_change(fill_method=None).fillna(0).loc[start_date:end_date]


def main() -> int:
    parser = argparse.ArgumentParser(description="Strategy A Backtest")
    parser.add_argument("--start", type=str, default="2026-01-01", help="回测起始日期")
    parser.add_argument("--end", type=str, default="2026-06-30", help="回测结束日期")
    parser.add_argument("--top-k", type=int, default=30, help="持仓数量")
    parser.add_argument("--rebalance", choices=["daily", "weekly", "monthly"], default="weekly")
    parser.add_argument("--direction", choices=["long", "short", "long_short"], default="long")
    parser.add_argument("--output", type=str, default="scripts/strategy_a/backtest_output.csv", help="净值输出路径")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    args = parser.parse_args()

    # Build panels
    c, rets, panels = _build_panels(args.start, args.end)
    comp = _build_composite(panels)

    # Slice to eval period
    c_eval = c.loc[args.start:args.end]
    comp_eval = comp.loc[args.start:args.end]

    # Benchmark
    bench = _load_csi300_benchmark(args.start, args.end)

    # Run backtest
    cfg = FactorStrategyConfig(
        top_k=args.top_k,
        rebalance=args.rebalance,
        direction=args.direction,
    )
    result = run_factor_strategy_backtest(c_eval, comp_eval, config=cfg, benchmark=bench)
    r = result.result

    # Print results
    print(f"\n{'='*70}")
    print(f"  Strategy A Backtest: {args.start} ~ {args.end}")
    print(f"{'='*70}")
    print(f"  Total Return:  {r.total_return*100:>+8.2f}%")
    print(f"  Ann Return:    {r.annual_return*100:>+8.2f}%")
    print(f"  Volatility:    {r.volatility*100:>8.2f}%")
    print(f"  Sharpe:        {r.sharpe_ratio:>8.2f}")
    print(f"  Max DD:        {r.max_drawdown*100:>8.2f}%")
    print(f"  Calmar:        {r.calmar_ratio:>8.2f}")
    print(f"  Win Rate:      {r.win_rate*100:>8.1f}%")
    if r.information_ratio is not None:
        print(f"  Info Ratio:    {r.information_ratio:>8.2f} (vs CSI300)")
    print(f"  Avg Names:     {result.diagnostics.get('avg_names', 'N/A'):>8}")
    print(f"  Cost bps/day:  {result.diagnostics.get('cost_bps_per_day', 0):>8.1f}")

    # Save equity
    eq_df = pd.DataFrame({
        "date": pd.to_datetime(r.equity_dates),
        "equity": r.equity_curve,
    })
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eq_df.to_csv(out_path, index=False)
    print(f"\n  Equity curve saved: {out_path}")

    if args.json:
        results = {
            "total_return": r.total_return,
            "annual_return": r.annual_return,
            "volatility": r.volatility,
            "sharpe_ratio": r.sharpe_ratio,
            "max_drawdown": r.max_drawdown,
            "calmar_ratio": r.calmar_ratio,
            "win_rate": r.win_rate,
            "information_ratio": r.information_ratio,
            "avg_names": result.diagnostics.get("avg_names"),
            "cost_bps_per_day": result.diagnostics.get("cost_bps_per_day"),
        }
        print(json.dumps(results, indent=2))

    return 0


if __name__ == "__main__":
    sys.exit(main())
