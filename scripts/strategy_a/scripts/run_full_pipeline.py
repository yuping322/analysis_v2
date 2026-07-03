#!/usr/bin/env python3
"""
Strategy A — 全链路回测 + 评估

直接使用 analysis_v2.backtesting 和 analysis_v2.evaluation 模块。

功能:
  1. 全策略批量回测 (S1-S16, S8, S12)
  2. 因子 IC 评估 (含 rank IC / ICIR / 正相关比例)
  3. 与官方 CLI research strategy-a 相同的因子面板
  
用法:
  uv run python scripts/strategy_a/scripts/run_full_pipeline.py
  uv run python scripts/strategy_a/scripts/run_full_pipeline.py --skip-backtest
  uv run python scripts/strategy_a/scripts/run_full_pipeline.py --skip-eval
  uv run python scripts/strategy_a/scripts/run_full_pipeline.py --json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Strategy definitions (same weights as official research strategy-a) ──

STRATEGIES = {
    "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
    "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
    "S1_YoyOnly": {"yoy_eps_q": 1.0},
    "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
    "S3_LiqOnly": {"liquidity_amihud": 1.0},
    "S4_DefOnly": {"defense_profitability": 1.0},
    "S5_DimOnly": {"dim_quality": 1.0},
    "S6_FlowOnly": {"flow_net_mom_20": 1.0},
    "S12_StrategyA": {
        "defense_profitability": 0.40, "dim_quality": 0.30,
        "liquidity_amihud": 0.15, "flow_net_mom_20": 0.15,
    },
}

PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]

EVAL_PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025全年", "2025-01-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
    ("全期", "2024-01-01", "2026-06-30"),
]

# ── Backtest using official backtesting module ──

def run_backtest(close, composite, *,
                 top_k=30, rebalance="weekly", cost_bp=0.8):
    """Run backtest using analysis_v2.backtesting.factor_strategy."""
    from analysis_v2.backtesting.factor_strategy import (
        run_factor_strategy_backtest, FactorStrategyConfig,
    )
    cfg = FactorStrategyConfig(
        top_k=top_k,
        rebalance=rebalance,
        direction="long",
        commission=cost_bp / 10000,
        slippage=0.0003,
        stamp_tax=0.001,
    )
    result = run_factor_strategy_backtest(close, composite, config=cfg)
    r = result.result
    return {
        "total_return": r.total_return,
        "annual_return": r.annual_return,
        "sharpe_ratio": r.sharpe_ratio,
        "max_drawdown": r.max_drawdown,
        "calmar_ratio": r.calmar_ratio,
        "win_rate": r.win_rate,
        "volatility": r.volatility,
        "total_trades": result.diagnostics.get("avg_names", 0),
        "avg_turnover": result.diagnostics.get("avg_turnover", 0),
    }


def build_composite(panels, weights, close):
    """Build composite from rank-normalized factors."""
    import numpy as np
    ref = next(iter(panels.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weights.items():
        fp = panels[name]
        rk = fp.rank(axis=1, pct=True).clip(0.01, 0.99)
        rk_aligned = rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5)
        comp += (rk_aligned - 0.5) * w
    # Align to close
    idx = comp.index.intersection(close.index).sort_values()
    cols = comp.columns.intersection(close.columns)
    return comp.loc[idx, cols].sort_index()


def factor_ic_evaluation(panels, rets, start, end):
    """Factor IC evaluation using analysis_v2.evaluation."""
    from analysis_v2.evaluation.statistics.fast_batch_evaluator import fast_ic_eval
    
    rets_eval = rets.loc[start:end]
    panels_eval = {
        k: v.loc[start:end]
        for k, v in panels.items()
        if isinstance(v, pd.DataFrame) and len(v.loc[start:end]) > 20
    }
    if not panels_eval:
        return pd.DataFrame()
    
    result = fast_ic_eval(panels_eval, rets_eval, min_dates=15, min_stocks=30)
    return result


# ── Main ──

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Strategy A 全链路回测+评估")
    parser.add_argument("--skip-backtest", action="store_true", help="跳过回测")
    parser.add_argument("--skip-eval", action="store_true", help="跳过IC评估")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    parser.add_argument("--top-k", type=int, default=30, help="选股数量")
    args = parser.parse_args()
    
    t_start = time.time()
    output_dir = Path("scripts/strategy_a/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # ─── Step 1: Build factor panels via CLI research strategy-a infrastructure ───
    print("=" * 70)
    print("  Strategy A — 全链路回测 + IC 评估")
    print("=" * 70)
    
    # We use the same factor-building pipeline as the official CLI
    # by importing from evaluation.reporting.evaluate_defense_alpha_theme
    print("\n[Step 1/3] Loading & building factor panels...", flush=True)
    from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data
    from analysis_v2.evaluation.reporting.evaluate_defense_alpha_theme import (
        drop_bad_dates, KNOWN_BAD_DATES, make_factors, _load_cached_factors,
        add_defense_quality, add_liquidity_factors, add_fund_flow_factors,
        add_defense_composite, add_dividend_factors, add_vpin_factors,
        add_sentiment_composite, add_blocktrade_factors, add_dragontiger_factors,
        add_limitup_factors, add_macro_factors, add_sector_rotation_factors,
        add_sector_industry_factors, add_growth_composite, build_dividend_ttm_panel,
    )
    from analysis_v2.evaluation.reporting.eight_dimensions import add_eight_dim_composites
    
    market_dir = Path("data_cache/market_data/daily")
    start_warmup = "2023-09-01"
    end_date = "2026-06-30"
    
    t0 = time.time()
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data(
        "data_cache", start_warmup, end_date
    )
    c, o, h, l, v, a_amt, rets, pe, mc = drop_bad_dates(
        KNOWN_BAD_DATES, c, o, h, l, v, a_amt, rets, pe, mc
    )
    print(f"    Loaded raw data: {c.shape}, {time.time()-t0:.0f}s")
    
    # Load valuation data
    print("    Loading valuation data...")
    base = market_dir / "stock_valuation"
    vdirs = sorted([d for d in base.glob("date=*")
                   if start_warmup <= d.name.split("=")[1] <= end_date])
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
    if val_dfs:
        val_all = pd.concat(val_dfs, ignore_index=True)
        val_all["symbol"] = val_all["symbol"].str.lower()
        def _vp(col):
            return (val_all.pivot_table(index="date", columns="symbol", values=col, aggfunc="first")
                    .sort_index().astype(float).pipe(lambda x: x.set_index(pd.to_datetime(x.index))))
        pb = _vp("pb_ratio").reindex(index=rets.index, columns=rets.columns)
        ps = _vp("ps_ratio").reindex(index=rets.index, columns=rets.columns)
        pcf = _vp("pcf_ratio").reindex(index=rets.index, columns=rets.columns)
        dv_ratio = _vp("dv_ratio").reindex(index=rets.index, columns=rets.columns)
        dv_ttm = _vp("dv_ttm").reindex(index=rets.index, columns=rets.columns)
        turnover_ratio = _vp("turnover_ratio").reindex(index=rets.index, columns=rets.columns)
        new_dv = build_dividend_ttm_panel("data_cache", close=c, start_date=start_warmup, end_date=end_date)
        if new_dv is not None and not new_dv.empty:
            dv_ttm = new_dv.reindex(index=rets.index, columns=rets.columns)
            dv_ratio = dv_ttm
        for _var, _name in [(pb, 'pb'), (ps, 'ps'), (pcf, 'pcf'), (dv_ratio, 'dv_ratio'), (dv_ttm, 'dv_ttm'), (turnover_ratio, 'turnover_ratio')]:
            if isinstance(_var, pd.DataFrame) and not _var.empty:
                _var = _var.reindex(index=rets.index, columns=rets.columns).ffill()
                if _name == 'pb': pb = _var
                elif _name == 'ps': ps = _var
                elif _name == 'pcf': pcf = _var
                elif _name == 'dv_ratio': dv_ratio = _var
                elif _name == 'dv_ttm': dv_ttm = _var
                elif _name == 'turnover_ratio': turnover_ratio = _var
    else:
        pb = ps = pcf = dv_ratio = dv_ttm = turnover_ratio = None
    
    print("    Building factor panels...", end=" ", flush=True)
    t0 = time.time()
    panels = make_factors(c, o, h, l, v, a_amt, pe, mc)
    panels = _load_cached_factors("data_cache", c, panels, start_warmup, end_date)
    panels = add_defense_quality(panels, c, o, h, l, v, a_amt, pe, mc,
                                 pb, ps, pcf, dv_ratio, dv_ttm, turnover_ratio,
                                 None, concurrent_rets)
    panels = add_dividend_factors(panels, dv_ttm, dv_ratio, concurrent_rets)
    panels = add_defense_composite(panels)
    panels = add_vpin_factors(panels, c, o, h, l, v, a_amt, concurrent_rets)
    panels = add_sentiment_composite(panels, c, o, h, l, v, a_amt, concurrent_rets, turnover_ratio, mc)
    panels = add_blocktrade_factors(panels, "data_cache", start_warmup, end_date, c, v)
    panels = add_dragontiger_factors(panels, "data_cache", start_warmup, end_date, c)
    panels = add_limitup_factors(panels, "data_cache", start_warmup, end_date, c, concurrent_rets)
    panels = add_liquidity_factors(panels, c, v, a_amt, concurrent_rets, turnover_ratio, None)
    panels = add_macro_factors(panels, "data_cache", start_warmup, end_date, concurrent_rets)
    panels = add_sector_rotation_factors(panels, "data_cache", start_warmup, end_date, concurrent_rets)
    panels = add_sector_industry_factors(panels, "data_cache", c, concurrent_rets, start_warmup)
    panels = add_fund_flow_factors(panels, "data_cache", start_warmup, end_date, concurrent_rets, v, c)
    panels = add_growth_composite(panels)
    panels = add_eight_dim_composites(panels)
    print(f"{len(panels)} panels, {time.time()-t0:.0f}s")
    
    # ─── Step 2: Per-strategy backtest ───
    if not args.skip_backtest:
        print("\n[Step 2/3] Running strategy backtests...", flush=True)
        all_results = {}
        
        for sname, weights in STRATEGIES.items():
            print(f"  {sname:20s} ...", end=" ", flush=True)
            missing = [n for n in weights if n not in panels]
            if missing:
                print(f"SKIP (missing: {missing})")
                continue
            
            comp = build_composite(panels, weights, c)
            strategy_results = {}
            for plabel, ps, pe in PERIODS:
                try:
                    r = run_backtest(
                        c.loc[ps:pe], comp.loc[ps:pe],
                        top_k=args.top_k, rebalance="weekly",
                    )
                    strategy_results[plabel] = r
                except Exception as e:
                    strategy_results[plabel] = {"error": str(e)}
            all_results[sname] = strategy_results
            print(f"done")
        
        # Print summary table
        print(f"\n{'='*110}")
        print(f"  Backtest Results Summary (top-{args.top_k}, weekly rebalance)")
        print(f"{'='*110}")
        header = f"  {'Strategy':20s}"
        for plabel, _, _ in PERIODS:
            header += f" {plabel:>14s}  "
        header += f" {'Overall':>14s}"
        print(header)
        print(f"  {'-'*108}")
        
        for sname in sorted(all_results.keys()):
            sres = all_results[sname]
            line = f"  {sname:20s}"
            overall = {"sharpe": 0, "ret": 0}
            for plabel, _, _ in PERIODS:
                r = sres.get(plabel, {})
                if "error" in r:
                    line += f" {'ERR':>14s}  "
                else:
                    ret = r.get("annual_return", 0) * 100
                    sharpe = r.get("sharpe_ratio", 0)
                    line += f" {ret:>5.1f}%/{sharpe:>5.2f}  "
                    overall["sharpe"] += sharpe / len(PERIODS)
                    overall["ret"] += ret / len(PERIODS)
            line += f" {overall['ret']:>5.1f}%/{overall['sharpe']:>5.2f}  "
            print(line)
        
        # Save JSON
        results_path = output_dir / "backtest_all_strategies.json"
        with open(results_path, "w") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
        print(f"\n  Results saved to {results_path}")
    
    # ─── Step 3: Factor IC evaluation ───
    if not args.skip_eval:
        print("\n[Step 3/3] Factor IC evaluation...", flush=True)
        
        # Key factors for Strategy A
        KEY_FACTORS = [
            "defense_profitability", "dim_quality", "liquidity_amihud",
            "flow_net_mom_20", "dim_size", "dim_lowvol", "dim_momentum",
            "dim_sector", "dim_value", "yoy_eps_q", "defense_composite",
            "growth_composite", "sentiment_composite",
        ]
        
        for plabel, ps, pe in EVAL_PERIODS:
            print(f"\n  {'─'*60}")
            print(f"  Period: {plabel} ({ps} ~ {pe})")
            print(f"  {'─'*60}")
            try:
                result = factor_ic_evaluation(panels, rets, ps, pe)
                if result.empty:
                    print("  No data for this period")
                    continue
                # Filter to key factors
                sub = result[result["factor"].isin(KEY_FACTORS)].sort_values("ic_ir", ascending=False)
                print(f"  {'Factor':<30s} {'IC_mean':>8s} {'IC_IR':>8s} {'PosRate':>8s}")
                print(f"  {'-'*54}")
                for _, r in sub.iterrows():
                    print(f"  {r['factor']:<30s} {r['ic_mean']:>8.4f} {r['ic_ir']:>8.3f} {r['ic_pos_ratio']:>8.2%}")
            except Exception as e:
                print(f"  Error: {e}")
        
        # Save full IC results
        print("\n  Saving full IC evaluation...", end=" ", flush=True)
        try:
            full = factor_ic_evaluation(panels, rets, "2024-01-01", "2026-06-30")
            if not full.empty:
                eval_path = output_dir / "factor_ic_full_period.json"
                full.to_json(eval_path, orient="records", indent=2)
                print(f"saved to {eval_path}")
            else:
                print("empty result")
        except Exception as e:
            print(f"error: {e}")
    
    elapsed = time.time() - t_start
    print(f"\n{'='*70}")
    print(f"  Done! Total time: {elapsed:.0f}s")
    print(f"  All results saved to {output_dir}/")
    print(f"{'='*70}")


if __name__ == "__main__":
    sys.exit(main())
