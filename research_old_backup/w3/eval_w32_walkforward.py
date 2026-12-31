#!/usr/bin/env python3
"""W3.2 R5 walkforward: 2020-2023 IS / 2024-2026 OOS, top-K ∈ {3,5,8,12,20}.

复用 eval_w32_r5.py 的函数, 切分日期范围跑两次.
"""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
import duckdb
import pandas as pd

from analysis_v2.backtesting.etf_backtest import run_beta_alpha
from analysis_v2.cli_commands.etf import _load_industry_map
from research_old_backup.w3.eval_w32_r5 import (
    SIGNALS,
    build_industry_limup,
    build_stock_to_industry,
    load_etf_panels,
    load_stock_panels,
    load_universe_pit,
    metrics,
    run_v19_with_alpha_mask,
    run_v19_with_etf_filter,
)

START, END = "2020-01-01", "2026-06-30"
IS_END = "2023-12-31"
OOS_START = "2024-01-01"


def slice_panels(df, start, end):
    mask = (df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))
    return df.loc[mask]


def main():
    t0 = time.time()
    conn = duckdb.connect()
    print("Loading ...", flush=True)
    pit = load_universe_pit(conn)
    ind_map = _load_industry_map(conn)
    etf_close, _etf_volume = load_etf_panels(conn)
    stock_close, stock_volume = load_stock_panels(conn, pit)
    s2i = build_stock_to_industry(ind_map)
    limup_cnt = build_industry_limup(stock_close, ind_map)
    print("Loaded.\n", flush=True)

    sig = SIGNALS["limup20"]
    results = []
    print("=" * 90, flush=True)
    print(
        f"{'mode':<14}{'desk':<6}{'topk':<6}{'S':>8}{'AnnRet':>10}{'MaxDD':>10}",
        flush=True,
    )
    print("=" * 90, flush=True)

    for mode in ["alpha_mask", "etf_filter"]:
        for top_k in [3, 5, 8, 12, 20]:
            ec_is = slice_panels(etf_close, START, IS_END)
            sc_is = slice_panels(stock_close, START, IS_END)
            sv_is = slice_panels(stock_volume, START, IS_END)
            ec_oos = slice_panels(etf_close, OOS_START, END)
            sc_oos = slice_panels(stock_close, OOS_START, END)
            sv_oos = slice_panels(stock_volume, OOS_START, END)

            if mode == "alpha_mask":
                t1 = time.time()
                nav_is = run_v19_with_alpha_mask(
                    ec_is,
                    ec_is,
                    sc_is,
                    sv_is,
                    pit,
                    ind_map,
                    limup_cnt,
                    s2i,
                    signal_fn=sig,
                    top_k_industries=top_k,
                )
                t_is = time.time() - t1
                t1 = time.time()
                nav_oos = run_v19_with_alpha_mask(
                    ec_oos,
                    ec_oos,
                    sc_oos,
                    sv_oos,
                    pit,
                    ind_map,
                    limup_cnt,
                    s2i,
                    signal_fn=sig,
                    top_k_industries=top_k,
                )
                t_oos = time.time() - t1
            else:
                t1 = time.time()
                nav_is = run_v19_with_etf_filter(
                    ec_is,
                    ec_is,
                    sc_is,
                    sv_is,
                    pit,
                    ind_map,
                    limup_cnt,
                    s2i,
                    signal_fn=sig,
                    top_k_industries=top_k,
                    fallback_to_v19=True,
                )
                t_is = time.time() - t1
                t1 = time.time()
                nav_oos = run_v19_with_etf_filter(
                    ec_oos,
                    ec_oos,
                    sc_oos,
                    sv_oos,
                    pit,
                    ind_map,
                    limup_cnt,
                    s2i,
                    signal_fn=sig,
                    top_k_industries=top_k,
                    fallback_to_v19=True,
                )
                t_oos = time.time() - t1

            m_is = metrics(nav_is)
            m_oos = metrics(nav_oos)
            results.append(
                {
                    "mode": mode,
                    "topk": top_k,
                    "is_sharpe": m_is["sharpe_ratio"],
                    "is_annret": m_is["annual_return"],
                    "is_maxdd": m_is["max_drawdown"],
                    "oos_sharpe": m_oos["sharpe_ratio"],
                    "oos_annret": m_oos["annual_return"],
                    "oos_maxdd": m_oos["max_drawdown"],
                    "is_seconds": round(t_is, 1),
                    "oos_seconds": round(t_oos, 1),
                }
            )
            print(
                f"{mode:<14}{'IS':<6}{top_k:<6}{m_is['sharpe_ratio']:>8.3f}{m_is['annual_return'] * 100:>9.2f}%{m_is['max_drawdown'] * 100:>9.1f}%   [{t_is:.0f}s]",
                flush=True,
            )
            print(
                f"{mode:<14}{'OOS':<6}{top_k:<6}{m_oos['sharpe_ratio']:>8.3f}{m_oos['annual_return'] * 100:>9.2f}%{m_oos['max_drawdown'] * 100:>9.1f}%   [{t_oos:.0f}s]",
                flush=True,
            )
            print("-" * 90, flush=True)

    # Baseline v19 wide IS / OOS
    print("\nBaseline v19 wide (no overlay):", flush=True)
    ec_is = slice_panels(etf_close, START, IS_END)
    sc_is = slice_panels(stock_close, START, IS_END)
    sv_is = slice_panels(stock_volume, START, IS_END)
    ec_oos = slice_panels(etf_close, OOS_START, END)
    sc_oos = slice_panels(stock_close, OOS_START, END)
    sv_oos = slice_panels(stock_volume, OOS_START, END)
    nav_is = run_beta_alpha(ec_is, ec_is, sc_is, sv_is, pit, ind_map)
    nav_oos = run_beta_alpha(ec_oos, ec_oos, sc_oos, sv_oos, pit, ind_map)
    m_is = metrics(nav_is)
    m_oos = metrics(nav_oos)
    print(
        f"  IS  : S={m_is['sharpe_ratio']:.3f} R={m_is['annual_return'] * 100:.2f}% DD={m_is['max_drawdown'] * 100:.1f}%",
        flush=True,
    )
    print(
        f"  OOS : S={m_oos['sharpe_ratio']:.3f} R={m_oos['annual_return'] * 100:.2f}% DD={m_oos['max_drawdown'] * 100:.1f}%",
        flush=True,
    )
    baseline = {"is": m_is, "oos": m_oos}

    print("\n" + "=" * 90, flush=True)
    print("IS-best 验证", flush=True)
    print("=" * 90, flush=True)
    for mode in ["alpha_mask", "etf_filter"]:
        rows = [r for r in results if r["mode"] == mode]
        is_best = max(rows, key=lambda x: x["is_sharpe"])
        oos_at = is_best
        oos_best = max(rows, key=lambda x: x["oos_sharpe"])
        print(f"\n{mode}: IS best top-K = {is_best['topk']}")
        print(
            f"  IS  S = {is_best['is_sharpe']:.3f}   AnnRet = {is_best['is_annret'] * 100:.2f}%   MaxDD = {is_best['is_maxdd'] * 100:.1f}%"
        )
        print(
            f"  OOS S = {is_best['oos_sharpe']:.3f}   AnnRet = {is_best['oos_annret'] * 100:.2f}%   MaxDD = {is_best['oos_maxdd'] * 100:.1f}%"
        )
        print(
            f"  OOS actual best top-K = {oos_best['topk']} (S={oos_best['oos_sharpe']:.3f})"
        )
        if is_best["topk"] != oos_best["topk"]:
            print(
                "  >> IS-best top-K != OOS-best top-K -- top-K=12 may be overfit to IS"
            )
        else:
            print(
                "  >> IS-best top-K == OOS-best top-K: 高分注意, 但仍要看 OOS rank 是否稳"
            )

    out_dir = "data_cache/temp/backtest/w32_walkforward"
    os.makedirs(out_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = f"{out_dir}/result_{ts}.json"
    with open(out_path, "w") as f:
        json.dump(
            {
                "is_period": f"{START} ~ {IS_END}",
                "oos_period": f"{OOS_START} ~ {END}",
                "baseline_v19_wide": baseline,
                "results": results,
            },
            f,
            indent=2,
            default=str,
        )
    print(f"\nSaved -> {out_path}", flush=True)
    print(f"Total: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
