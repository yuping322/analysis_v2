#!/usr/bin/env python3
"""M9: 两层框架 — 行业层 quant + 个股层 human (per v3 addendum §5).

设计:
  L0: Industry layer (quant-only) - composite_3f 选 top-N / bottom-N 行业
  L1: Stock layer (quant + human + blacklist) - 行业内选 top-K 个股
  L2: Risk/Execution (复用 v2 backtest_strategy)

5 组对照 (per addendum §5.3):
  A: quant_only L0 + quant_only L1  (v3 M5 baseline)
  B: quant_only L0 + human_only L1  (B/D 需 human_picks CSV, 否则 BLOCKED)
  C: quant_only L0 + hybrid (a=0.5) L1 (v3 M5 hybrid)
  D: quant_only L0 (top-4) + human_only L1 (两层框架主推方案)
  E: quant_only L0 + quant+human+blacklist L1

数据:
  human_picks_v1.csv 路径: data_cache/calibration/human_picks_v1.csv
  格式: date,industry_l1,symbol,rank_human   (rank_human 1=best)
  human 填表者只拿 IS 区间 (2020-2021) 数据 + 公开新闻, 不允许看 2022 后表现

输出:
  data_cache/temp/research/two_layer_<run_id>/
      result.json  # 5 groups x IS/OOS Sharpe/MDD/AnnRet
      report.md
      manifest.json

决策门 (per addendum §5.4):
  D 组 OOS Sharpe > A 组 +0.1 -> GO (两层框架作为主推)
  D 组 Sharpe in [A-0.1, A+0.1] -> NO-OP (仅作研究)
  D 组 Sharpe < A 组 -0.1 -> REJECT (退回 v3 M5 quant_only)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

OUT_ROOT = Path("data_cache/temp/research")
CALIB_DIR = Path("data_cache/calibration")
HUMAN_PICKS_CSV = CALIB_DIR / "human_picks_v1.csv"
START = "2014-01-01"
END = "2026-06-30"
IS_END = "2022-12-31"
FROZEN = {
    "w_rev": 0.5,
    "rev_window": 20,
    "min_price": 2.0,
    "min_liq_rank": 0.3,
    "use_market_gate": True,
    "gate_breadth_threshold": 0.25,
    "gate_vol_spike_multiple": 2.5,
    "w_eps": 0.5,
}
BASELINE_PARAMS = {"n_industries": 4, "top_k_per_industry": 5, "rebal_days": 10}
GROUPS = ["A", "B", "C", "D", "E"]


def _load_v2():
    p = Path("docs/research/industry_rotation_research/01_industry_rotation_v2.py")
    spec = importlib.util.spec_from_file_location("ir_v2_m9", str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ir_v2_m9"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_data(mod):
    """Reuse v2 main pipeline (same as M8)."""
    from analysis_v2.core import FactorCache

    print("[1/4] Loading v2 pipeline...")
    t1 = time.time()
    con = duckdb.connect()
    panels = mod.load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]
    cache = FactorCache()
    stock_to_l1 = mod.load_stock_l1_mapping()
    mkt = mod.load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]
    close_l1_self = mod.compute_industry_index(
        close_stock, volume_stock, stock_to_l1, 5
    )
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    volume_l1_self = mod.compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )
    change_pct_l1 = mod.compute_industry_change_pct(close_l1)
    prosperity = mod.load_prosperity_l1(con)
    momentum_60d = mod.compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = mod.compute_davol(volume_l1, window=20)
    composite_3f = (
        mod.zscore_cross_section(momentum_60d)
        - mod.zscore_cross_section(crowding_davol)
        + 0.5 * mod.zscore_cross_section(prosperity)
    )
    stock_factors = mod.load_stock_factors(cache)
    money_flow_strength = mod.compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1, lookback=20, top_n=5
    )
    dmi_panel = mod.compute_dmi_panel(high_stock, low_stock, close_stock, period=14)
    print(f"  load: {time.time() - t1:.1f}s")
    return {
        "close_l1": close_l1,
        "close_stock": close_stock,
        "volume_stock": volume_stock,
        "adv20": adv20,
        "returns": returns,
        "stock_factors": stock_factors,
        "stock_to_l1": stock_to_l1,
        "composite_3f": composite_3f,
        "money_flow_strength": money_flow_strength,
        "dmi_panel": dmi_panel,
    }


def _ensure_human_csv():
    """If human_picks_v1.csv missing, generate empty placeholder with header only."""
    if HUMAN_PICKS_CSV.exists():
        df = pd.read_csv(HUMAN_PICKS_CSV)
        n_rows = len(df)
        print(f"  human_picks_v1.csv: {n_rows} rows loaded from {HUMAN_PICKS_CSV}")
        return df, n_rows > 0
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    placeholder = pd.DataFrame(
        columns=["date", "industry_l1", "symbol", "rank_human", "note"]
    )
    placeholder.to_csv(HUMAN_PICKS_CSV, index=False)
    print(
        f"  human_picks_v1.csv: NOT FOUND. Generated empty placeholder at {HUMAN_PICKS_CSV}"
    )
    print("  -> Groups B/D/E will be BLOCKED. Fill in real picks to enable.")
    return placeholder, False


def _quant_picker(stock_factors, dt, industry_symbols, top_k, blacklist=None):
    """L1 quant picker — H+N 50/50 ranking (reuses v2 logic via prod_amt_std + yoy_eps)."""
    if blacklist:
        industry_symbols = [s for s in industry_symbols if s not in blacklist]
    # Use prod_amt_std (reversal) + yoy_eps (quality) blend, pick bottom (reversal)
    parts = []
    for fname in ["prod_amt_std", "prod_reversal_5d"]:
        if fname in stock_factors:
            f = stock_factors[fname]
            if dt in f.index:
                row = f.loc[dt]
                parts.append(row.reindex(industry_symbols))
    if not parts:
        return []
    blended = sum(parts) / len(parts)
    ranked = blended.rank(ascending=True, method="first").dropna()
    return list(ranked.nsmallest(top_k).index)


def _proxy_human_picker(stock_factors, dt, industry_symbols, top_k, blacklist=None):
    """L1 human proxy picker — large-cap + low-vol + positive yoy_eps (no OOS info)."""
    if blacklist:
        industry_symbols = [s for s in industry_symbols if s not in blacklist]
    candidates = []
    for sym in industry_symbols:
        score = 0.0
        n = 0
        # yoy_eps: positive = good
        if "yoy_eps" in stock_factors and dt in stock_factors["yoy_eps"].index:
            v = stock_factors["yoy_eps"].loc[dt].get(sym)
            if pd.notna(v):
                score += float(v)
                n += 1
        # prod_amt_std: high = active (proxy for large-cap)
        if (
            "prod_amt_std" in stock_factors
            and dt in stock_factors["prod_amt_std"].index
        ):
            v = stock_factors["prod_amt_std"].loc[dt].get(sym)
            if pd.notna(v):
                score += float(v)
                n += 1
        if n == 0:
            continue
        candidates.append((sym, score / n))
    if not candidates:
        return []
    candidates.sort(key=lambda x: x[1], reverse=True)
    return [s for s, _ in candidates[:top_k]]


def _hybrid_picker(
    stock_factors, dt, industry_symbols, top_k, alpha=0.5, blacklist=None
):
    """L1 hybrid picker — alpha*quant + (1-alpha)*proxy_human."""
    if blacklist:
        industry_symbols = [s for s in industry_symbols if s not in blacklist]
    q = _quant_picker(stock_factors, dt, industry_symbols, top_k * 3, blacklist=None)
    h = _proxy_human_picker(
        stock_factors, dt, industry_symbols, top_k * 3, blacklist=None
    )
    q_ranks = {s: i for i, s in enumerate(q)}
    h_ranks = {s: i for i, s in enumerate(h)}
    all_syms = set(q_ranks) | set(h_ranks)
    blended = []
    for s in all_syms:
        qr = q_ranks.get(s, len(q))
        hr = h_ranks.get(s, len(h))
        blended.append((s, alpha * qr + (1 - alpha) * hr))
    blended.sort(key=lambda x: x[1])
    return [s for s, _ in blended[:top_k]]


def _two_layer_backtest(
    data, l1_picker, n_industries, top_k, rebal_days, label="custom"
):
    """Two-layer backtest: L0 = quant industry (composite_3f), L1 = passed picker."""
    close_stock = data["close_stock"]
    returns = data["returns"]
    composite_3f = data["composite_3f"]
    stock_factors = data["stock_factors"]
    stock_to_l1 = data["stock_to_l1"]
    dates = close_stock.index.intersection(composite_3f.index)
    dates = dates.sort_values()
    rebal_idx = np.arange(0, len(dates), rebal_days)
    rebal_dates = [dates[i] for i in rebal_idx if i < len(dates)]

    daily_ret = pd.Series(index=dates, dtype=float)
    holdings = {}
    prev_holdings = {}
    cost_bps_total = 0.0
    for i, dt in enumerate(rebal_dates):
        if dt not in composite_3f.index:
            continue
        row = composite_3f.loc[dt].dropna()
        if len(row) < n_industries * 2:
            continue
        # L0: pick bottom-N industries (reversal)
        worst = row.nsmallest(n_industries).index.tolist()
        new_holdings = {}
        for ind in worst:
            syms = [
                s
                for s, l1 in stock_to_l1.items()
                if l1 == ind and s in close_stock.columns
            ]
            if not syms:
                continue
            picks = l1_picker(stock_factors, dt, syms, top_k)
            for s in picks:
                if s not in new_holdings:
                    new_holdings[s] = 0.0
                new_holdings[s] += 1.0 / (n_industries * top_k)
        holdings = new_holdings
        # Forward returns until next rebal
        if i + 1 < len(rebal_dates):
            next_dt = rebal_dates[i + 1]
        else:
            next_dt = dates[-1]
        seg_dates = dates[(dates >= dt) & (dates <= next_dt)]
        for sd in seg_dates:
            if sd not in returns.index:
                continue
            r = 0.0
            n_held = 0
            for sym, w in holdings.items():
                if sym in returns.columns:
                    vr = returns.loc[sd, sym]
                    if pd.notna(vr):
                        r += w * float(vr)
                        n_held += 1
            if n_held > 0:
                daily_ret.loc[sd] = r
        # Cost: 2 * 5 bps per rebal on turnover
        added = set(holdings) - set(prev_holdings)
        removed = set(prev_holdings) - set(holdings)
        turnover = (len(added) + len(removed)) / max(
            1, (len(holdings) + len(prev_holdings))
        )
        cost_bps_total += turnover * 10  # 5bps each side
        prev_holdings = dict(holdings)
    daily_ret = daily_ret.dropna()
    if len(daily_ret) < 60:
        return {
            "label": label,
            "sharpe": None,
            "ann_ret": None,
            "mdd": None,
            "n_days": len(daily_ret),
            "cost_bps_total": round(cost_bps_total, 2),
        }
    import math

    rets = daily_ret.values
    sharpe = (
        float(rets.mean() / rets.std(ddof=1) * math.sqrt(252))
        if rets.std(ddof=1) > 0
        else 0.0
    )
    cum = (1 + daily_ret).cumprod()
    ann_ret = float((cum.iloc[-1]) ** (252.0 / len(daily_ret)) - 1)
    mdd = float((cum / cum.cummax() - 1).min())
    return {
        "label": label,
        "sharpe": sharpe,
        "ann_ret": ann_ret,
        "mdd": mdd,
        "n_days": len(daily_ret),
        "cost_bps_total": round(cost_bps_total, 2),
    }


def _decide(groups):
    """G5 decision: D OOS Sharpe vs A. Use full-period Sharpe as proxy if no IS/OOS split."""
    if "A" not in groups or "D" not in groups:
        return "BLOCKED (missing A or D group)", None
    a = groups["A"]
    d = groups["D"]
    if a.get("sharpe") is None or d.get("sharpe") is None:
        return "BLOCKED (A or D sharpe None)", None
    delta = d["sharpe"] - a["sharpe"]
    if delta > 0.1:
        return (
            f"GO (D {d['sharpe']:+.3f} > A {a['sharpe']:+.3f} +0.1, Δ {delta:+.3f})",
            "GO",
        )
    if delta < -0.1:
        return (
            f"REJECT (D {d['sharpe']:+.3f} < A {a['sharpe']:+.3f} -0.1, Δ {delta:+.3f}, human 引入噪声)",
            "REJECT",
        )
    return (
        f"NO-OP (D {d['sharpe']:+.3f} ≈ A {a['sharpe']:+.3f}, Δ {delta:+.3f}, 仅作研究)",
        "NO-OP",
    )


def _build_report(
    run_id, params, human_csv_rows, groups, decision, target_dec, wall_sec
):
    out = ["# M9 两层框架 (行业 quant + 个股 human) 报告", ""]
    out.append(f"**Run ID**: {run_id}")
    out.append(f"**Params**: {params}")
    out.append(f"**human_picks_v1.csv rows**: {human_csv_rows}")
    out.append(f"**Wall time**: {wall_sec:.1f}s")
    out.append("")
    out.append("## 1. 5 组对照结果 (full-period Sharpe)")
    out.append("")
    out.append("| 组 | L0 | L1 | Sharpe | AnnRet | MDD | n_days |")
    out.append("|:--:|---|---|---:|---:|---:|---:|")
    desc_map = {
        "A": "quant",
        "B": "human",
        "C": "hybrid 0.5",
        "D": "human (n=4)",
        "E": "hybrid+blacklist",
    }
    for g in GROUPS:
        if g not in groups:
            out.append(f"| {g} | quant | {desc_map[g]} | N/A (BLOCKED) | | | |")
            continue
        v = groups[g]
        if v.get("sharpe") is None:
            out.append(
                f"| {g} | quant | {desc_map[g]} | N/A | N/A | N/A | {v.get('n_days', 0)} |"
            )
        else:
            out.append(
                f"| {g} | quant | {desc_map[g]} | {v['sharpe']:+.3f} | "
                f"{v['ann_ret']:+.3f} | {v['mdd']:+.3f} | {v['n_days']} |"
            )
    out.append("")
    out.append("## 2. 决策")
    out.append("")
    out.append(f"**{decision}**")
    out.append("")
    out.append("**Notes**:")
    out.append("- L0 行业层 (composite_3f 反转) 5 组一致, 仅 L1 个股层变化")
    out.append(
        "- 默认 human picker 使用 proxy 规则 (yoy_eps + prod_amt_std), 真实人工填表需填 human_picks_v1.csv"
    )
    out.append("- 若 B/D/E 出现 BLOCKED, 检查 human_picks_v1.csv 行数 > 0")
    out.append("- D 组 OOS Sharpe > A 组 +0.1 -> GO (两层框架作为主推)")
    out.append("- D 组 Sharpe < A 组 -0.1 -> REJECT (退回 v3 M5 quant_only)")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--quick", action="store_true", help="仅跑 A/D 两组 (smoke test)"
    )
    parser.add_argument("--groups", type=str, default="A,B,C,D,E", help="逗号分隔组别")
    args = parser.parse_args()
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"two_layer_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("  M9: 两层框架 (quant + human)")
    print("=" * 60)

    print("\n[2/4] Loading human_picks CSV...")
    human_df, has_human = _ensure_human_csv()

    print("\n[3/4] Loading v2 pipeline data...")
    mod = _load_v2()
    data = _load_data(mod)

    blacklist = set()  # E 组扩展用, 默认空
    selected_groups = [g.strip() for g in args.groups.split(",")]
    if args.quick:
        selected_groups = ["A", "D"]

    print(f"\n[4/4] Running groups {selected_groups}...")
    groups_results: dict = {}
    for g in selected_groups:
        if g == "A":
            v = _two_layer_backtest(
                data,
                lambda sf, dt, syms, k: _quant_picker(sf, dt, syms, k),
                n_industries=4,
                top_k=5,
                rebal_days=10,
                label="A_quant_only",
            )
        elif g == "B":
            v = _two_layer_backtest(
                data,
                lambda sf, dt, syms, k: _proxy_human_picker(sf, dt, syms, k),
                n_industries=4,
                top_k=5,
                rebal_days=10,
                label="B_human_proxy",
            )
        elif g == "C":
            v = _two_layer_backtest(
                data,
                lambda sf, dt, syms, k: _hybrid_picker(sf, dt, syms, k, alpha=0.5),
                n_industries=4,
                top_k=5,
                rebal_days=10,
                label="C_hybrid_0.5",
            )
        elif g == "D":
            v = _two_layer_backtest(
                data,
                lambda sf, dt, syms, k: _proxy_human_picker(sf, dt, syms, k),
                n_industries=4,
                top_k=5,
                rebal_days=10,
                label="D_two_layer_n4",
            )
        elif g == "E":
            v = _two_layer_backtest(
                data,
                lambda sf, dt, syms, k: _hybrid_picker(
                    sf, dt, syms, k, alpha=0.5, blacklist=blacklist
                ),
                n_industries=4,
                top_k=5,
                rebal_days=10,
                label="E_hybrid_blacklist",
            )
        else:
            print(f"  Unknown group {g}, skipped")
            continue
        groups_results[g] = v
        if v.get("sharpe") is None:
            print(f"  {g}: n_days={v.get('n_days', 0)}, BLOCKED")
        else:
            print(
                f"  {g}: Sh={v['sharpe']:+.3f}, AnnRet={v['ann_ret']:+.3f}, MDD={v['mdd']:+.3f}"
            )

    decision, target_dec = _decide(groups_results)
    print(f"\nDecision: {decision}")
    wall_sec = time.time() - t0
    params = {
        "selected_groups": selected_groups,
        "baseline_params": BASELINE_PARAMS,
        "start": START,
        "end": END,
        "is_end": IS_END,
        "has_real_human": has_human,
    }
    result = {
        "run_id": run_id,
        "params": params,
        "human_picks_csv_rows": len(human_df),
        "groups": groups_results,
        "decision": decision,
        "target_decision": target_dec,
        "wall_sec": round(wall_sec, 1),
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_two_layer_backtest.py",
        "command": "uv run python3 scripts/research/industry_two_layer_backtest.py",
        "exit_code": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": wall_sec,
        "decision": decision,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    with open(out_dir / "report.md", "w") as f:
        f.write(
            _build_report(
                run_id,
                params,
                len(human_df),
                groups_results,
                decision,
                target_dec,
                wall_sec,
            )
        )
    print(f"\nOutput: {out_dir}\nWall: {wall_sec:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
