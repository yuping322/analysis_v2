#!/usr/bin/env python3
"""M3 ST 退市过滤 — 验证脚本 + 决策门.

数据基础 (当前局限):
  - st_history.parquet (current snapshot, 211 symbols)
  - 3 PIT snapshots (2026-05-08/11/12)
  - 历史区间无 PIT 数据, STFilter 返回空集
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
BASELINE_PARAMS = {
    "n_industries": 4,
    "top_k_per_industry": 5,
    "rebal_days": 10,
    "w_eps": 0.5,
}


def _load_v2():
    p = Path("docs/research/industry_rotation_research/01_industry_rotation_v2.py")
    spec = importlib.util.spec_from_file_location("ir_v2_m3", str(p))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ir_v2_m3"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_data(mod):
    from analysis_v2.core import FactorCache
    from analysis_v2.factors.exclusion import STFilter

    print("[1/3] Loading data...")
    t0 = time.time()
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
    st_filter = STFilter()
    earliest, latest = st_filter.pit_coverage()
    print(f"  Data loaded in {time.time() - t0:.1f}s")
    print(f"  ST PIT: earliest={earliest}, latest={latest}")
    n_st = len(st_filter.st_set_for_date(latest)) if latest else 0
    print(f"  Latest snapshot ST symbols: {n_st}")
    return {
        "close_l1": close_l1,
        "close_stock": close_stock,
        "adv20": adv20,
        "returns": returns,
        "stock_factors": stock_factors,
        "stock_to_l1": stock_to_l1,
        "composite_3f": composite_3f,
        "money_flow_strength": money_flow_strength,
        "dmi_panel": dmi_panel,
        "st_filter": st_filter,
    }


def _run_backtest(mod, data, exclude_st):
    print(f"[2/3] Backtest exclude_st={exclude_st}...")
    t0 = time.time()
    result = mod.backtest_strategy(
        close_l1=data["close_l1"],
        close_stock=data["close_stock"],
        adv20=data["adv20"],
        returns=data["returns"],
        stock_factors=data["stock_factors"],
        stock_to_l1=data["stock_to_l1"],
        variant_name="N_eps_dmi",
        composite_3f=data["composite_3f"],
        money_flow_strength=data["money_flow_strength"],
        dmi_panel=data["dmi_panel"],
        n_industries=BASELINE_PARAMS["n_industries"],
        top_k_per_industry=BASELINE_PARAMS["top_k_per_industry"],
        rebal_days=BASELINE_PARAMS["rebal_days"],
        w_eps=BASELINE_PARAMS["w_eps"],
        use_market_gate=True,
        exclude_st=exclude_st,
    )
    print(f"  Done {time.time() - t0:.1f}s: Sh={result.get('sharpe', 0):.3f}")
    return result


def _split_windows(daily_ret):
    if daily_ret is None or len(daily_ret) == 0:
        return []
    dr = daily_ret.dropna()
    if len(dr) == 0:
        return []
    windows = []
    start = dr.index[0]
    end = dr.index[-1]
    cur = start
    wi = 0
    while cur < end:
        nxt = cur + pd.DateOffset(months=6)
        nxt = min(nxt, end)
        seg = dr.loc[cur:nxt]
        if len(seg) > 30:
            wi += 1
            sharpe = (
                float(seg.mean() / seg.std() * np.sqrt(252)) if seg.std() > 0 else 0.0
            )
            ar = float((1 + seg).prod() ** (252 / len(seg)) - 1)
            cum = (1 + seg).cumprod()
            mdd = float((cum / cum.cummax() - 1).min())
            windows.append(
                {
                    "window_id": f"w{wi:02d}",
                    "start": str(cur.date()),
                    "end": str(nxt.date()),
                    "sharpe": round(sharpe, 4),
                    "ann_ret": round(ar, 4),
                    "mdd": round(mdd, 4),
                    "n_days": len(seg),
                }
            )
        cur = nxt
    return windows


def _decide(baseline_w, with_st_w):
    b_map = {w["window_id"]: w for w in baseline_w}
    w_map = {w["window_id"]: w for w in with_st_w}
    common = sorted(set(b_map) & set(w_map))
    if not common:
        return "NO-GO (no overlapping windows)", None
    target = None
    for wid in common:
        if "2024-01" <= b_map[wid]["start"] <= "2024-12-31":
            target = wid
            break
    if target is None:
        target = common[len(common) // 2]
    w05_b = b_map[target]["sharpe"]
    w05_w = w_map[target]["sharpe"]
    others_b = [b_map[w]["sharpe"] for w in common if w != target]
    others_w = [w_map[w]["sharpe"] for w in common if w != target]
    avg_delta = (
        float(np.mean([s - b for s, b in zip(others_w, others_b, strict=False)])) if others_b else 0.0
    )
    if w05_w >= 0.0 and avg_delta >= -0.1:
        decision = f"KEEP (w05 {w05_b:.3f} -> {w05_w:.3f}, others Δ {avg_delta:+.3f})"
    elif w05_w > w05_b and avg_delta < -0.1:
        decision = "NO-OP (w05 + but others -)"
    else:
        decision = f"NO-GO (w05 {w05_b:.3f} -> {w05_w:.3f}, no improvement)"
    return decision, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pit-coverage-only", action="store_true")
    args = parser.parse_args()
    t0 = time.time()
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"st_filter_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("  M3: ST 退市过滤验证")
    print("=" * 60)
    mod = _load_v2()
    data = _load_data(mod)
    if args.pit_coverage_only:
        earliest, latest = data["st_filter"].pit_coverage()
        print(f"\nPIT: earliest={earliest}, latest={latest}")
        n = len(data["st_filter"].st_set_for_date(latest)) if latest else 0
        print(f"Latest snapshot ST count: {n}")
        sys.exit(0)
    base_res = _run_backtest(mod, data, exclude_st=False)
    st_res = _run_backtest(mod, data, exclude_st=True)
    print("\n[3/3] Window split + decision...")
    base_w = _split_windows(base_res.get("daily_ret", pd.Series(dtype=float)))
    st_w = _split_windows(st_res.get("daily_ret", pd.Series(dtype=float)))
    decision, target = _decide(base_w, st_w)
    earliest, latest = data["st_filter"].pit_coverage()
    n_st = len(data["st_filter"].st_set_for_date(latest)) if latest else 0
    result = {
        "run_id": run_id,
        "baseline_params": BASELINE_PARAMS,
        "pit_coverage": {
            "earliest": str(earliest),
            "latest": str(latest),
            "latest_snapshot_st_count": n_st,
        },
        "baseline": {
            "sharpe": base_res.get("sharpe"),
            "ann_ret": base_res.get("ann_ret"),
            "mdd": base_res.get("mdd"),
            "n_days": base_res.get("n_days"),
            "win_rate": base_res.get("win_rate"),
            "avg_turnover": base_res.get("avg_turnover"),
            "windows": base_w,
        },
        "with_st": {
            "sharpe": st_res.get("sharpe"),
            "ann_ret": st_res.get("ann_ret"),
            "mdd": st_res.get("mdd"),
            "n_days": st_res.get("n_days"),
            "win_rate": st_res.get("win_rate"),
            "avg_turnover": st_res.get("avg_turnover"),
            "windows": st_w,
        },
        "decision": decision,
        "target_window": target,
        "pit_limitation_note": (
            "本仓库仅 3 份 PIT snapshot (2026-05-08/11/12), 历史区间 (2014-2024) "
            "STFilter 返回空集, 等同无过滤. 全周期决策门因此无法严格判定."
        ),
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_st_filter.py",
        "command": "uv run python3 scripts/research/industry_st_filter.py",
        "exit_code": 0,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "wall_time_sec": time.time() - t0,
        "decision": decision,
    }
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    report = _build_report(result)
    with open(out_dir / "report.md", "w") as f:
        f.write(report)
    print(f"\nDecision: {decision}")
    print(f"Output: {out_dir}")
    print(f"Wall: {time.time() - t0:.1f}s")
    print("=" * 60)


def _build_report(r):
    """Render report.md from result.json-like dict."""
    out = []
    out.append("# M3 ST 退市过滤验证报告")
    out.append("")
    out.append(f"**Run ID**: {r['run_id']}")
    out.append(f"**Baseline params**: {r['baseline_params']}")
    out.append("")
    out.append("## 1. PIT 数据覆盖")
    out.append("")
    pc = r["pit_coverage"]
    out.append(f"- Earliest: `{pc['earliest']}`")
    out.append(f"- Latest: `{pc['latest']}`")
    out.append(f"- Latest snapshot ST 数量: {pc['latest_snapshot_st_count']}")
    out.append("")
    out.append(f"> {r['pit_limitation_note']}")
    out.append("")
    out.append("## 2. 全周期对比")
    out.append("")
    out.append("| 指标 | baseline | with_st | Δ |")
    out.append("|---|---:|---:|---:|")
    for k in ["sharpe", "ann_ret", "mdd", "win_rate", "avg_turnover"]:
        b = r["baseline"].get(k) or 0.0
        w = r["with_st"].get(k) or 0.0
        out.append(f"| {k} | {b:.4f} | {w:.4f} | {w - b:+.4f} |")
    out.append("")
    out.append("## 3. 分窗口对比")
    out.append("")
    if r.get("target_window"):
        out.append(f"**目标窗口**: `{r['target_window']}` (2024H1 微盘股崩盘)")
    else:
        out.append("**目标窗口**: 无（无可对比区间）")
    out.append("")
    out.append("| Window | 区间 | baseline Sh | with_st Sh | Δ |")
    out.append("|---|---|---:|---:|---:|")
    b_map = {w["window_id"]: w for w in r["baseline"]["windows"]}
    w_map = {w["window_id"]: w for w in r["with_st"]["windows"]}
    for wid in sorted(set(b_map) & set(w_map)):
        bv = b_map[wid]["sharpe"]
        wv = w_map[wid]["sharpe"]
        rng = f"{b_map[wid]['start']} ~ {b_map[wid]['end']}"
        out.append(f"| {wid} | {rng} | {bv:+.3f} | {wv:+.3f} | {wv - bv:+.3f} |")
    out.append("")
    out.append("## 4. 决策")
    out.append("")
    out.append(f"**{r['decision']}**")
    out.append("")
    out.append("**Wall time**: 见 manifest.json")
    return "\n".join(out)


if __name__ == "__main__":
    main()
