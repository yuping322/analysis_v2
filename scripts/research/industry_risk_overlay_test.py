#!/usr/bin/env python3
"""W4: 行业轮动回撤控制层 — 5 变种对比（修复版）.

修复：原脚本错误地将 risk_overlay 用于收益层而非权重层。
正确做法：每调仓日生成权重后调 risk_overlay，用调整后的权重计算收益。

用法:
    uv run python3 scripts/research/industry_risk_overlay_test.py

输出:
    data_cache/temp/research/risk_overlay_<run_id>/
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.backtesting.risk_drawdown import (
    RiskParams,
    risk_overlay,
)

# Direct path-based import to avoid package __init__ side effects.
sys.path.insert(0, str(Path(__file__).parent))
from _shared_backtest import position_turnover

from analysis_v2.core import FactorCache

warnings.filterwarnings("ignore")

# ── Config ──
START, END = "2014-01-01", "2026-06-30"
W2_PARAMS = {"n_industries": 4, "top_k_per_industry": 5, "rebal_days": 10, "w_eps": 0.5}
OUT_ROOT = Path("data_cache/temp/research")

# ── Import research module ──
RESEARCH_DIR = (
    Path(__file__).resolve().parent.parent.parent
    / "docs"
    / "research"
    / "industry_rotation_research"
)
sys.path.insert(
    0,
    str(
        Path(__file__).parent.parent
        / "docs"
        / "research"
        / "industry_rotation_research"
    ),
)
from industry_multi_factor_ic import (
    compute_davol,
    compute_momentum_sharpe,
    load_industry_daily_l1,
    load_prosperity_l1,
    zscore_cross_section,
)

_v2_path = RESEARCH_DIR / "01_industry_rotation_v2.py"
_spec = importlib.util.spec_from_file_location("ir_v2_risk", str(_v2_path))
_v2_mod = importlib.util.module_from_spec(_spec)
sys.modules["ir_v2_risk"] = _v2_mod
_spec.loader.exec_module(_v2_mod)

select_stocks_by_variant = _v2_mod.select_stocks_by_variant
load_stock_l1_mapping = _v2_mod.load_stock_l1_mapping
load_market_data = _v2_mod.load_market_data
load_stock_factors = _v2_mod.load_stock_factors
compute_industry_index = _v2_mod.compute_industry_index
compute_industry_volume = _v2_mod.compute_industry_volume
compute_industry_change_pct = _v2_mod.compute_industry_change_pct
compute_money_flow_strength = _v2_mod.compute_money_flow_strength
compute_dmi_panel = _v2_mod.compute_dmi_panel


# ═════════════════════════════════════════════════════════════════════
#  Backtest with risk overlay
# ═════════════════════════════════════════════════════════════════════


def backtest_with_risk(
    close_l1: pd.DataFrame,
    close_stock: pd.DataFrame,
    adv20: pd.DataFrame,
    returns: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    composite_3f: pd.DataFrame,
    money_flow_strength: pd.DataFrame | None,
    dmi_panel: pd.DataFrame | None,
    *,
    layers: tuple[bool, bool, bool] = (False, False, False),
    risk_params: RiskParams | None = None,
    n_industries: int = 4,
    top_k_per_industry: int = 5,
    rebal_days: int = 10,
    w_eps: float = 0.5,
    min_price: float = 2.0,
    min_liq_rank: float = 0.3,
) -> dict:
    """Backtest N_eps_dmi with optional risk overlay on weights.

    Args:
        layers: (L1_drawdown_stop, L2_vol_target, L3_sector_cap)
        risk_params: RiskParams for overlay. None uses defaults.

    Returns:
        Dict with ann_ret, sharpe, mdd, win_rate, n_days, daily_ret,
        plus risk-specific metrics.
    """
    all_dates = sorted(
        close_stock.index.intersection(returns.index).intersection(close_l1.index)
    )
    empty_result = {
        "ann_ret": 0.0,
        "sharpe": 0.0,
        "mdd": 0.0,
        "n_days": 0,
        "win_rate": 0.0,
        "avg_turnover": 0.0,
        "daily_ret": pd.Series(dtype=float),
        "n_drawdown_stops": 0,
        "n_full_exits": 0,
        "avg_position": 1.0,
    }
    if len(all_dates) < 60:
        return empty_result

    if risk_params is None:
        risk_params = RiskParams()

    daily_ret = pd.Series(0.0, index=all_dates, dtype=float)
    nav = pd.Series(1.0, index=all_dates, dtype=float)

    prev_pos: set[str] = set()
    prev_weights: dict[str, float] = {}  # raw weights before risk overlay
    adj_weights: dict[str, float] = {}  # weights after risk overlay
    rebal_cnt = 0
    turnover_sum = 0.0
    current_position = 1.0
    n_drawdown_stops = 0
    n_full_exits = 0
    position_sum = 0.0
    position_count = 0

    for i, dt in enumerate(all_dates):
        is_rebal = i % rebal_days == 0

        if is_rebal:
            # ── Generate raw weights ──
            if dt not in composite_3f.index:
                daily_ret[dt] = np.nan
                nav[dt] = nav.iloc[i - 1] if i > 0 else 1.0
                prev_pos = set()
                prev_weights = {}
                adj_weights = {}
                continue
            row = composite_3f.loc[dt].dropna()
            valid_l1 = row.nsmallest(n_industries).index.tolist()
            if len(valid_l1) < n_industries:
                daily_ret[dt] = np.nan
                nav[dt] = nav.iloc[i - 1] if i > 0 else 1.0
                prev_pos = set()
                prev_weights = {}
                adj_weights = {}
                continue

            all_liquid_stocks: set[str] = set()
            for l1_name in valid_l1:
                l1_stocks = [s for s, ind in stock_to_l1.items() if ind == l1_name]
                if not l1_stocks:
                    continue
                if dt in adv20.index:
                    adv_rank = adv20.loc[dt].reindex(l1_stocks).rank(pct=True)
                    l1_stocks = (
                        adv_rank[adv_rank >= min_liq_rank].dropna().index.tolist()
                    )
                if dt in close_stock.index:
                    px = close_stock.loc[dt].reindex(l1_stocks).dropna()
                    l1_stocks = px[px >= min_price].index.tolist()
                all_liquid_stocks.update(l1_stocks)
            all_liquid_stocks_list = list(all_liquid_stocks)
            if not all_liquid_stocks_list:
                daily_ret[dt] = np.nan
                nav[dt] = nav.iloc[i - 1] if i > 0 else 1.0
                prev_pos = set()
                prev_weights = {}
                adj_weights = {}
                continue

            new_pos = select_stocks_by_variant(
                dt=dt,
                mkt={"close": close_stock, "volume": None},
                stock_factors=stock_factors,
                stock_to_l1=stock_to_l1,
                valid_l1=valid_l1,
                valid_stocks=all_liquid_stocks_list,
                all_liquid_stocks=all_liquid_stocks_list,
                variant_name="N_eps_dmi",
                top_k=top_k_per_industry,
                money_flow_strength=money_flow_strength,
                dmi_panel=dmi_panel,
                w_eps=w_eps,
                w_rev=1.0 - w_eps,
                rev_window=20,
            )
            if not new_pos:
                daily_ret[dt] = np.nan
                nav[dt] = nav.iloc[i - 1] if i > 0 else 1.0
                prev_pos = set()
                prev_weights = {}
                adj_weights = {}
                continue

            n_stocks = len(new_pos)
            ew = 1.0 / n_stocks if n_stocks > 0 else 0.0
            raw_w_series = pd.Series(dict.fromkeys(new_pos, ew))
            # Hold the OLD position for turnover calculation; update prev_pos for the next iteration.
            _old_prev_pos = prev_pos
            prev_pos = new_pos
            prev_weights = dict.fromkeys(new_pos, ew)

            # ── Apply risk overlay on weights ──
            if any(layers):
                # Build nav & returns history up to this date
                nav_slice = nav.iloc[:i] if i > 0 else nav.iloc[:1]
                ret_slice = (
                    daily_ret.iloc[:i].dropna() if i > 0 else pd.Series(dtype=float)
                )

                old_position = current_position
                adj_w_series, current_position = risk_overlay(
                    weights=raw_w_series,
                    nav_series=nav_slice,
                    daily_returns=ret_slice,
                    symbol_to_sector=stock_to_l1,
                    params=risk_params,
                    current_position=current_position,
                    layers=layers,
                )

                # Track stops
                if current_position < old_position:
                    n_drawdown_stops += 1
                    if current_position < 0.01:
                        n_full_exits += 1

                adj_weights = adj_w_series.to_dict()
            else:
                adj_weights = dict.fromkeys(new_pos, ew)
                current_position = 1.0

            turnover_sum += position_turnover(_old_prev_pos, new_pos)
            rebal_cnt += 1

        # ── Daily return using adjusted weights ──
        position_sum += current_position
        position_count += 1

        if not adj_weights or current_position < 0.001:
            daily_ret[dt] = 0.0  # fully in cash
            nav[dt] = nav.iloc[i - 1] if i > 0 else 1.0
            continue

        rv = returns.loc[dt].reindex(list(adj_weights.keys()))
        rv = rv.dropna()
        if len(rv) == 0:
            daily_ret[dt] = 0.0
        else:
            # Weighted return × position
            w_sum = sum(adj_weights.values())
            if w_sum > 0:
                w_normalized = {s: w / w_sum for s, w in adj_weights.items()}
                gross = sum(
                    w_normalized.get(s, 0.0) * rv.get(s, 0.0)
                    for s in set(w_normalized) & set(rv.index)
                )
                daily_ret[dt] = gross * current_position
            else:
                daily_ret[dt] = 0.0

        nav[dt] = (
            nav.iloc[i - 1] * (1 + daily_ret[dt]) if i > 0 else (1 + daily_ret[dt])
        )

    ret = daily_ret.dropna()
    n = len(ret)
    if n < 60:
        return {**empty_result, "n_days": n, "daily_ret": ret}

    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    avg_turn = float(turnover_sum / max(rebal_cnt - 1, 1)) if rebal_cnt > 1 else 0.0
    avg_pos = position_sum / position_count if position_count > 0 else 1.0

    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_turn,
        "n_drawdown_stops": n_drawdown_stops,
        "n_full_exits": n_full_exits,
        "avg_position": avg_pos,
        "daily_ret": ret,
    }


# ═════════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════════


def main():
    t0 = time.time()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = OUT_ROOT / f"risk_overlay_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  W4: 行业轮动回撤控制层 — 5 变种对比（修复版）")
    print(
        f"  W2 锁定参数: N={W2_PARAMS['n_industries']} K={W2_PARAMS['top_k_per_industry']} "
        f"R={W2_PARAMS['rebal_days']} w_eps={W2_PARAMS['w_eps']}"
    )
    print("=" * 60)

    con = duckdb.connect()

    print("\n[1/4] 加载数据...")
    panels = load_industry_daily_l1(con)
    close_l1_2020 = panels["close"]
    volume_l1_2020 = panels["volume"]
    prosperity = load_prosperity_l1(con)

    cache = FactorCache()
    stock_to_l1 = load_stock_l1_mapping()
    mkt = load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]

    close_l1_self = compute_industry_index(close_stock, volume_stock, stock_to_l1, 5)
    common = close_l1_2020.columns.intersection(close_l1_self.columns)
    close_l1 = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common],
            close_l1_2020.loc["2020-01-01":, common],
        ]
    )
    # Merge industry volume for pre-2020
    volume_l1_self = compute_industry_volume(volume_stock, stock_to_l1, 5)
    volume_l1 = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common],
            volume_l1_2020.loc["2020-01-01":, common],
        ]
    )
    change_pct_l1 = compute_industry_change_pct(close_l1)
    print(f"  L1: {close_l1.shape[1]} ind, stock: {close_stock.shape[1]}")

    print("\n[2/4] 计算因子...")
    momentum_60d = compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = compute_davol(volume_l1, window=20)
    composite_3f = (
        zscore_cross_section(momentum_60d)
        - zscore_cross_section(crowding_davol)
        + 0.5 * zscore_cross_section(prosperity)
    )
    stock_factors = load_stock_factors(cache)

    t1 = time.time()
    money_flow_strength = compute_money_flow_strength(
        close_stock, volume_stock, change_pct_l1, stock_to_l1, lookback=20, top_n=5
    )
    dmi_panel = compute_dmi_panel(high_stock, low_stock, close_stock, period=14)
    print(f"  MFS+DMI: {time.time() - t1:.1f}s")

    risk_params = RiskParams(
        max_drawdown_exit=0.25,
        drawdown_reduce_50=0.15,
        volatility_target=0.20,
        max_sector_exposure=0.40,
    )

    # ── 5 variants ──
    variants = [
        ("Baseline", (False, False, False)),
        ("L1_DrawdownStop", (True, False, False)),
        ("L2_VolTarget", (False, True, False)),
        ("L3_SectorCap", (False, False, True)),
        ("L2_L3_NoL1", (False, True, True)),
        ("All_Layers", (True, True, True)),
    ]

    results = []
    print("\n[3/4] 运行 5 变种...")
    for label, layers in variants:
        t_var = time.time()
        r = backtest_with_risk(
            close_l1=close_l1,
            close_stock=close_stock,
            adv20=adv20,
            returns=returns,
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            composite_3f=composite_3f,
            money_flow_strength=money_flow_strength,
            dmi_panel=dmi_panel,
            layers=layers,
            risk_params=risk_params,
            **W2_PARAMS,
        )
        r["label"] = label
        r["layers"] = layers
        results.append(r)
        elapsed = time.time() - t_var
        print(
            f"  {label:20s}  Sh={r['sharpe']:.3f}  AR={r['ann_ret']:+.2%}  "
            f"MDD={r['mdd']:.2%}  stops={r['n_drawdown_stops']} exits={r['n_full_exits']}  "
            f"pos_avg={r['avg_position']:.1%}  ({elapsed:.1f}s)"
        )

    # ── Report ──
    print("\n[4/4] 生成报告...")
    baseline = results[0]
    lines = []
    lines.append("# W4: 行业轮动回撤控制层 — 5 变种对比")
    lines.append("")
    lines.append(
        f"**W2 锁定参数**: N={W2_PARAMS['n_industries']} K={W2_PARAMS['top_k_per_industry']} "
        f"R={W2_PARAMS['rebal_days']} w_eps={W2_PARAMS['w_eps']}"
    )
    lines.append(
        f"**风控参数**: max_dd_exit={risk_params.max_drawdown_exit}, "
        f"dd_reduce_50={risk_params.drawdown_reduce_50}, "
        f"vol_target={risk_params.volatility_target}, "
        f"max_sector={risk_params.max_sector_exposure}"
    )
    lines.append("")

    lines.append("## 5 变种对比")
    lines.append("")
    lines.append(
        "| 变种 | Sharpe | DeltaSh | AnnRet | MDD | DeltaMDD | Stops | Exits | PosAvg | WinRate |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        d_sh = r["sharpe"] - baseline["sharpe"]
        d_mdd = r["mdd"] - baseline["mdd"]
        lines.append(
            f"| {r['label']} | {r['sharpe']:.3f} | {d_sh:+.3f} | "
            f"{r['ann_ret']:+.2%} | {r['mdd']:.2%} | {d_mdd:+.2%} | "
            f"{r['n_drawdown_stops']} | {r['n_full_exits']} | {r['avg_position']:.1%} | "
            f"{r['win_rate']:.1%} |"
        )
    lines.append("")

    best_sh = max(results, key=lambda x: x["sharpe"])
    best_mdd = min(results, key=lambda x: x["mdd"])
    lines.append(f"**最佳 Sharpe**: {best_sh['label']} ({best_sh['sharpe']:.3f})")
    lines.append(f"**最佳 MDD**: {best_mdd['label']} ({best_mdd['mdd']:.2%})")
    lines.append(
        f"**MDD 改善**: {baseline['mdd']:.2%} -> {best_mdd['mdd']:.2%} "
        f"({(baseline['mdd'] - best_mdd['mdd']) / abs(baseline['mdd']) * 100:+.0f}%)"
    )
    lines.append("")

    # Check specific windows
    lines.append("## 风险事件分析")
    lines.append("")
    for r in results:
        if r["n_drawdown_stops"] > 0:
            lines.append(
                f"- **{r['label']}**: {r['n_drawdown_stops']} 次止损触发, "
                f"{r['n_full_exits']} 次完全空仓, 平均仓位 {r['avg_position']:.1%}"
            )
    lines.append("")

    # Sub-period analysis for failing windows
    lines.append("## 失败窗口检测 (W1 识别的 3 个弱窗口)")
    lines.append("")
    fail_windows = [
        ("w01", "2022-01-01", "2022-06-30"),
        ("w04", "2023-07-01", "2023-12-31"),
        ("w05", "2024-01-01", "2024-06-30"),
    ]
    lines.append("| 变种 | w01 2022H1 Sh | w04 2023H2 Sh | w05 2024H1 Sh |")
    lines.append("|---|---:|---:|---:|")
    for r in results:
        dr = r["daily_ret"].dropna()
        row_parts = [r["label"]]
        for _wid, ws, we in fail_windows:
            sub = dr.loc[ws:we]
            if len(sub) >= 20:
                sub_std = sub.std()
                sub_sh = (
                    float(sub.mean() / sub_std * np.sqrt(252))
                    if sub_std > 1e-10
                    else 0.0
                )
                row_parts.append(f"{sub_sh:.3f}")
            else:
                row_parts.append("n/a")
        lines.append("| " + " | ".join(row_parts) + " |")
    lines.append("")

    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    result_json = {
        "run_id": run_id,
        "w2_params": W2_PARAMS,
        "risk_params": {
            "max_drawdown_exit": risk_params.max_drawdown_exit,
            "drawdown_reduce_50": risk_params.drawdown_reduce_50,
            "volatility_target": risk_params.volatility_target,
            "max_sector_exposure": risk_params.max_sector_exposure,
        },
        "variants": [{k: v for k, v in r.items() if k != "daily_ret"} for r in results],
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_json, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass
    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_risk_overlay_test.py",
        "start": START,
        "end": END,
        "w2_params": W2_PARAMS,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"\n  输出: {out_dir}")
    print(f"  总耗时: {time.time() - t0:.1f}s")
    con.close()


if __name__ == "__main__":
    main()
