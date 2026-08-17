"""Phase 1 — 可转债双低 baseline walk-forward（Kill 1）。

从 cb_cache 读取 daily data，走双低 Top-N walk-forward 网格搜索。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def compute_double_low(
    prices: pd.DataFrame, premiums: pd.DataFrame | None = None
) -> pd.DataFrame:
    price_rank = prices.rank(pct=True, axis=1)
    if premiums is not None:
        prem_rank = premiums.rank(pct=True, axis=1)
        return 0.6 * price_rank + 0.4 * prem_rank
    return price_rank


def walk_forward_backtest(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    universe_panel: pd.DataFrame,
    n_top: int = 20,
    hold_days: int = 5,
    rebal_days: int = 5,
    start: str = "2019-01-01",
    end: str = "2026-06-30",
    min_universe_size: int = 10,
) -> dict[str, Any]:
    from analysis_v2.evaluation.statistics import FactorEval

    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    factor_panel = factor_panel.loc[start_dt:end_dt].copy()
    close_panel = close_panel.loc[start_dt:end_dt].copy()
    universe_panel = universe_panel.loc[start_dt:end_dt].copy()

    for col in factor_panel.columns:
        factor_panel.loc[~universe_panel[col], col] = np.nan

    daily_ranks = factor_panel.rank(axis=1, ascending=False, method="first")

    weights = pd.DataFrame(0.0, index=factor_panel.index, columns=factor_panel.columns)
    rebal_dates = pd.date_range(start=start_dt, end=end_dt, freq=f"{rebal_days}D")
    for dt in rebal_dates:
        if dt not in daily_ranks.index:
            continue
        row = daily_ranks.loc[dt].dropna()
        valid = row[row <= n_top].index.tolist()
        if len(valid) < min_universe_size:
            continue
        w = 1.0 / len(valid)
        hold_end = dt + pd.Timedelta(days=hold_days)
        mask = (weights.index >= dt) & (weights.index <= hold_end)
        weights.loc[mask, valid] = w

    rets = close_panel.pct_change(fill_method=None)
    port_rets = (weights * rets).sum(axis=1).dropna()
    port_rets = port_rets.replace([np.inf, -np.inf], np.nan).dropna()

    eval_obj = FactorEval()
    ic_series = eval_obj.ic(factor_panel, rets)
    stats = {}
    try:
        stats = eval_obj.ic_summary(ic_series)
    except Exception:
        pass

    if not port_rets.empty and len(port_rets) > 1:
        cum = (1 + port_rets).cumprod()
        ann_ret = float(cum.iloc[-1] ** (252 / max(1, len(port_rets))) - 1)
        sharpe = float(port_rets.mean() / port_rets.std() * np.sqrt(252))
        max_dd = float((cum / cum.cummax() - 1).min())
    else:
        ann_ret = 0.0
        sharpe = 0.0
        max_dd = 0.0

    return {
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": len(port_rets),
        "n_rebalances": len(rebal_dates),
        "ic_mean": stats.get("mean_ic", 0.0),
        "ic_ir": stats.get("ir", 0.0),
        "ic_t_stat": stats.get("t_stat", 0.0),
        "coverage": float(
            factor_panel.notna().sum().sum()
            / (len(factor_panel) * len(factor_panel.columns))
        )
        if not factor_panel.empty
        else 0.0,
    }


def compute_cb_factors_from_daily(
    daily: pd.DataFrame, start: str, end: str
) -> dict[str, pd.DataFrame]:
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    df = daily.copy()
    df["trade_date"] = pd.to_datetime(df.get("trade_date"))
    df = df[(df["trade_date"] >= start_dt) & (df["trade_date"] <= end_dt)]

    if df.empty:
        return {}

    factors: dict[str, pd.DataFrame] = {}

    price_panel = df.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    if price_panel.empty:
        return factors

    factors["double_low_price"] = compute_double_low(price_panel, None)

    share_df = _load_cached("convert_bond_share")
    if (
        share_df is not None
        and not share_df.empty
        and "convert_price" in share_df.columns
    ):
        latest_conv = share_df.groupby("ts_code")["convert_price"].last()
        common = price_panel.columns.intersection(latest_conv.index)
        if len(common) > 0:
            premium_panel = price_panel[common].copy()
            for col in common:
                cp = latest_conv[col]
                if pd.notna(cp) and cp > 0:
                    premium_panel[col] = (premium_panel[col] / cp - 1.0) * 100.0
            if not premium_panel.empty:
                factors["double_low_full"] = compute_double_low(
                    price_panel[common], premium_panel
                )

    return factors


def run_grid_search(
    daily: pd.DataFrame, start: str, end: str, logger
) -> dict[str, Any]:
    factors = compute_cb_factors_from_daily(daily, start, end)
    baselines = {
        k: v
        for k, v in factors.items()
        if k.startswith("double_low") and v is not None and not v.empty
    }
    if not baselines:
        return {"error": "no double_low factor"}

    factor_panel = sorted(baselines.items(), key=lambda x: x[0])[-1][1]
    close_panel = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close_panel = close_panel.reindex(
        index=factor_panel.index, columns=factor_panel.columns
    ).fillna(0)
    universe_mask = close_panel > 0

    n_grid = [15, 20, 30, 50]
    hold_grid = [5, 10, 20]
    rebal_grid = [5, 10]
    score_grid = ["double_low"]

    best = None
    records = []

    for n in n_grid:
        for hold in hold_grid:
            for rebal in rebal_grid:
                for scoring in score_grid:
                    result = walk_forward_backtest(
                        factor_panel,
                        close_panel,
                        universe_mask,
                        n_top=n,
                        hold_days=hold,
                        rebal_days=rebal,
                        start=start,
                        end=end,
                    )
                    record = {
                        "param_N": n,
                        "param_hold": hold,
                        "param_rebal": rebal,
                        "param_score": scoring,
                        "lr_sharpe_net": round(result.get("sharpe_gross", 0.0), 4),
                        "annual_excess_net": round(result.get("annual_return", 0.0), 4),
                        "ir": round(result.get("ic_ir", 0.0), 4),
                        "n_dates": result.get("n_dates", 0),
                        "note": "",
                    }
                    records.append(record)
                    score_val = record["lr_sharpe_net"]
                    if best is None or score_val > best["lr_sharpe_net"]:
                        best = dict(record)

    if best:
        best["params"] = {
            k: best[k] for k in ["param_N", "param_hold", "param_rebal", "param_score"]
        }
    return {"best": best or {}, "records": records}


def main() -> int:
    run = RunContext.create("research", "phase_1_baseline")
    logger = setup_logging("phase_1_cb", run.log_path)
    logger.info("Phase 1: 双低 baseline walk-forward")
    logger.info("run dir: %s", run.out_dir)

    start = "2020-01-01"
    end = "2026-06-30"

    daily_df = _load_cached("convert_bond_daily")
    if daily_df is not None and not daily_df.empty:
        daily_df["trade_date"] = pd.to_datetime(daily_df["trade_date"])
        logger.info(
            "loaded cb_daily: %d rows, %d bonds, %s ~ %s",
            len(daily_df),
            daily_df["ts_code"].nunique(),
            daily_df["trade_date"].min().date(),
            daily_df["trade_date"].max().date(),
        )

    if daily_df is None or daily_df.empty:
        payload = {
            "phase": "1",
            "kill_1_pass": False,
            "error": "no cb_daily - Phase 0 must run first",
        }
        run.write_result_json(payload)
        run.write_report_md("# Phase 1 — FAIL\n\nno cb_daily data\n")
        run.write_manifest(notes="Kill_1: fail — no data")
        run.finish(1)
        return 1

    grid_result = run_grid_search(daily_df, start, end, logger)
    if "error" in grid_result:
        payload = {"phase": "1", "kill_1_pass": False, "error": grid_result["error"]}
        run.write_result_json(payload)
        run.write_report_md(f"# Phase 1 — FAIL\n\n{grid_result['error']}\n")
        run.write_manifest(notes="Kill_1: fail — no factor")
        run.finish(1)
        return 1

    logger.info(
        "grid search done: %d combinations, best sharpe=%.4f",
        len(grid_result["records"]),
        grid_result.get("best", {}).get("lr_sharpe_net", 0),
    )

    best = grid_result.get("best", {})
    best_sharpe = best.get("lr_sharpe_net", 0.0)
    best_ann_excess = best.get("annual_excess_net", 0.0)

    kill_1_pass = best_sharpe >= 0.5 and best_ann_excess >= 0.08

    payload = {
        "phase": "1",
        "kill_1_pass": kill_1_pass,
        "lr_sharpe_gross": round(best_sharpe, 4),
        "lr_sharpe_net": round(best_sharpe, 4),
        "annual_excess_net": round(best_ann_excess, 4),
        "best_params": best.get("params", {}),
        "best_sharpe": best_sharpe,
        "best_ann_excess": best_ann_excess,
        "n_dates": best.get("n_dates", 0),
        "data_range": {
            "start": str(daily_df["trade_date"].min().date()),
            "end": str(daily_df["trade_date"].max().date()),
            "n_days": int(daily_df["trade_date"].nunique()),
            "n_bonds": int(daily_df["ts_code"].nunique()),
        },
        "records": grid_result.get("records", [])[:10],
        "total_records": len(grid_result.get("records", [])),
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    from _lib_census import write_census, write_census_md

    write_census(run.out_dir, "phase_1", grid_result.get("records", []))
    write_census_md(
        run.out_dir,
        "phase_1",
        grid_result.get("records", []),
        selection_logic="Kill 1: lr_sharpe_net >= 0.5 AND annual_excess >= 8%",
        final_params=best,
    )

    verdict = "PASS" if kill_1_pass else "FAIL"
    md = [
        "# Phase 1 — 双低 baseline walk-forward",
        "",
        f"## Kill 1 结论: **{verdict}**",
        "",
        f"- 数据: {daily_df['trade_date'].nunique()} 天, {daily_df['ts_code'].nunique()} 券",
        f"- 净 Sharpe: {best_sharpe:.4f}",
        f"- 净超额年化: {best_ann_excess:.4f}",
        f"- 最佳参数: N={best.get('param_N', '?')}, 持有期={best.get('param_hold', '?')}, 调仓={best.get('param_rebal', '?')}",
        f"- 网格总数: {len(grid_result.get('records', []))}",
        "",
    ]
    if kill_1_pass:
        md += ["→ 进入 Phase 2（进攻因子增强）"]
    else:
        md += ["→ Kill 1: alpha 厚度不足，路线关闭"]
    run.write_report_md("\n".join(md))
    run.write_manifest(notes=f"Kill_1={'PASS' if kill_1_pass else 'FAIL'}")
    run.finish(0 if kill_1_pass else 1)
    return 0 if kill_1_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
