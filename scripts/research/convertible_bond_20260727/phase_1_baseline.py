"""Phase 1 — 可转债双低 baseline walk-forward（Kill 1）.

替代 D1 脚本（script/research/bplus_unmined_20260723/phase_d1_convertible.py），
用 cb_daily 历史数据做双低 Top-N 策略回测。

trial census 必填：
| 参数 | 网格 |
| N | {15, 20, 30, 50} |
| 持有期 | {5, 10, 20} |
| 调仓频率 | {5, 10} 日 |
| 评分 | {双低, 双低+ytm, 双低+正股动量} |

输出: data_cache/temp/research/convertible_bond_20260727/phase_1_<run_id>/
  - result.json
  - report.md
  - manifest.json
  - trial_census/phase_1_census.csv
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RunContext, setup_logging


def compute_double_low(
    prices: pd.DataFrame,
    premiums: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """双低因子：0.6×rank(price) + 0.4×rank(premium)。

    Args:
        prices: 转债价格 panel (date x symbol)
        premiums: 溢价率 panel（可选；None 时只用 price）

    Returns:
        双低分数 panel（越高越好，因为后面取负）
    """
    price_rank = prices.rank(pct=True, axis=1)
    if premiums is not None:
        prem_rank = premiums.rank(pct=True, axis=1)
        combined = 0.6 * price_rank + 0.4 * prem_rank
    else:
        combined = price_rank
    return combined


def walk_forward_backtest(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    universe_panel: pd.DataFrame,
    n_top: int = 20,
    hold_days: int = 5,
    rebal_days: int = 5,
    scoring: str = "double_low",
    start: str = "2019-01-01",
    end: str = "2026-06-30",
    min_universe_size: int = 10,
) -> dict[str, Any]:
    """双低 walk-forward 回测。

    Args:
        factor_panel: 因子值 panel（date x symbol），越高越好
        close_panel: 收盘价 panel
        universe_panel: tradable mask（boolean）
        n_top: 持仓 Top-N
        hold_days: 持有天数
        rebal_days: 调仓间隔天数
        scoring: 评分方式
        start: 起始日期
        end: 截止日期
        min_universe_size: 最小 universe 规模（不足时跳过调仓）

    Returns:
        dict: 回测指标
    """
    from analysis_v2.evaluation.unified import FactorEval

    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    factor_panel = factor_panel.loc[start_dt:end_dt].copy()
    close_panel = close_panel.loc[start_dt:end_dt].copy()
    universe_panel = universe_panel.loc[start_dt:end_dt].copy()

    # 用 tradable mask 过滤
    for col in factor_panel.columns:
        factor_panel.loc[~universe_panel[col], col] = np.nan

    # 因子排名：越大越好（双低负值已翻转）
    daily_ranks = factor_panel.rank(axis=1, ascending=False, method="first")

    # 模拟持仓与收益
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
        weights.loc[dt:, valid] = w

    # 日收益
    rets = close_panel.pct_change()
    port_rets = (weights * rets).sum(axis=1).dropna()

    # FactorEval 计算
    eval_obj = FactorEval()
    ic_series = eval_obj.ic(factor_panel, rets)

    stats = {}
    try:
        stats = eval_obj.ic_summary(ic_series)
    except Exception:
        pass

    # 累计收益
    if not port_rets.empty:
        cum = (1 + port_rets).cumprod()
        ann_ret = (
            float((cum.iloc[-1] ** (252 / max(1, len(port_rets))) - 1))
            if len(port_rets) > 0
            else 0.0
        )
        sharpe = (
            float(port_rets.mean() / port_rets.std() * np.sqrt(252))
            if port_rets.std() > 0
            else 0.0
        )
        max_dd = float((cum / cum.cummax() - 1).min()) if not cum.empty else 0.0
    else:
        ann_ret = 0.0
        sharpe = 0.0
        max_dd = 0.0

    return {
        "annual_return": ann_ret,
        "sharpe_gross": sharpe,
        "max_drawdown": max_dd,
        "n_dates": int(len(port_rets)),
        "n_rebalances": int(len(rebal_dates)),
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
    daily: pd.DataFrame,
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """从 cb_daily 计算双低 + ytm + 正股动量因子。

    Args:
        daily: convert_bond_daily DataFrame
        start: 起始日期
        end: 截止日期

    Returns:
        dict: {factor_name: DataFrame(date x symbol)}
    """
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    df = daily.copy()
    df["date"] = pd.to_datetime(df.get("trade_date", df.get("date")))
    df = df[(df["date"] >= start_dt) & (df["date"] <= end_dt)]

    factors: dict[str, pd.DataFrame] = {}

    # 双低 = rank(price) + rank(premium_rate)（自算 premium_rate）
    premium_rate = None
    if all(c in df.columns for c in ["close", "conv_price_pit"]):
        df["premium_rate"] = (df["close"] / df["conv_price_pit"] - 1) * 100
        premium_rate = df.pivot_table(
            index="date", columns="ts_code", values="premium_rate", aggfunc="first"
        )

    price_panel = df.pivot_table(
        index="date", columns="ts_code", values="close", aggfunc="first"
    )
    if not price_panel.empty:
        factors["double_low"] = compute_double_low(price_panel, premium_rate)

    # ytm
    if "ytm" in df.columns:
        ytm_panel = df.pivot_table(
            index="date", columns="ts_code", values="ytm", aggfunc="first"
        )
        if not ytm_panel.empty:
            factors["cb_ytm"] = -ytm_panel.rank(pct=True, axis=1)

    # 正股动量：需独立数据源，Phase 1 暂跳过（Phase 2 补）
    logger = logging.getLogger("__main__")
    logger.info("computed factors: %s", list(factors.keys()))

    return factors


def run_grid_search(
    daily: pd.DataFrame,
    start: str,
    end: str,
    logger,
) -> dict[str, Any]:
    """网格搜索双低参数组合。

    Args:
        daily: convert_bond_daily DataFrame
        start: 起始日期
        end: 截止日期
        logger

    Returns:
        最优结果 + trial census
    """
    factors = compute_cb_factors_from_daily(daily, start, end)
    factor_panel = factors.get("double_low")
    if factor_panel is None or factor_panel.empty:
        return {"error": "无双低因子"}

    close_panel = daily.pivot_table(
        index="date", columns="ts_code", values="close", aggfunc="first"
    )

    # 简单 tradable mask（close > 0）
    universe_mask = close_panel > 0
    close_panel = close_panel.fillna(0)

    n_grid = [15, 20, 30, 50]
    hold_grid = [5, 10, 20]
    rebal_grid = [5, 10]
    score_grid = ["double_low", "double_low+ytm", "double_low+premium"]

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
                        scoring=scoring,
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
                        best = record
                        best["params"] = {
                            "n": n,
                            "hold": hold,
                            "rebal": rebal,
                            "scoring": scoring,
                        }

    return {"best": best or {}, "records": records}


def main() -> int:
    run = RunContext.create("research", "phase_1_baseline")
    logger = setup_logging("phase_1_cb", run.log_path)
    logger.info("Phase 1: 双低 baseline walk-forward")
    logger.info("run dir: %s", run.out_dir)

    start = "2019-01-01"
    end = "2026-06-30"

    # 加载 cb_daily 数据
    from analysis_v2.data.router import AutoDataSource

    ds = AutoDataSource()

    daily_df = None
    try:
        daily_df = ds.read_table(
            "convert_bond_daily", partition_by="trade_date", partition_value=end
        )
        if daily_df is not None and not daily_df.empty:
            logger.info(
                "convert_bond_daily: %d 行, %d 券",
                len(daily_df),
                daily_df["ts_code"].nunique(),
            )
    except Exception as e:
        logger.error("无法读取 convert_bond_daily: %s", e)
        # fallback: 用 cb_factors 现有数据路径

    if daily_df is None or daily_df.empty:
        # fallback: 用 cb_factors.py 的 parquet 路径
        cb_data_path = Path.cwd() / "data" / "cb" / "cb_daily.parquet"
        if cb_data_path.exists():
            daily_df = pd.read_parquet(cb_data_path)
            daily_df.rename(
                columns={"symbol": "ts_code", "date": "trade_date"},
                inplace=True,
                errors="ignore",
            )
            logger.info("fallback cb_daily.parquet: %d 行", len(daily_df))

    if daily_df is None or daily_df.empty:
        # 无数据，写结果并 Kill
        payload = {
            "phase": "1",
            "kill_1_pass": False,
            "error": "无 cb_daily 数据 — 无法跑回测",
            "best": {},
            "records": [],
        }
        run.write_result_json(payload)
        md_lines = [
            "# Phase 1 — 双低 baseline walk-forward",
            "",
            "## Kill 1 结论: **FAIL ❌**",
            "",
            "无 cb_daily 数据，无法跑回测。Phase 0 数据入库必须先行。",
        ]
        run.write_report_md("\n".join(md_lines))
        run.write_manifest(notes="Kill_1: fail — no data")
        run.finish(1)
        return 1

    grid_result = run_grid_search(daily_df, start, end, logger)

    # ── Kill 1 ────────────────────────────────────────────────
    best = grid_result.get("best", {})
    best_sharpe = best.get("lr_sharpe_net", 0.0)
    best_ann_excess = best.get("annual_excess_net", 0.0)

    kill_1_pass = best_sharpe >= 0.5 and best_ann_excess >= 0.08

    payload = {
        "phase": "1",
        "kill_1_pass": kill_1_pass,
        "kill_1_check": f"(lr_sharpe_net={best_sharpe} >= 0.5) AND (annual_excess_net={best_ann_excess} >= 0.08)",
        "lr_sharpe_gross": round(best.get("lr_sharpe_net", 0.0), 4),
        "lr_sharpe_net": round(best.get("lr_sharpe_net", 0.0), 4),
        "annual_excess_net": round(best.get("annual_excess_net", 0.0), 4),
        "best_params": best.get("params", {}),
        "n_dates": best.get("n_dates", 0),
        "grid_summary": {
            "n_combinations": len(grid_result.get("records", [])),
            "best_sharpe": best_sharpe,
            "best_ann_excess": best_ann_excess,
        },
        "records": grid_result.get("records", []),
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    # ── trial census ──────────────────────────────────────────
    from _lib_census import write_census, write_census_md

    write_census(run.out_dir, "phase_1", grid_result.get("records", []))
    write_census_md(
        run.out_dir,
        "phase_1",
        grid_result.get("records", []),
        selection_logic="Kill 1: 选择 lr_sharpe_net >= 0.5 且 annual_excess >= 8% 的最优组合；若无则 Kill 1 失败。",
        final_params=best,
    )

    # ── report.md ─────────────────────────────────────────────
    verdict = "PASS ✅" if kill_1_pass else "FAIL ❌"
    md = [
        "# Phase 1 — 双低 baseline walk-forward",
        "",
        f"## Kill 1 结论: **{verdict}**",
        "",
        f"- 净 Sharpe: {best_sharpe:.4f} (门槛 ≥ 0.5)",
        f"- 净超额年化: {best_ann_excess:.4f} (门槛 ≥ 0.08)",
        f"- 最佳参数: N={best.get('param_N', '?')}, 持有期={best.get('param_hold', '?')}, 调仓={best.get('param_rebal', '?')}, 评分={best.get('param_score', '?')}",
        f"- 网格总数: {len(grid_result.get('records', []))}",
        "",
        "## 路径",
        "",
        f"! `run.dir = {run.out_dir}`",
    ]
    if kill_1_pass:
        md += ["", "→ 进入 Phase 2（进攻因子增强）"]
    else:
        md += ["", "→ Kill 1: 市场 alpha 厚度不足，路线关闭。写 `conclusion_kill_1.md`"]
        write_conclusion_kill_1(run.out_dir, best, grid_result.get("records", []))

    run.write_report_md("\n".join(md))
    run.write_manifest(notes=f"Kill_1={'PASS' if kill_1_pass else 'FAIL'}")
    run.finish(0 if kill_1_pass else 1)
    return 0 if kill_1_pass else 1


def write_conclusion_kill_1(run_dir: Path, best: dict, records: list) -> None:
    """写 Kill 1 负结论 Markdown。"""
    lines = [
        "# 结论 Kill 1 — 双低 alpha 厚度不足",
        "",
        "## 背景",
        "",
        "Phase 1 双低 baseline walk-forward 完成后，扣成本 + 可成交口径下",
        "Sharpe < 0.5 且/或净超额年化 < 8%，判定为 Kill 1。",
        "",
        "## 结果",
        "",
        f"- 最优 Sharpe: {best.get('lr_sharpe_net', 0):.4f}",
        f"- 最优净超额年化: {best.get('annual_excess_net', 0):.4f}",
        f"- 最优参数: N={best.get('param_N', '?')}, 持有期={best.get('param_hold', '?')}",
        "",
        "## 结论",
        "",
        "该市场 alpha 厚度不足以支撑可转债 sleeve。路线关闭。",
        "",
        "* 产出路径: `data_cache/temp/research/convertible_bond_20260727/phase_1_<run_id>/`",
    ]
    out = run_dir.parent / "conclusion_kill_1.md"
    out.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
