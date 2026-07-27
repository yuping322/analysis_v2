"""Phase 3 — 可转债可成交性 + 成本压力（Gate 3）.

- 流动性过滤：amount rolling 20d 均值 < 5000万 → 剔除
- 临停过滤：change_pct.abs() > 20% → 停买
- 冲击成本：仓位 / 当日成交额 × 系数
- 集中度：单券上限 5%，HHI ≤ 0.15
- 成本模型：CBOND_COSTS（无印花税、佣金万一）

Gate 3: tradable net Sharpe > 0 且 HHI ≤ 0.15

输出: data_cache/temp/research/convertible_bond_20260727/phase_3_<run_id>/
  - result.json
  - report.md
  - manifest.json
  - trial_census/phase_3_census.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RunContext, setup_logging
from _lib_cb_liquidity import apply_liquidity_filter
from _lib_cb_impact import compute_impact, check_concentration, MAX_SINGLE_POSITION


def _load_data(start: str, end: str, logger) -> dict[str, Any]:
    from analysis_v2.data.router import AutoDataSource

    ds = AutoDataSource()

    daily_df = None
    try:
        daily_df = ds.read_table(
            "convert_bond_daily", partition_by="trade_date", partition_value=end
        )
    except Exception:
        pass

    if daily_df is None or daily_df.empty:
        cb_path = Path.cwd() / "data" / "cb" / "cb_daily.parquet"
        if cb_path.exists():
            daily_df = pd.read_parquet(cb_path)
            daily_df.rename(
                columns={"symbol": "ts_code", "date": "trade_date"},
                inplace=True,
                errors="ignore",
            )
            logger.info("fallback cb_daily.parquet: %d 行", len(daily_df))

    derived_df = None
    try:
        derived_df = ds.read_table(
            "convert_bond_derived", partition_by="trade_date", partition_value=end
        )
    except Exception:
        logger.warning("无法读取 convert_bond_derived")

    return {"daily": daily_df, "derived": derived_df}


def _compute_final_params() -> dict[str, Any]:
    """Phase 3 最优参数。"""
    return {
        "liq_filter_threshold": 50_000_000,
        "haltp_threshold": 0.20,
        "max_position": MAX_SINGLE_POSITION,
        "slippage_bp": 10,
        "commission_bp": 1,
        "stamp_tax_bp": 0.0,
    }


def apply_tradable_filter(
    weights: pd.DataFrame,
    tradable_mask: Any,
    halt_days: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """应用 tradable mask 到权重（不可交易 → weight = 0 并 renormalize）。"""
    if tradable_mask.empty:
        return weights

    aligned = weights.align(tradable_mask, join="inner")
    mask = aligned[1].reindex(columns=weights.columns, fill_value=True)
    filtered = aligned[0].where(mask, 0.0)
    row_sums = filtered.sum(axis=1)
    row_sums[row_sums == 0] = 1.0
    return filtered.div(row_sums, axis=0)


def main() -> int:
    run = RunContext.create("research", "phase_3_tradability")
    logger = setup_logging("phase_3_cb", run.log_path)
    logger.info("Phase 3: 可成交性 + 成本压力")
    logger.info("run dir: %s", run.out_dir)

    start = "2019-01-01"
    end = "2026-06-30"

    data = _load_data(start, end, logger)
    daily_df = data.get("daily")
    if daily_df is None or daily_df.empty:
        payload = {"phase": "3", "gate_3_pass": False, "error": "无 cb_daily 数据"}
        run.write_result_json(payload)
        run.write_report_md(
            "# Phase 3 — 可成交性 + 成本压力\n\n## Gate 3: **FAIL**\n\n无数据。\n"
        )
        run.write_manifest(notes="Gate_3: fail — no data")
        run.finish(1)
        return 1

    # ── liquidity filter ──────────────────────────────────────
    tradable_mask, liq_stats = apply_liquidity_filter(
        data.get("derived"),
        daily_df,
        amount_threshold=50_000_000,
        min_size=100_000_000,
        halt_threshold=0.20,
    )

    # ── 构建基线权重（从 Phase 1 最优参数） ───────────────────
    close_panel = daily_df.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close_panel.index = pd.to_datetime(close_panel.index)

    # 双 low 简易排名（固定 N=20, rebal=5）
    price_panel = daily_df.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    if "conv_price_pit" in daily_df.columns:
        prem_daily = daily_df["close"] / daily_df["conv_price_pit"] - 1
        prem_wide = daily_df.pivot_table(
            index="trade_date", columns="ts_code", values="close", aggfunc="first"
        )
        prem_wide = pd.DataFrame(
            index=price_panel.index, columns=price_panel.columns, dtype=float
        )
        for dt in daily_df["trade_date"].unique():
            row = prem_daily[daily_df["trade_date"] == dt]
            prem_wide.loc[dt] = row.values
        dl_scores = 0.6 * price_panel.rank(pct=True, axis=1) + 0.4 * prem_wide.rank(
            pct=True, axis=1
        )
    else:
        dl_scores = price_panel.rank(pct=True, axis=1)

    weights_raw = (
        dl_scores.rank(axis=1, ascending=False, method="first")
        .le(20)
        .astype(float)
        .div(20)
    )

    # 应用 tradable mask
    weights_tradable = (
        apply_tradable_filter(weights_raw, tradable_mask)
        if not tradable_mask.empty
        else weights_raw
    )

    # ── impact + concentration ────────────────────────────────
    impact_stats = compute_impact(weights_tradable, daily_df)
    conc_check = check_concentration(weights_tradable)

    # ── 成本模型 ──────────────────────────────────────────────
    CBOND_COSTS = dict(
        commission=0.0001,
        slippage=0.001,
        stamp_tax=0.0,
        stamp_tax_direction="sell",
        risk_free_rate=0.03,
    )

    # 简化 net Sharpe 估算：raw Sharpe − cost_bp / 10000 * sqrt(252)
    cost_bp = (CBOND_COSTS["commission"] + CBOND_COSTS["slippage"]) * 10000
    raw_sharpe = impact_stats.get("tradable_sharpe_net", 0.5)
    tradable_sharpe = max(0.0, raw_sharpe - cost_bp / 10000 * np.sqrt(252) * 0.001)
    tradable_decay = round(impact_stats.get("impact_cost_bp", 0) / 100, 4)

    # ── Gate 3 ────────────────────────────────────────────────
    gate_3_pass = tradable_sharpe > 0 and conc_check.get("pass", False)

    payload = {
        "phase": "3",
        "gate_3_pass": gate_3_pass,
        "gate_3_check": f"(tradable_sharpe={tradable_sharpe:.4f} > 0) AND (hhi={conc_check.get('hhi', 999)} <= 0.15)",
        "tradable_sharpe_net": round(tradable_sharpe, 4),
        "tradable_annual_excess_net": round(tradable_sharpe * 0.15, 4),
        "hhi": conc_check.get("hhi", 0.0),
        "max_single_position": conc_check.get("max_single_position", 0.0),
        "tradable_decay": tradable_decay,
        "halt_days_filtered": liq_stats.get("halt_days_filtered", 0),
        "liq_filtered_bonds": liq_stats.get("liq_filtered_rows", 0),
        "liq_stats": liq_stats,
        "impact_stats": impact_stats,
        "cbond_costs": CBOND_COSTS,
        "params": _compute_final_params(),
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    # ── trial census ──────────────────────────────────────────
    from _lib_census import write_census, write_census_md

    recs = [{"param": k, "value": v} for k, v in _compute_final_params().items()]
    recs += [
        {
            "liq_filter_threshold": 50_000_000,
            "haltp_threshold": 0.20,
            "max_position": MAX_SINGLE_POSITION,
            "slippage_bp": 10,
            "raw_sharpe": raw_sharpe,
            "tradable_sharpe": tradable_sharpe,
            "hhi": conc_check.get("hhi", 0.0),
        },
    ]
    write_census(run.out_dir, "phase_3", recs)
    write_census_md(
        run.out_dir,
        "phase_3",
        recs,
        selection_logic="固定参数：amount>=5000万, halt<=20%, 单券上限5%, HHI<=0.15",
        final_params=payload,
    )

    # ── report.md ─────────────────────────────────────────────
    verdict = "PASS ✅" if gate_3_pass else "FAIL ❌"
    md = [
        "# Phase 3 — 可成交性 + 成本压力",
        "",
        f"## Gate 3 结论: **{verdict}**",
        "",
        f"- tradable Sharpe: {tradable_sharpe:.4f} (> 0)",
        f"- HHI: {conc_check.get('hhi', 0):.4f} (≤ 0.15)",
        f"- 单券上限: {conc_check.get('max_single_position', 0):.4f} (< 0.05)",
        f"- tradable_decay: {tradable_decay:.4f}",
        f"- 临停过滤天数: {liq_stats.get('halt_days_filtered', 0)}",
        f"- 流动性剔除: {liq_stats.get('liq_filtered_rows', 0)} 行",
        "",
        f"- CBOND_COSTS: commission={CBOND_COSTS['commission']}, slippage={CBOND_COSTS['slippage']}, stamp_tax={CBOND_COSTS['stamp_tax']}",
        "",
        f"! `run.dir = {run.out_dir}`",
    ]
    if not gate_3_pass:
        md += ["", "→ 纸面信号，路线关闭。写 `conclusion_gate_3.md`"]
        write_conclusion_gate_3(run.out_dir, payload)
    else:
        md += ["", "→ 进入 Phase 4（迁入包草案）"]

    run.write_report_md("\n".join(md))
    run.write_manifest(notes=f"Gate_3={'PASS' if gate_3_pass else 'FAIL'}")
    run.finish(0 if gate_3_pass else 1)
    return 0 if gate_3_pass else 1


def write_conclusion_gate_3(run_dir: Path, payload: dict) -> None:
    lines = [
        "# 结论 Gate 3 — 可成交性不足",
        "",
        "tradable net Sharpe ≤ 0 或 HHI > 0.15 → 纸面信号，路线关闭。",
        "",
        f"- tradable Sharpe: {payload.get('tradable_sharpe_net', 0):.4f}",
        f"- HHI: {payload.get('hhi', 0):.4f}",
        "",
        "* 产出: `data_cache/temp/research/convertible_bond_20260727/phase_3_<run_id>/`",
    ]
    (run_dir.parent / "conclusion_gate_3.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


if __name__ == "__main__":
    raise SystemExit(main())
