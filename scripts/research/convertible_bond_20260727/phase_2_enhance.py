"""Phase 2 — 可转债进攻因子增强 + 正交校验（Kill 2）。

验证每个增强因子对双低 baseline 的边际贡献：
- 单独 IC
- 分层叠加 IR 增量
- 正交残差（双低中性化后纯 IC）

判定阈值（任意一条满足即认为有边际）：
- 分层叠加 IR 增量 > 0.05
- 双低中性化后 |IC| > 0.02 且 t-stat > 2

Kill 2: 所有增强相对双低无边际 → 只保留双低作 beta sleeve

输出: data_cache/temp/research/convertible_bond_20260727/phase_2_<run_id>/
  - result.json
  - report.md
  - manifest.json
  - trial_census/phase_2_census.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import RunContext, setup_logging


def _load_data(
    start: str, end: str, logger
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    from analysis_v2.data.router import AutoDataSource

    ds = AutoDataSource()
    daily_df = None
    try:
        daily_df = ds.read_table(
            "convert_bond_daily",
            partition_by="trade_date",
            partition_value=end,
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
            logger.info("fallback cb_daily.parquet: %d rows", len(daily_df))

    terms_df = None
    try:
        terms_df = ds.read_table(
            "convert_bond_terms",
            partition_by="ann_date",
            partition_value=end,
        )
    except Exception:
        logger.warning("无法读取 convert_bond_terms — 事件因子将为空")

    return daily_df, terms_df


def _compute_premium_rank(daily: pd.DataFrame) -> pd.DataFrame | None:
    """溢价率截面排名（越高越好 → 翻转后越低越好）。"""
    if "close" not in daily.columns or "conv_price_pit" not in daily.columns:
        return None
    premium = (daily["close"] / daily["conv_price_pit"] - 1.0) * 100.0
    wide_prem = daily.pivot_table(
        index="trade_date",
        columns="ts_code",
        values="close",
        aggfunc="first",
    )
    wide_prem = pd.DataFrame(
        index=wide_prem.index,
        columns=wide_prem.columns,
        dtype=float,
    )
    for dt in daily["trade_date"].unique():
        row = premium[daily["trade_date"] == dt]
        wide_prem.loc[dt] = row.values
    return wide_prem


def _compute_underlying_momentum(daily: pd.DataFrame) -> pd.DataFrame | None:
    """正股 60日动量（需要 underlying_close）。"""
    if "underlying_close" not in daily.columns:
        if "conv_price_pit" in daily.columns:
            daily = daily.copy()
            daily["underlying_close"] = daily["conv_price_pit"] * daily["close"] / 100.0
        else:
            return None
    return daily.pivot_table(
        index="trade_date",
        columns="ts_code",
        values="underlying_close",
        aggfunc="first",
    ).diff(60)


def _neutralize_by_double_low(
    factor: pd.DataFrame,
    double_low: pd.DataFrame,
) -> pd.DataFrame:
    """双低中性化：正交残差 = factor − reg(factor ~ double_low)。"""
    residual = pd.DataFrame(index=factor.index, columns=factor.columns, dtype=float)
    for dt in factor.index:
        if dt not in double_low.index:
            continue
        row_f = factor.loc[dt].dropna()
        row_dl = double_low.loc[dt].dropna()
        syms = row_f.index.intersection(row_dl.index)
        if len(syms) < 5:
            continue
        x = row_dl.loc[syms].values
        y = row_f.loc[syms].values
        idx = np.isfinite(x) & np.isfinite(y)
        if idx.sum() < 5:
            continue
        try:
            slope, intercept, _, _, _ = stats.linregress(x[idx], y[idx])
            residual.loc[dt, syms] = y[idx] - (slope * x[idx] + intercept)
        except Exception:
            pass
    return residual


def evaluate_marginal(
    factor_name: str,
    factor_panel: pd.DataFrame,
    double_low: pd.DataFrame,
    close_panel: pd.DataFrame,
    returns: pd.DataFrame,
    logger,
) -> dict[str, Any]:
    """单个因子的边际贡献验证。"""
    from analysis_v2.evaluation.unified import FactorEval

    eval_obj = FactorEval()
    result: dict[str, Any] = {"factor": factor_name}

    try:
        ic = eval_obj.ic(factor_panel, returns)
        ic_sum = eval_obj.ic_summary(ic)
        result["alone_ic_mean"] = round(float(ic_sum.get("mean_ic", 0)), 4)
        result["alone_ir"] = round(float(ic_sum.get("ir", 0)), 4)
        result["alone_t_stat"] = round(float(ic_sum.get("t_stat", 0)), 4)
    except Exception as e:
        result["alone_error"] = str(e)
        result["alone_ic_mean"] = 0.0
        result["alone_ir"] = 0.0
        result["alone_t_stat"] = 0.0

    try:
        layered_dl = double_low + factor_panel * 0.3
        ic_layered = eval_obj.ic(layered_dl, returns)
        ic_layered_sum = eval_obj.ic_summary(ic_layered)
        layered_ir = float(ic_layered_sum.get("ir", 0))
        baseline_ir = 0.0
        try:
            ic_baseline = eval_obj.ic(double_low, returns)
            ic_sum_base = eval_obj.ic_summary(ic_baseline)
            baseline_ir = float(ic_sum_base.get("ir", 0))
        except Exception:
            pass
        result["layered_ir_delta"] = round(layered_ir - baseline_ir, 4)
    except Exception as e:
        result["layered_error"] = str(e)
        result["layered_ir_delta"] = 0.0

    try:
        residual = _neutralize_by_double_low(factor_panel, double_low)
        ic_resid = eval_obj.ic(residual, returns)
        ic_resid_sum = eval_obj.ic_summary(ic_resid)
        result["residual_ic"] = round(float(ic_resid_sum.get("mean_ic", 0)), 4)
        result["residual_t"] = round(float(ic_resid_sum.get("t_stat", 0)), 4)
    except Exception as e:
        result["residual_error"] = str(e)
        result["residual_ic"] = 0.0
        result["residual_t"] = 0.0

    has_marginal = (
        result.get("layered_ir_delta", 0) > 0.05
        or abs(result.get("residual_ic", 0)) > 0.02
        and result.get("residual_t", 0) > 2
    )
    result["has_marginal"] = has_marginal
    return result


def main() -> int:
    run = RunContext.create("research", "phase_2_enhance")
    logger = setup_logging("phase_2_cb", run.log_path)
    logger.info("Phase 2: 进攻因子增强 + 正交校验")
    logger.info("run dir: %s", run.out_dir)

    start = "2019-01-01"
    end = "2026-06-30"

    daily_df, terms_df = _load_data(start, end, logger)
    if daily_df is None or daily_df.empty:
        payload = {"phase": "2", "kill_2_pass": False, "error": "无 cb_daily"}
        run.write_result_json(payload)
        md_lines = [
            "# Phase 2 — 进攻因子增强",
            "",
            "## Kill 2: **FAIL** ❌",
            "",
            "无 cb_daily 数据。",
        ]
        run.write_report_md("\n".join(md_lines))
        run.write_manifest(notes="Kill_2: fail — no data")
        run.finish(1)
        return 1

    close_panel = daily_df.pivot_table(
        index="trade_date",
        columns="ts_code",
        values="close",
        aggfunc="first",
    )
    close_panel.index = pd.to_datetime(close_panel.index)
    returns = close_panel.pct_change()

    prem_wide = _compute_premium_rank(daily_df)
    price_panel = daily_df.pivot_table(
        index="trade_date",
        columns="ts_code",
        values="close",
        aggfunc="first",
    )
    price_panel.index = pd.to_datetime(price_panel.index)

    double_low = None
    if prem_wide is not None:
        price_rank = price_panel.rank(pct=True, axis=1)
        prem_rank = prem_wide.rank(pct=True, axis=1)
        double_low = 0.6 * price_rank + 0.4 * prem_rank

    if double_low is None or double_low.empty:
        payload = {
            "phase": "2",
            "kill_2_pass": False,
            "error": "无法构建双低 baseline",
        }
        run.write_result_json(payload)
        md_lines = [
            "# Phase 2 — 进攻因子增强",
            "",
            "## Kill 2: **FAIL** ❌",
            "",
            "无法构建双低 baseline。",
        ]
        run.write_report_md("\n".join(md_lines))
        run.write_manifest(notes="Kill_2: fail — no baseline")
        run.finish(1)
        return 1

    factors_to_evaluate: dict[str, pd.DataFrame | None] = {
        "cb_premium_reversal": None,
        "cb_underlying_momentum": _compute_underlying_momentum(daily_df),
    }

    if prem_wide is not None:
        factors_to_evaluate["cb_premium_reversal"] = prem_wide.diff(20).rank(
            pct=True, axis=1
        )

    from _lib_cb_events import compute_down_revision_returns, compute_call_returns

    down_rev = compute_down_revision_returns(terms_df, daily_df)
    call_ev = compute_call_returns(terms_df, daily_df)

    event_factors: dict[str, pd.DataFrame | None] = {}
    if not down_rev.empty:
        for ev_date in down_rev["event_date"].unique():
            mask = down_rev["event_date"] == ev_date
            syms = down_rev.loc[mask, "ts_code"].tolist()
            panel = pd.DataFrame(
                index=pd.to_datetime([ev_date]),
                columns=syms,
                dtype=float,
            )
            panel.loc[0] = -down_rev.loc[mask, "post_ret"].values
            event_factors["cb_event_downrev"] = panel
    if not call_ev.empty:
        for ev_date in call_ev["event_date"].unique():
            mask = call_ev["event_date"] == ev_date
            syms = call_ev.loc[mask, "ts_code"].tolist()
            panel = pd.DataFrame(
                index=pd.to_datetime([ev_date]),
                columns=syms,
                dtype=float,
            )
            panel.loc[0] = call_ev.loc[mask, "post_ret"].values
            event_factors["cb_event_call"] = panel

    all_factors = {**factors_to_evaluate, **event_factors}

    marginal_results: list[dict[str, Any]] = []
    factors_with_marginal: list[str] = []

    for name, fpanel in all_factors.items():
        if fpanel is None or fpanel.empty:
            continue

        common_idx = fpanel.index.intersection(
            close_panel.index.intersection(returns.index)
        )
        if len(common_idx) < 10:
            continue

        f_aligned = fpanel.loc[common_idx]
        r_aligned = returns.loc[common_idx]

        eval_result = evaluate_marginal(
            name,
            f_aligned,
            double_low.loc[common_idx],
            close_panel.loc[common_idx],
            r_aligned,
            logger,
        )
        marginal_results.append(eval_result)
        if eval_result.get("has_marginal"):
            factors_with_marginal.append(name)

    kill_2_pass = len(factors_with_marginal) > 0

    payload = {
        "phase": "2",
        "kill_2_pass": kill_2_pass,
        "factors_with_marginal": factors_with_marginal,
        "marginal_table": {
            r["factor"]: {k: v for k, v in r.items() if k != "factor"}
            for r in marginal_results
        },
        "factors_evaluated": len(marginal_results),
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    from _lib_census import write_census, write_census_md

    recs = [
        {r["factor"]: r.get(k, "") for k in r if k != "factor"}
        for r in marginal_results
    ]
    write_census(run.out_dir, "phase_2", recs)
    write_census_md(
        run.out_dir,
        "phase_2",
        recs,
        selection_logic="Kill 2: 分层叠加 IR 增量 > 0.05 或双低中性化残差 |IC| > 0.02 且 t-stat > 2 → 有边际",
        final_params={
            "factors_with_marginal": factors_with_marginal,
            "kill_2_pass": kill_2_pass,
        },
    )

    verdict = "PASS ✅" if kill_2_pass else "FAIL ❌ (只保留双低)"
    md = [
        "# Phase 2 — 进攻因子增强 + 正交校验",
        "",
        f"## Kill 2 结论: **{verdict}**",
        "",
        f"- 评估因子数: {len(marginal_results)}",
        f"- 有边际因子: {', '.join(factors_with_marginal) if factors_with_marginal else '无'}",
        "",
        "## 边际贡献详情",
        "",
        "| 因子 | 分层IR增量 | 残差IC | 残差t | 单独IC |",
        "|---|---|---|---|---|",
    ]
    for r in marginal_results:
        md.append(
            f"| {r['factor']} "
            f"| {r.get('layered_ir_delta', 0):.4f} "
            f"| {r.get('residual_ic', 0):.4f} "
            f"| {r.get('residual_t', 0):.2f} "
            f"| {r.get('alone_ic_mean', 0):.4f} |"
        )

    md += ["", f"! `run.dir = {run.out_dir}`"]
    if kill_2_pass:
        md += ["", "→ 进入 Phase 3（可成交性 + 成本压力）"]
    else:
        md += [
            "",
            "→ Kill 2: 双低是上限。仍可走 Phase 3 验可成交性，但不进入 Phase 4 迁入包。",
        ]
    run.write_report_md("\n".join(md))
    run.write_manifest(notes=f"Kill_2={'PASS' if kill_2_pass else 'FAIL'}")
    run.finish(0 if kill_2_pass else 1)
    return 0 if kill_2_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
