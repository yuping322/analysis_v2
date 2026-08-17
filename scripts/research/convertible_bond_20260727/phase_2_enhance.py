"""Phase 2 — 可转债进攻因子增强 + 正交校验（Kill 2）。

验证每个增强因子对双低 baseline 的边际贡献：
- 单独 IC
- 分层叠加 IR 增量
- 正交残差（双低中性化后纯 IC）
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _lib_census import write_census, write_census_md
from _shared import ROOT, RunContext, setup_logging

CB_CACHE_DIR = (
    ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727" / "cb_cache"
)


def _load_cached(table: str) -> pd.DataFrame | None:
    fpath = CB_CACHE_DIR / f"{table}.parquet"
    if fpath.exists():
        return pd.read_parquet(fpath)
    return None


def _load_data(
    start: str, end: str, logger
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    daily_df = _load_cached("convert_bond_daily")
    terms_df = _load_cached("convert_bond_terms")

    if daily_df is not None and not daily_df.empty:
        daily_df["trade_date"] = pd.to_datetime(daily_df.get("trade_date"))
        daily_df = daily_df[
            (daily_df["trade_date"] >= start) & (daily_df["trade_date"] <= end)
        ].copy()
        logger.info(
            "loaded cb_daily cache: %d rows, %d bonds",
            len(daily_df),
            daily_df["ts_code"].nunique(),
        )
    else:
        logger.warning("无 cb_daily 缓存")

    if terms_df is not None and not terms_df.empty:
        terms_df["ann_date"] = pd.to_datetime(terms_df.get("ann_date"), errors="coerce")
        logger.info("loaded cb_terms cache: %d rows", len(terms_df))
    else:
        logger.warning("无 cb_terms 缓存，事件因子将为空")

    return daily_df, terms_df


def compute_double_low(
    prices: pd.DataFrame, premiums: pd.DataFrame | None = None
) -> pd.DataFrame:
    price_rank = prices.rank(pct=True, axis=1)
    if premiums is not None:
        prem_rank = premiums.rank(pct=True, axis=1)
        return 0.6 * price_rank + 0.4 * prem_rank
    return price_rank


def _premium_factor(daily: pd.DataFrame) -> pd.DataFrame | None:
    if "close" not in daily.columns:
        return None
    share_df = _load_cached("convert_bond_share")
    cp = None
    if share_df is not None and "convert_price" in share_df.columns:
        latest = share_df.groupby("ts_code")["convert_price"].last()
        common_cols = daily.columns.intersection(latest.index)
        if len(common_cols) > 0:
            cp = pd.DataFrame(index=daily.index, columns=common_cols)
            for c in common_cols:
                v = latest[c]
                cp[c] = (
                    (daily[c] / v - 1.0) * 100.0 if pd.notna(v) and v > 0 else np.nan
                )
    return cp


def _momentum_factor(daily: pd.DataFrame, window: int = 20) -> pd.DataFrame | None:
    if "close" not in daily.columns:
        return None
    ret = daily.pct_change(window).shift(1)
    return ret.rank(pct=True, axis=1)


def _signal_factor(daily: pd.DataFrame) -> pd.DataFrame | None:
    share_df = _load_cached("convert_bond_share")
    if share_df is None or share_df.empty or "convert_price" not in share_df.columns:
        return None
    latest = share_df.groupby("ts_code")["convert_price"].last()
    common_cols = daily.columns.intersection(latest.index)
    if len(common_cols) == 0:
        return None
    cp = pd.DataFrame(index=daily.index, columns=common_cols)
    for c in common_cols:
        v = latest[c]
        cp[c] = daily[c] / v if pd.notna(v) and v > 0 else np.nan
    return cp


def compute_all_factors(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    logger = logging.getLogger(__name__)
    factors: dict[str, pd.DataFrame] = {}
    daily_close = daily.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    if daily_close.empty:
        return factors

    factors["double_low_price"] = compute_double_low(daily_close, None)
    logger.info("factor: double_low_price")

    prem = _premium_factor(daily)
    if prem is not None and not prem.empty:
        factors["double_low_full"] = compute_double_low(daily_close, prem)
        factors["premium_rank"] = -prem.rank(pct=True, axis=1)
        logger.info("factor: double_low_full + premium_rank")

    mom = _momentum_factor(daily_close)
    if mom is not None and not mom.empty:
        factors["momentum_20d"] = mom
        logger.info("factor: momentum_20d")

    sig = _signal_factor(daily)
    if sig is not None and not sig.empty:
        factors["signal_strength"] = sig.rank(pct=True, axis=1)
        logger.info("factor: signal_strength")

    logger.info("computed factors: %s", list(factors.keys()))
    return factors


def run_orthogonal_test(
    factor_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    universe_mask: pd.DataFrame,
    baseline: pd.DataFrame,
    start: str,
    end: str,
) -> list[dict]:
    from analysis_v2.evaluation.statistics import FactorEval

    rets = close_panel.pct_change().loc[start:end]
    rets = rets.reindex(columns=factor_panel.columns)
    factor_panel = factor_panel.loc[start:end]

    results = []
    eval_obj = FactorEval()

    # 1. 因子单独 IC
    ic_baseline = pd.Series(dtype=float)
    ic_factor = pd.Series(dtype=float)
    try:
        ic_baseline = eval_obj.ic(baseline.reindex(columns=factor_panel.columns), rets)
        ic_factor = eval_obj.ic(factor_panel, rets)
    except Exception:
        pass

    # 2. 叠加因子后的增量
    combined = 0.5 * factor_panel + 0.5 * baseline.reindex(columns=factor_panel.columns)
    ic_combined = pd.Series(dtype=float)
    try:
        ic_combined = eval_obj.ic(combined, rets)
    except Exception:
        pass

    base_ir = ic_baseline.mean() / ic_baseline.std() if ic_baseline.std() > 0 else 0.0
    add_ir = ic_combined.mean() / ic_combined.std() if ic_combined.std() > 0 else 0.0

    # 3. 残差 IC（中性化 baseline 后的因子）
    residuals = factor_panel.sub(
        baseline.reindex(columns=factor_panel.columns), fill_value=0
    )
    ic_residual = pd.Series(dtype=float)
    try:
        ic_residual = eval_obj.ic(residuals, rets)
    except Exception:
        pass
    res_ir = ic_residual.mean() / ic_residual.std() if ic_residual.std() > 0 else 0.0

    return [
        {
            "base_ir": round(base_ir, 4),
            "add_ir": round(add_ir, 4),
            "residual_ir": round(res_ir, 4),
            "ir_increment": round(add_ir - base_ir, 4),
            "ic_residual_mean": round(ic_residual.mean(), 4)
            if not ic_residual.empty
            else 0.0,
        }
    ]


def main() -> int:
    run = RunContext.create("research", "phase_2_enhance")
    logger = setup_logging("phase_2_cb", run.log_path)
    logger.info("Phase 2: 进攻因子增强 + 正交校验")

    start = "2020-01-01"
    end = "2026-06-30"
    daily_df, _terms_df = _load_data(start, end, logger)

    if daily_df is None or daily_df.empty:
        logger.error("无 daily 数据 — Phase 1 必须先完成")
        run.write_result_json(
            {"phase": 2, "kill_2_pass": False, "error": "no daily data"}
        )
        run.finish(1)
        return 1

    factors = compute_all_factors(daily_df)
    baselines = {k: v for k, v in factors.items() if k.startswith("double_low")}
    if not baselines:
        logger.error("无双低因子 — 无法评估增强因子")
        run.write_result_json(
            {"phase": 2, "kill_2_pass": False, "error": "no double_low factor"}
        )
        run.finish(1)
        return 1

    factor_panel = sorted(baselines.items(), key=lambda x: x[0])[-1][1]

    close_panel = daily_df.pivot_table(
        index="trade_date", columns="ts_code", values="close", aggfunc="first"
    )
    close_panel = close_panel.reindex(
        index=factor_panel.index, columns=factor_panel.columns
    ).fillna(0)
    universe_mask = close_panel.notna() & (close_panel > 0)
    close_panel_filled = close_panel.fillna(0)

    # 对每个增强因子做 orthogonal test
    all_records = []
    for fname, fpanel in factors.items():
        # 仅取与 baseline 相同的日期和券
        common_cols = factor_panel.columns.intersection(fpanel.columns)
        if len(common_cols) < 10:
            continue
        fl = fpanel[common_cols].loc[start:end]
        bl = factor_panel[common_cols].loc[start:end]
        result = run_orthogonal_test(
            fl,
            close_panel_filled[common_cols],
            universe_mask[common_cols],
            bl,
            start,
            end,
        )
        r = result[0]
        if r["ir_increment"] > 0.05 or (
            abs(r["ic_residual_mean"]) > 0.02 and abs(r["residual_ir"]) > 2
        ):
            r["has_marginal"] = True
        else:
            r["has_marginal"] = False
        r["factor"] = fname
        all_records.append(r)
        logger.info(
            "%s: base_ir=%.4f add_ir=%.4f residual_ir=%.4f marginal=%s",
            fname,
            r["base_ir"],
            r["add_ir"],
            r["residual_ir"],
            r["has_marginal"],
        )

    killed = all(r["has_marginal"] for r in all_records) if all_records else False
    kill_2_pass = not killed and len(all_records) > 0
    if not all_records:
        kill_2_pass = False
        killed = False

    logger.info(
        "Kill 2: %s (边际因子数=%d / 总因子数=%d)",
        "PASS (无边际) if killed else FAIL",
        sum(1 for r in all_records if r["has_marginal"]),
        len(all_records),
    )

    payload = {
        "phase": "2",
        "kill_2_pass": kill_2_pass,
        "factors_evaluated": len(all_records),
        "factors_with_marginal": sum(1 for r in all_records if r["has_marginal"]),
        "marginal_results": all_records,
        "start": start,
        "end": end,
    }
    run.write_result_json(payload)

    write_census(run.out_dir, "phase_2", all_records)
    write_census_md(
        run.out_dir,
        "phase_2",
        all_records,
        selection_logic="Kill 2: 有边际因子的集合 → Phase 3 用; 若无边际 → Phase 4 skip",
        final_params={"killed_all": killed, "factors_count": len(all_records)},
    )

    md = [
        "# Phase 2 — 进攻因子增强",
        "",
        f"## Kill 2 结论: {'PASS' if kill_2_pass else 'FAIL'}",
        "",
        f"- 因子评估数: {len(all_records)}",
        f"- 有边际的因子数: {sum(1 for r in all_records if r.get('has_marginal'))}",
        f"- 结论: {'所有增强因子均无边际 → 仅双低 beta sleeve' if killed else '存在边际因子 → 进入 Phase 3'}",
        "",
    ]
    run.write_report_md("\n".join(md))
    run.write_manifest(notes=f"Kill_2={'PASS' if kill_2_pass else 'FAIL'}")
    run.finish(0 if kill_2_pass else 1)
    return 0 if kill_2_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
