"""Phase A — CPV (价量相关) 重复度检查。

对应方案: docs/research/bplus_unmined_directions_20260723.md §1.3

检查 CPV 因子 (cpv_pv_corr 等价) 与已迁 pv 价量相关族
(prod_pv_neg_corr_10d / corr_close_turnover / prod_pv_anomaly_std)
的截面 Spearman 相关。

Kill 规则: 任意一对 |Spearman| >= 0.6 → Kill。
结论模板: "CPV 已由 pv 价量相关族代表, 无需新卡"。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _shared import (
    DEFAULT_END,
    DEFAULT_START,
    KILL_RHO,
    RunContext,
    decide_kill,
    panel_rank_corr,
    setup_logging,
)

# 目标 (CPV 族, 已迁或可现场算)
TARGET_FACTORS = [
    "cpv_pv_corr",          # 已迁: 20d close-volume 相关
    "cpv_pv_corr_5d",       # 现场算 5d (短窗口口径)
    "cpv_pv_corr_10d",      # 现场算 10d
]

# 参考 (已迁准入侧 pv 价量相关族)
REFERENCE_FACTORS = [
    "prod_pv_neg_corr_10d",
    "corr_close_turnover",
    "prod_pv_anomaly_std",
    "prod_delta_pv_neg_corr",
    "prod_indneut_pv_neg_corr",
]

UNIVERSE = "hs300"
START = DEFAULT_START
END = DEFAULT_END


def build_universe() -> list[str]:
    """HS300 latest snapshot."""
    from _universes import _hs300_symbols
    return _hs300_symbols()


def compute_pv_corr(closes: pd.DataFrame, vols: pd.DataFrame, window: int) -> pd.DataFrame:
    """向量化 rolling corr(close, volume) over `window` days, 返回 panel."""
    # 同 BasePVCorrFactor._compute_pv_corr 用 levels (use_returns=False)
    out = pd.DataFrame(index=closes.index, columns=closes.columns, dtype=float)
    for col in closes.columns:
        c = closes[col]
        v = vols[col]
        out[col] = c.rolling(window, min_periods=window).corr(v)
    return out


def compute_target_panels(symbols: list[str], end_date: str, logger) -> dict[str, pd.DataFrame]:
    from analysis_v2.core import FactorCache
    cache = FactorCache()
    start = (pd.Timestamp(end_date) - pd.DateOffset(years=8)).strftime("%Y-%m-%d")
    panel = cache.load_market_panel(start, end_date)
    panel_cols_lower = {c.lower() for c in panel["close"].columns}
    keep = [s for s in symbols if s.lower() in panel_cols_lower]
    keep = [s.lower() for s in keep]
    closes = panel["close"].reindex(columns=keep)
    vols = panel["volume"].reindex(columns=keep) if "volume" in panel else None
    if vols is None:
        raise RuntimeError("volume 缺失, 无法算 CPV")
    out: dict[str, pd.DataFrame] = {}
    for w in (5, 10):
        name = f"cpv_pv_corr_{w}d"
        out[name] = compute_pv_corr(closes, vols, w).loc[:end_date]
    logger.info("  computed panels: %s", {k: v.shape for k, v in out.items()})
    return out


def main() -> int:
    run = RunContext.create("research", "phase_a_cpv")
    logger = setup_logging("phase_a_cpv", run.log_path)
    logger.info("Phase A: CPV 价量相关 重复度检查")
    logger.info("run dir: %s", run.out_dir)

    try:
        symbols = build_universe()
        logger.info("universe=%s n=%d", UNIVERSE, len(symbols))

        from analysis_v2.core import FactorCache
        cache = FactorCache()

        # 1) 目标因子: cpv_pv_corr (cached) + 现场算 5d/10d
        target_panels: dict[str, pd.DataFrame] = {}
        try:
            cached = cache.get("cpv_pv_corr", START, END)
            if not cached.empty:
                target_panels["cpv_pv_corr"] = cached
                logger.info("ref cpv_pv_corr: panel %s", cached.shape)
        except Exception as e:
            logger.warning("cpv_pv_corr cache load failed: %s", e)
        target_panels.update(compute_target_panels(symbols, END, logger))

        # 2) 参考因子 (已迁 pv 价量相关族)
        ref_panels: dict[str, pd.DataFrame] = {}
        for name in REFERENCE_FACTORS:
            try:
                p = cache.get(name, START, END)
                if p.empty:
                    logger.info("ref %s: empty", name)
                    continue
                ref_panels[name] = p
                logger.info("ref %s: panel %s", name, p.shape)
            except Exception as e:
                logger.warning("ref %s failed: %s", name, e)

        # 3) Spearman 相关
        rows = []
        max_abs_rho = 0.0
        max_pair = ("", "")
        for tname, tpanel in target_panels.items():
            if tpanel.empty:
                continue
            for rname, rpanel in ref_panels.items():
                if rpanel.empty:
                    continue
                stats = panel_rank_corr(tpanel, rpanel)
                rows.append({"target": tname, "ref": rname, **stats})
                if np.isfinite(stats["mean"]) and abs(stats["mean"]) > max_abs_rho:
                    max_abs_rho = abs(stats["mean"])
                    max_pair = (tname, rname)

        corr_df = pd.DataFrame(rows)
        if not corr_df.empty:
            corr_df = corr_df.sort_values("mean", key=lambda s: s.abs(),
                                          ascending=False)
        corr_path = run.out_dir / "rank_correlation.csv"
        corr_df.to_csv(corr_path, index=False)

        # 4) Kill 决策
        if not rows:
            decision = decide_kill(float("nan"), float("nan"))
            decision["reason"] = "no_correlation_computed"
        else:
            worst = corr_df.iloc[0]
            decision = decide_kill(float(worst["mean"]), float(worst["median_abs"]))
            decision["reason"] = (
                f"worst pair {max_pair[0]} vs {max_pair[1]} "
                f"mean={worst['mean']:.3f} median_abs={worst['median_abs']:.3f}"
            )

        result = {
            "phase": "A",
            "direction": "cpv",
            "kill": decision["kill"],
            "trigger": decision.get("trigger"),
            "max_abs_rho": max_abs_rho,
            "max_pair": list(max_pair),
            "KILL_RHO": KILL_RHO,
            "universe": UNIVERSE,
            "n_universe": len(symbols),
            "range": {"start": START, "end": END},
            "n_targets": len(target_panels),
            "n_refs": len(ref_panels),
            "rank_corr": corr_df.to_dict(orient="records"),
            "decision_reason": decision.get("reason", ""),
        }
        run.write_result_json(result)

        md = []
        md.append("# Phase A — CPV 价量相关 重复度检查")
        md.append("")
        md.append("- **方向**: CPV (close-volume rolling corr)")
        md.append("- **方案**: docs/research/bplus_unmined_directions_20260723.md §1.3")
        md.append(f"- **Universe**: {UNIVERSE} (n={len(symbols)})")
        md.append(f"- **Range**: {START} ~ {END}")
        md.append(f"- **Kill 阈值**: |Spearman| >= {KILL_RHO}")
        md.append("")
        md.append(f"## 决策: {'**Kill**' if decision['kill'] else '**通过 → 进 Phase B**'}")
        md.append("")
        md.append(f"- 触发: {decision.get('trigger') or '无'}")
        md.append(f"- 最大 |rho|: {max_abs_rho:.3f} ({max_pair[0]} vs {max_pair[1]})")
        md.append(f"- 备注: {decision.get('reason', '')}")
        md.append("")
        md.append("## 目标因子 (CPV 族)")
        md.append("")
        md.append("| 因子 | 数据可得 |")
        md.append("|---|---|")
        for n in TARGET_FACTORS:
            avail = "✓" if n in target_panels else "✗"
            md.append(f"| {n} | {avail} |")
        md.append("")
        md.append("## 参考因子 (pv 价量相关族)")
        md.append("")
        md.append("| 因子 | 数据可得 |")
        md.append("|---|---|")
        for n in REFERENCE_FACTORS:
            avail = "✓" if n in ref_panels else "✗"
            md.append(f"| {n} | {avail} |")
        md.append("")
        md.append("## 截面 Spearman 秩相关")
        md.append("")
        md.append("| target | ref | mean | median | median_abs | std | n_dates |")
        md.append("|---|---|---:|---:|---:|---:|---:|")
        for _, r in corr_df.iterrows():
            md.append(
                f"| {r['target']} | {r['ref']} | {r['mean']:.3f} | "
                f"{r['median']:.3f} | {r['median_abs']:.3f} | {r['std']:.3f} | "
                f"{int(r['n_dates'])} |"
            )
        md.append("")
        md.append(f"输出: `{corr_path}`")
        md.append("")
        run.write_report_md(chr(10).join(md))
        run.write_manifest(args=sys.argv[1:], notes=str(result["kill"]))
        run.finish(0)
        logger.info("decision: kill=%s max_abs_rho=%.3f", decision["kill"], max_abs_rho)
        return 0
    except Exception as e:
        logger.exception("phase_a_cpv failed")
        run.write_result_json({"phase": "A", "direction": "cpv",
                               "kill": False, "error": str(e)})
        run.write_manifest(args=sys.argv[1:], notes=f"error: {e}")
        run.finish(1)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
