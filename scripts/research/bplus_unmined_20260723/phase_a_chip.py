"""Phase A — 筹码分布 (chip_*) 重复度检查。

对应方案: docs/research/bplus_unmined_directions_20260723.md §1.2

检查 chip_asr / chip_cyqk_c / chip_ckdw / chip_prp 与 cgo_capital_gain_overhang
(已迁准入侧) 的截面 Spearman 相关。

Kill 规则: 任意一对 |Spearman| >= 0.6 → Kill。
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

TARGET_FACTORS = ["chip_asr", "chip_cyqk_c", "chip_ckdw", "chip_prp"]
REFERENCE_FACTORS = ["cgo_capital_gain_overhang"]
UNIVERSE = "hs300_top100"
UNIVERSE_SIZE = 100
START = DEFAULT_START
END = DEFAULT_END


def build_universe() -> list[str]:
    """HS300 前 N 只 (alpha 序), 缩量避免 chip + CGO 计算耗时。"""
    from _universes import _hs300_symbols

    return _hs300_symbols()[:UNIVERSE_SIZE]


def compute_chip_panels(
    symbols: list[str], end_date: str, logger
) -> dict[str, pd.DataFrame]:
    """用 chip_distribution.compute_chip_panels 跑 batch (输入 2D DataFrame)."""
    from analysis_v2.core import FactorCache
    from analysis_v2.factors.chip_distribution import compute_chip_panels

    cache = FactorCache()
    start = (pd.Timestamp(end_date) - pd.DateOffset(years=8)).strftime("%Y-%m-%d")
    panel = cache.load_market_panel(start, end_date)
    panel_cols_lower = {c.lower() for c in panel["close"].columns}
    keep = [s for s in symbols if s.lower() in panel_cols_lower]
    keep = [s.lower() for s in keep]
    closes = panel["close"].reindex(columns=keep)
    highs = panel["high"].reindex(columns=keep) if "high" in panel else None
    lows = panel["low"].reindex(columns=keep) if "low" in panel else None
    vols = panel["volume"].reindex(columns=keep) if "volume" in panel else None
    turns = (
        panel["turnover_rate"].reindex(columns=keep)
        if "turnover_rate" in panel
        else None
    )
    if any(x is None for x in (highs, lows, vols, turns)):
        msg = "OHLCV+turnover_rate 不全, 无法跑 chip_distribution"
        raise RuntimeError(msg)

    # compute_chip_panels 直接接 DataFrame, 内部逐 symbol 调 _compute_chip_panel
    out = compute_chip_panels(
        close=closes,
        high=highs,
        low=lows,
        volume=vols,
        turnover=turns,
        symbols=list(closes.columns),
    )
    for k in list(out.keys()):
        out[k] = out[k].loc[:end_date]
    logger.info("  chip panels: %s", {k: v.shape for k, v in out.items()})
    return out


def main() -> int:
    run = RunContext.create("research", "phase_a_chip")
    logger = setup_logging("phase_a_chip", run.log_path)
    logger.info("Phase A: 筹码分布 chip_* 重复度检查")
    logger.info("run dir: %s", run.out_dir)

    try:
        symbols = build_universe()
        logger.info("universe=%s n=%d", UNIVERSE, len(symbols))
        if len(symbols) > 200:
            logger.warning("universe 大, chip + CGO 现场算可能慢 (>10min)")

        from analysis_v2.core import FactorCache

        cache = FactorCache()

        # 1) 算 chip_*
        target_panels = compute_chip_panels(symbols, END, logger)

        # 2) 加载参考因子 (CGO 现场算, 其它缓存读)
        ref_panels: dict[str, pd.DataFrame] = {}
        for name in REFERENCE_FACTORS:
            if name == "cgo_capital_gain_overhang":
                try:
                    from _compute_helpers import compute_cgo_batch

                    sym_lc = [s.lower() for s in symbols]
                    start_dt = (pd.Timestamp(END) - pd.DateOffset(years=8)).strftime(
                        "%Y-%m-%d"
                    )
                    p = compute_cgo_batch(sym_lc, END, start_dt, window=100)
                    if p.empty:
                        logger.info("ref %s: empty (on-the-fly)", name)
                        continue
                    ref_panels[name] = p
                    logger.info("ref %s: panel %s (on-the-fly)", name, p.shape)
                except Exception as e:
                    logger.warning("ref %s on-the-fly failed: %s", name, e)
                continue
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
            corr_df = corr_df.sort_values(
                "mean", key=lambda s: s.abs(), ascending=False
            )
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
            "direction": "chip_distribution",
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
        md.append("# Phase A — 筹码分布 chip_* 重复度检查")
        md.append("")
        md.append("- **方向**: 筹码分布 (ASR/CYQK_C/CKDW/PRP) — 代理版")
        md.append("- **方案**: docs/research/bplus_unmined_directions_20260723.md §1.2")
        md.append(f"- **Universe**: {UNIVERSE} (n={len(symbols)})")
        md.append(f"- **Range**: {START} ~ {END}")
        md.append(f"- **Kill 阈值**: |Spearman| >= {KILL_RHO}")
        md.append("")
        md.append(
            f"## 决策: {'**Kill**' if decision['kill'] else '**通过 → 进 Phase B**'}"
        )
        md.append("")
        md.append(f"- 触发: {decision.get('trigger') or '无'}")
        md.append(f"- 最大 |rho|: {max_abs_rho:.3f} ({max_pair[0]} vs {max_pair[1]})")
        md.append(f"- 备注: {decision.get('reason', '')}")
        md.append("")
        md.append("## 目标因子 (chip_*)")
        md.append("")
        md.append("| 因子 | 数据可得 |")
        md.append("|---|---|")
        for n in TARGET_FACTORS:
            avail = "✓" if n in target_panels else "✗"
            md.append(f"| {n} | {avail} |")
        md.append("")
        md.append("## 参考因子 (CGO 持仓成本族)")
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
        logger.exception("phase_a_chip failed")
        run.write_result_json(
            {
                "phase": "A",
                "direction": "chip_distribution",
                "kill": False,
                "error": str(e),
            }
        )
        run.write_manifest(args=sys.argv[1:], notes=f"error: {e}")
        run.finish(1)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
