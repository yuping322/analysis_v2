"""Phase A — salience_str 重复度检查。

对应方案: docs/research/bplus_unmined_directions_20260723.md §1.1

检查 salience_str_20d / salience_str_5d 与短反转族
(clo_5d_60d / reverse_1m / return_max_1m) 的截面 Spearman 相关。

Kill 规则: 任意一对 |Spearman| >= 0.6 → Kill 整个方向。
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

# 目标因子 (待检查) — salience_str 显式族
TARGET_FACTORS = [
    ("salience_str_20d", "analysis_v2.factors.salience_str.SalienceSTR20dFactor", 20),
    ("salience_str_5d", "analysis_v2.factors.salience_str.SalienceSTR5dFactor", 5),
]

# 参考因子 (已迁准入侧) — 短反转族
REFERENCE_FACTORS = [
    "clo_5d_60d",  # 5/60 日均线对比短反转
    "reverse_1m",  # 1 个月反转
    "return_max_1m",  # 1 个月最大收益 (极端反转)
]

UNIVERSE = "hs300"
START = DEFAULT_START
END = DEFAULT_END


def build_universe() -> list[str]:
    """HS300 latest snapshot."""
    from _universes import _hs300_symbols

    return _hs300_symbols()


def compute_target(
    qualified_name: str, symbols: list[str], end_date: str, logger
) -> pd.DataFrame:
    """调用目标因子的 compute_batch, 加载 OHLCV 全截面后算 STR 面板。"""
    import importlib

    mod_name, cls_name = qualified_name.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)

    # 用 data_source 拿每日 OHLCV (走 cache, 不打网络)
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    start = (pd.Timestamp(end_date) - pd.DateOffset(years=8)).strftime("%Y-%m-%d")
    panel = cache.load_market_panel(start, end_date)
    panel_cols_lower = {c.lower() for c in panel["close"].columns}
    sym_lc = [s.lower() for s in symbols if s.lower() in panel_cols_lower]
    closes = panel["close"].reindex(columns=sym_lc).dropna(how="all", axis=1)
    if closes.shape[1] < 50:
        raise RuntimeError(f"universe too small after OHLCV filter: {closes.shape[1]}")

    # 直接调模块级函数 compute_str_panel (避免 compute_batch 的 N 次 API)
    from analysis_v2.factors.salience_str import compute_str_panel

    pct = closes.pct_change()
    pct = pct.dropna(how="all")
    window = int(cls._window)
    str_panel = compute_str_panel(pct, window=window)
    str_panel = str_panel.loc[:end_date]
    logger.info("  %s: panel %s, window=%d", qualified_name, str_panel.shape, window)
    return str_panel


def main() -> int:
    run = RunContext.create("research", "phase_a_salience")
    logger = setup_logging("phase_a_salience", run.log_path)
    logger.info("Phase A: salience_str 重复度检查")
    logger.info("run dir: %s", run.out_dir)

    try:
        symbols = build_universe()
        logger.info("universe=%s n=%d", UNIVERSE, len(symbols))

        from analysis_v2.core import FactorCache

        cache = FactorCache()

        # 1) 计算目标因子
        target_panels: dict[str, pd.DataFrame] = {}
        for name, qualified, _ in TARGET_FACTORS:
            try:
                target_panels[name] = compute_target(qualified, symbols, END, logger)
            except Exception as e:
                logger.warning("skip %s: %s", name, e)
                target_panels[name] = pd.DataFrame()

        # 2) 加载参考因子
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

        # 3) 计算 Spearman 相关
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
            # 找 target × ref 中最相关的 (median_abs 也参与决策)
            worst = corr_df.iloc[0]
            decision = decide_kill(float(worst["mean"]), float(worst["median_abs"]))
            decision["reason"] = (
                f"worst pair {max_pair[0]} vs {max_pair[1]} "
                f"mean={worst['mean']:.3f} median_abs={worst['median_abs']:.3f}"
            )

        result = {
            "phase": "A",
            "direction": "salience_str",
            "kill": decision["kill"],
            "trigger": decision.get("trigger"),
            "max_abs_rho": max_abs_rho,
            "max_pair": list(max_pair),
            "KILL_RHO": KILL_RHO,
            "universe": UNIVERSE,
            "n_universe": len(symbols),
            "range": {"start": START, "end": END},
            "n_targets": len(
                [
                    t
                    for t in TARGET_FACTORS
                    if not target_panels.get(t[0], pd.DataFrame()).empty
                ]
            ),
            "n_refs": len(ref_panels),
            "rank_corr": corr_df.to_dict(orient="records"),
            "decision_reason": decision.get("reason", ""),
        }
        run.write_result_json(result)

        # Markdown 报告
        md_lines = [
            "# Phase A — salience_str 重复度检查",
            "",
            "- **方向**: salience_str (凸显理论STR因子)",
            "- **方案**: docs/research/bplus_unmined_directions_20260723.md §1.1",
            f"- **Universe**: {UNIVERSE} (n={len(symbols)})",
            f"- **Range**: {START} ~ {END}",
            f"- **Kill 阈值**: |Spearman| >= {KILL_RHO}",
            "",
            f"## 决策: {'**Kill**' if decision['kill'] else '**通过 → 进 Phase B**'}",
            "",
            f"- 触发: {decision.get('trigger') or '无'}",
            f"- 最大 |rho|: {max_abs_rho:.3f} ({max_pair[0]} vs {max_pair[1]})",
            f"- 备注: {decision.get('reason', '')}",
            "",
            "## 目标因子",
            "",
            "| 因子 | 实现 |",
            "|---|---|",
        ]
        for n, q, w in TARGET_FACTORS:
            md_lines.append(f"| {n} | `{q}` (window={w}) |")
        md_lines += [
            "",
            "## 参考因子 (短反转族)",
            "",
            "| 因子 | 数据可得 |",
            "|---|---|",
        ]
        for n in REFERENCE_FACTORS:
            avail = "✓" if n in ref_panels else "✗"
            md_lines.append(f"| {n} | {avail} |")

        md_lines += [
            "",
            "## 截面 Spearman 秩相关",
            "",
            "| target | ref | mean | median | median_abs | std | n_dates |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for _, r in corr_df.iterrows():
            md_lines.append(
                f"| {r['target']} | {r['ref']} | {r['mean']:.3f} | "
                f"{r['median']:.3f} | {r['median_abs']:.3f} | {r['std']:.3f} | "
                f"{int(r['n_dates'])} |"
            )
        md_lines += [
            "",
            f"输出: `{corr_path}`",
            "",
        ]
        run.write_report_md(chr(10).join(md_lines))
        run.write_manifest(args=sys.argv[1:], notes=str(result["kill"]))
        run.finish(0 if decision["kill"] else 0)  # 两种结局 exit 0
        logger.info("decision: kill=%s max_abs_rho=%.3f", decision["kill"], max_abs_rho)
        return 0
    except Exception as e:
        logger.exception("phase_a_salience failed")
        run.write_result_json(
            {"phase": "A", "direction": "salience_str", "kill": False, "error": str(e)}
        )
        run.write_manifest(args=sys.argv[1:], notes=f"error: {e}")
        run.finish(1)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
