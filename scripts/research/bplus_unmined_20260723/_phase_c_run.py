"""Phase C — D5 组合可成交性/成本压力快检.

Kill gate (方案 §1.1): 成本 15bp per side 后净 Sharpe < 0 → Kill.
自动处理负 IC 因子: LS 收益取反后评估。
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _compute_helpers import load_market_subset
from _phase_b import forward_returns
from _shared import DEFAULT_END, DEFAULT_START, RunContext, setup_logging
from _universes import _csi1000_symbols

COST_BPS = [0, 15, 30]
ANNUAL_TRADE_DAYS = 242


def ls_portfolio_metrics(
    ls_daily: pd.Series,
    cost_bp_per_side: int,
    holding_days: int,
) -> dict:
    """Compute net long-short metrics after amortizing costs."""
    s = ls_daily.dropna().copy()
    if len(s) < 10:
        return {
            "n": len(s),
            "ann_ret": float("nan"),
            "ann_vol": float("nan"),
            "sharpe": float("nan"),
            "max_dd": float("nan"),
            "hit_rate": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
        }
    cost_per_day = 2 * cost_bp_per_side / 10000 / holding_days
    s_net = s - cost_per_day
    ann_ret = float(s_net.mean() * ANNUAL_TRADE_DAYS)
    ann_vol = float(s_net.std() * np.sqrt(ANNUAL_TRADE_DAYS))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else float("nan")
    cum = (1 + s_net).cumprod()
    running_max = cum.cummax()
    dd = (cum - running_max) / running_max
    max_dd = float(dd.min()) if len(dd) > 0 else float("nan")
    hit_rate = float((s_net > 0).mean())
    from scipy.stats import ttest_1samp

    t_stat, p_val = ttest_1samp(s_net, 0.0)
    return {
        "n": len(s),
        "cost_bp": cost_bp_per_side,
        "ann_ret": round(ann_ret, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4) if np.isfinite(sharpe) else float("nan"),
        "max_dd": round(max_dd, 6) if np.isfinite(max_dd) else float("nan"),
        "hit_rate": round(hit_rate, 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 6),
    }


@dataclasses.dataclass
class PhaseCResult:
    factor: str
    horizon: int
    n_groups: int
    ls_mean_signed: float
    ls_mean_flipped: float
    is_flipped: bool
    paper: dict
    cost_15bp: dict
    cost_30bp: dict
    verdict: str
    kill_reason: str


def run_phase_c(
    direction: str,
    compute: Callable,
    universe: str = "csi1000",
    max_symbols: int | None = None,
    n_groups: int = 10,
) -> int:
    run = RunContext.create("research", f"phase_c_{direction}")
    logger = setup_logging(f"phase_c_{direction}", run.log_path)
    try:
        factory = {"csi1000": _csi1000_symbols}.get(universe)
        symbols = factory()
        if max_symbols is not None:
            symbols = symbols[:max_symbols]
        logger.info("universe=%s n=%d", universe, len(symbols))
        market = load_market_subset(symbols, DEFAULT_START, DEFAULT_END)
        close = market["close"].dropna(how="all", axis=1)
        factors = compute(market)
        returns = forward_returns(close, [5, 10])
        from analysis_v2.evaluation.statistics.facade import FactorEval

        results: list[PhaseCResult] = []
        for name, panel in factors.items():
            logger.info("long_short %s panel=%s", name, panel.shape)
            for horizon in [5, 10]:
                rets = returns[horizon]
                ls = FactorEval.long_short(panel, rets, n_groups=n_groups)
                ls_mean_signed = float(ls.mean())
                is_flipped = ls_mean_signed < 0
                ls_eval = -ls if is_flipped else ls
                ls_mean_flipped = float(ls_eval.mean())

                paper = ls_portfolio_metrics(ls_eval, 0, horizon)
                cost15 = ls_portfolio_metrics(ls_eval, 15, horizon)
                cost30 = ls_portfolio_metrics(ls_eval, 30, horizon)

                reasons: list[str] = []
                p_sharpe = paper.get("sharpe", float("nan"))
                if p_sharpe is None or not np.isfinite(p_sharpe):
                    verdict = "INCONCLUSIVE"
                    reasons.append("paper Sharpe NaN")
                elif not np.isfinite(cost15.get("sharpe", float("nan"))):
                    verdict = "INCONCLUSIVE"
                    reasons.append("cost-15bp Sharpe NaN")
                elif cost15["sharpe"] < 0:
                    verdict = "KILL"
                    reasons.append(f"cost-15bp Sharpe={cost15['sharpe']:.3f} < 0")
                elif cost15["p_value"] > 0.05:
                    verdict = "BORDERLINE"
                    reasons.append(f"cost-15bp p={cost15['p_value']:.3f} > 0.05")
                else:
                    verdict = "PASS"
                    reasons.append(
                        f"paper Sharpe={p_sharpe:.3f}, cost-15bp Sharpe={cost15['sharpe']:.3f}"
                    )
                if is_flipped:
                    reasons.insert(0, "IC<0 → LS flipped")

                results.append(
                    PhaseCResult(
                        factor=name,
                        horizon=horizon,
                        n_groups=n_groups,
                        ls_mean_signed=ls_mean_signed,
                        ls_mean_flipped=ls_mean_flipped,
                        is_flipped=is_flipped,
                        paper=paper,
                        cost_15bp=cost15,
                        cost_30bp=cost30,
                        verdict=verdict,
                        kill_reason="; ".join(reasons),
                    )
                )

        vlist = [r.verdict for r in results]
        dir_v = (
            "PASS"
            if "PASS" in vlist
            else "BORDERLINE"
            if "BORDERLINE" in vlist
            else "KILL"
            if vlist
            else "INCONCLUSIVE"
        )
        any_flipped = any(r.is_flipped for r in results)

        payload = {
            "phase": "C",
            "direction": direction,
            "verdict": dir_v,
            "universe": universe,
            "n_universe": len(symbols),
            "range": {"start": DEFAULT_START, "end": DEFAULT_END},
            "n_groups": n_groups,
            "cost_bps": COST_BPS,
            "auto_flipped": any_flipped,
            "results": [dataclasses.asdict(r) for r in results],
        }
        run.write_result_json(payload)

        flip_note = "（负 IC 因子已自动取反）" if any_flipped else ""
        lines = [
            f"# Phase C — {direction} D5 组合可成交性/成本压力",
            "",
            f"- **Verdict**: **{dir_v}** {flip_note}",
            f"- **Universe**: {universe} (n={len(symbols)})",
            f"- **Range**: {DEFAULT_START} ~ {DEFAULT_END}",
            f"- **Groups**: {n_groups} (top vs bottom decile)",
            f"- **Cost per side**: {COST_BPS[0]}/{COST_BPS[1]}/{COST_BPS[2]} bp",
            "",
            "| factor | h | signed LS | paper Sharpe | paper AnnRet | cost15 Sharpe | cost15 AnnRet | cost30 Sharpe | cost30 AnnRet | verdict |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in results:
            lines.append(
                f"| {r.factor} | {r.horizon}d | {r.ls_mean_signed:.4f} | "
                f"{r.paper.get('sharpe', 'N/A')} | {r.paper.get('ann_ret', 'N/A')} | "
                f"{r.cost_15bp.get('sharpe', 'N/A')} | {r.cost_15bp.get('ann_ret', 'N/A')} | "
                f"{r.cost_30bp.get('sharpe', 'N/A')} | {r.cost_30bp.get('ann_ret', 'N/A')} | "
                f"**{r.verdict}** |"
            )
        lines.extend(["", "### Decision Notes", ""])
        for r in results:
            lines.append(f"- `{r.factor}` {r.horizon}d: {r.kill_reason}")
        run.write_report_md("\n".join(lines) + "\n")
        run.finish(0)
        run.write_manifest(notes=dir_v)
        print(run.out_dir)
        return 0
    except Exception as exc:
        logger.exception("Phase C failed")
        run.write_result_json({"phase": "C", "direction": direction, "error": str(exc)})
        run.finish(1)
        run.write_manifest(notes=f"error: {exc}")
        return 1


if __name__ == "__main__":
    print("Use phase_c_salience.py")
    raise SystemExit(1)
