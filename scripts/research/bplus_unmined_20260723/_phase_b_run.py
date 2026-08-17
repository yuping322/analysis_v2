"""Phase B runner shared by salience and independent chip candidates."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _compute_helpers import load_market_subset
from _phase_b import PhaseBResult, apply_batch_fdr, evaluate_phase_b, forward_returns
from _shared import DEFAULT_END, DEFAULT_START, RunContext, setup_logging
from _universes import _csi1000_symbols, _hs300_symbols, _wide_symbols

IS_END = "2024-12-31"
HORIZONS = [5, 10]
_UNIVERSE_CHOICES = {
    "csi1000": _csi1000_symbols,
    "hs300": _hs300_symbols,
    "wide": _wide_symbols,
}


def run_phase_b(
    direction: str,
    compute: Callable[[dict[str, pd.DataFrame]], dict[str, pd.DataFrame]],
    universe: str = "csi1000",
    max_symbols: int | None = None,
) -> int:
    run = RunContext.create("research", f"phase_b_{direction}")
    logger = setup_logging(f"phase_b_{direction}", run.log_path)
    try:
        factory = _UNIVERSE_CHOICES.get(universe)
        if factory is None:
            raise ValueError(
                f"unknown universe: {universe}, choose from {list(_UNIVERSE_CHOICES)}"
            )
        symbols = factory()
        if max_symbols is not None:
            symbols = symbols[:max_symbols]
        logger.info(
            "load csi1000 n=%d, %s..%s", len(symbols), DEFAULT_START, DEFAULT_END
        )
        market = load_market_subset(symbols, DEFAULT_START, DEFAULT_END)
        close = market["close"].dropna(how="all", axis=1)
        factors = compute(market)
        returns = forward_returns(close, HORIZONS)

        results: list[PhaseBResult] = []
        for name, panel in factors.items():
            logger.info("evaluate %s panel=%s", name, panel.shape)
            results.extend(
                [
                    evaluate_phase_b(
                        panel,
                        returns[horizon],
                        IS_END,
                        DEFAULT_END,
                        name,
                        horizon,
                    )
                    for horizon in HORIZONS
                ]
            )
        apply_batch_fdr(results)

        rows = [dataclasses.asdict(result) for result in results]
        verdicts = [result.verdict for result in results]
        direction_verdict = (
            "PASS"
            if "PASS" in verdicts
            else "BORDERLINE"
            if "BORDERLINE" in verdicts
            else "KILL"
            if results
            else "INCONCLUSIVE"
        )
        payload = {
            "phase": "B",
            "direction": direction,
            "verdict": direction_verdict,
            "universe": "csi1000_latest_snapshot",
            "n_universe": len(symbols),
            "n_market_symbols": int(close.shape[1]),
            "range": {"start": DEFAULT_START, "is_end": IS_END, "end": DEFAULT_END},
            "horizons": HORIZONS,
            "fdr_family_size": len(results),
            "results": rows,
        }
        run.write_result_json(payload)

        lines = [
            f"# Phase B - {direction}",
            "",
            f"- **Verdict**: **{direction_verdict}**",
            f"- **Universe**: CSI1000 latest snapshot (market coverage {close.shape[1]}/{len(symbols)})",
            f"- **Range**: {DEFAULT_START} to {DEFAULT_END}; IS ends {IS_END}",
            f"- **Tests**: {len(results)}; OOS p-values corrected together with BH-FDR",
            "",
            "## Results",
            "",
            "| factor | horizon | full IC | full IR | IS IC | OOS IC | OOS p | BH q | verdict |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for result in results:
            qvalue = float("nan") if result.qvalue_oos is None else result.qvalue_oos
            lines.append(
                f"| {result.factor} | {result.horizon}d | {result.full['mean']:+.4f} | "
                f"{result.full['ir']:+.3f} | {result.is_['mean']:+.4f} | "
                f"{result.oos['mean']:+.4f} | {result.pvalue_oos:.3g} | "
                f"{qvalue:.3g} | **{result.verdict}** |"
            )
        lines.extend(["", "## Decision Notes", ""])
        lines.extend(
            f"- `{result.factor}` {result.horizon}d: {result.kill_reason}"
            for result in results
        )
        run.write_report_md("\n".join(lines) + "\n")
        run.finish(0)
        run.write_manifest(notes=direction_verdict)
        print(run.out_dir)
        return 0  # noqa: TRY300
    except Exception as exc:
        logger.exception("Phase B failed")
        run.write_result_json({"phase": "B", "direction": direction, "error": str(exc)})
        run.finish(1)
        run.write_manifest(notes=f"error: {exc}")
        return 1
