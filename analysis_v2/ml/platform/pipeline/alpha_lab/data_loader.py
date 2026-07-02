"""Data loader — load panel data and build initial Context for alpha_lab pipeline."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic as _cs_ic
from analysis_v2.ml.platform.data import load_factor_panel
from analysis_v2.ml.platform.protocols import Context, PanelMeta

if TYPE_CHECKING:
    from analysis_v2.ml.platform.evaluators.config import AlphaLabConfig

logger = logging.getLogger(__name__)


def create_initial_context(
    cfg: AlphaLabConfig,
    run_id: str,
    output_dir: str,
) -> Context:
    """Load factor/returns panels and build the initial execution Context.

    Raises on failure — caller catches.
    """
    full_fp, full_rp, full_cp = load_factor_panel(
        years=cfg.years,
        min_coverage=cfg.min_coverage,
        cache_to_parquet=cfg.cache_to_parquet,
    )

    logger.info(
        "Loaded panel: %s, %d dates, %d symbols",
        full_fp.shape,
        full_fp.index.get_level_values(0).nunique(),
        full_fp.index.get_level_values(1).nunique(),
    )

    # Optional subsample by market_cap
    if (
        cfg.subsample_top_n
        and cfg.subsample_top_n > 0
        and "market_cap" in full_fp.columns
    ):
        syms = full_fp.index.get_level_values(1).unique()
        cap_med = full_fp["market_cap"].groupby(level=1).median().reindex(syms).dropna()
        if len(cap_med) > cfg.subsample_top_n:
            top_syms = set(
                cap_med.sort_values(ascending=False).head(cfg.subsample_top_n).index
            )
            mask = full_fp.index.get_level_values(1).isin(top_syms)
            full_fp = full_fp.loc[mask]
            full_rp = full_rp.reindex(full_fp.index)
            if full_cp is not None:
                full_cp = full_cp.reindex(full_fp.index)
            logger.info(
                "Subsampled to top %d symbols by market_cap", cfg.subsample_top_n
            )

    ctx = Context(
        run_id=run_id,
        panels={
            "factor_panel": (full_fp, PanelMeta(name="factor_panel")),
            "returns_panel": (full_rp, PanelMeta(name="returns_panel")),
        },
    )
    if full_cp is not None:
        ctx = ctx.with_panel("close_panel", full_cp)

    ctx = ctx.derive(
        metadata={
            "config": cfg.to_dict(),
            "output_dir": output_dir,
            "errors": [],
            "n_registered": 0,
            "ga_summary": {},
        }
    )
    return ctx


def prescreen_base_factors(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    top_k: int,
) -> list[str] | None:
    """Rank factor columns by IC IR and return top-k names.

    Returns ``None`` if ``top_k <= 0`` or fewer factors than ``top_k``.
    """
    if top_k <= 0:
        return None
    factor_cols = [
        c
        for c in factor_panel.columns
        if c not in {"future_return_1d", "returns", "market_cap", "close"}
    ]
    if len(factor_cols) <= top_k:
        return None

    logger.info("Pre-screening top %d base factors by IC IR...", top_k)
    r_w = returns_panel["future_return_1d"].unstack(level=1)
    scores: list[tuple[str, float]] = []
    for c in factor_cols:
        try:
            f_w = factor_panel[c].unstack(level=1)
            d = f_w.index.intersection(r_w.index)
            s = f_w.columns.intersection(r_w.columns)
            ic = _cs_ic(f_w.loc[d, s], r_w.loc[d, s]).dropna()
            if len(ic) > 20:
                scores.append((c, abs(float(ic.mean() / (ic.std() + 1e-8)))))
        except Exception:
            pass
    scores.sort(key=lambda x: -x[1])
    result = [s[0] for s in scores[:top_k]]
    logger.info(
        "Using top %d base factors (best IR=%.3f, worst IR=%.3f)",
        len(result),
        scores[0][1] if scores else 0,
        scores[-1][1] if scores else 0,
    )
    return result
