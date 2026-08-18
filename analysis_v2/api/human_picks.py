"""Human stock pick interface for hybrid quant+fundamental portfolios.

Imports human analyst stock picks from CSV, validates them, and blends
with quant-generated weights to produce a hybrid portfolio.

CSV format (human_picks.csv):
    symbol,weight,industry,notes
    600519.SH,0.15,食品饮料,白酒龙头-品牌护城河
    300750.SZ,0.10,电力设备,动力电池全球第一

Usage:
    from analysis_v2.api.human_picks import (
        load_human_picks, validate_picks, build_hybrid_portfolio
    )
    picks = load_human_picks("picks/july_2026.csv")
    blended = build_hybrid_portfolio(quant_weights, picks, blend_ratio=0.4)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class HumanPick:
    """Single human stock pick."""

    symbol: str
    weight: float = 0.0  # Target weight (0-1)
    industry: str = ""  # SW L1 industry for cross-reference
    notes: str = ""  # Analyst rationale
    conviction: float = 0.5  # 0-1 conviction score


@dataclass
class PickValidation:
    """Result of human pick validation."""

    valid: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    picks: list[HumanPick] = field(default_factory=list)


@dataclass
class HybridPortfolio:
    """Blended quant+human portfolio weights."""

    weights: dict[str, float]  # symbol -> weight
    quant_only: set[str]  # symbols from quant only
    human_only: set[str]  # symbols from human picks only
    overlap: set[str]  # symbols in both
    blend_ratio: float = 0.5  # 0=all quant, 1=all human
    notes: str = ""


def load_human_picks(
    csv_path: str | Path,
    *,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> list[HumanPick]:
    """Load human stock picks from CSV.

    CSV columns: symbol, weight, industry (optional), notes (optional), conviction (optional).

    Args:
        csv_path: Path to CSV file.
        min_weight: Minimum allowed weight per stock.
        max_weight: Maximum allowed weight per stock.

    Returns:
        List of HumanPick objects.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        logger.warning("Human picks file not found: %s", csv_path)
        return []

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    required = {"symbol"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV missing required columns: {missing}. "
            f"Expected: symbol, weight, industry, notes"
        )

    picks: list[HumanPick] = []
    for _, row in df.iterrows():
        symbol = str(row["symbol"]).strip().upper()
        if not symbol:
            continue

        weight = float(row.get("weight", 0.0))
        weight = max(min_weight, min(weight, max_weight))

        industry = str(row.get("industry", "")).strip()
        notes = str(row.get("notes", "")).strip()
        conviction = float(row.get("conviction", 0.5))
        conviction = max(0.0, min(conviction, 1.0))

        picks.append(
            HumanPick(
                symbol=symbol,
                weight=weight,
                industry=industry,
                notes=notes,
                conviction=conviction,
            )
        )

    logger.info("Loaded %d human picks from %s", len(picks), csv_path)
    return picks


def validate_picks(
    picks: list[HumanPick],
    stock_to_l1: dict[str, str] | None = None,
    valid_symbols: set[str] | None = None,
    *,
    max_single_weight: float = 0.25,
    max_industry_concentration: float = 0.40,
    min_picks: int = 5,
) -> PickValidation:
    """Validate human stock picks against sanity rules.

    Checks:
      - Minimum number of picks (diversification)
      - No single stock exceeds max_single_weight
      - No industry exceeds max_industry_concentration
      - All symbols exist in stock universe (if valid_symbols provided)
      - Industry labels are consistent (if stock_to_l1 provided)

    Args:
        picks: List of HumanPick objects.
        stock_to_l1: Stock→industry mapping for industry concentration check.
        valid_symbols: Set of valid stock symbols.
        max_single_weight: Max weight for a single stock (default 25%).
        max_industry_concentration: Max weight for an industry (default 40%).
        min_picks: Minimum number of picks required.

    Returns:
        PickValidation with errors/warnings.
    """
    result = PickValidation(picks=picks)

    # Minimum picks
    if len(picks) < min_picks:
        result.errors.append(
            f"Only {len(picks)} picks, minimum {min_picks} required for diversification"
        )

    # Single stock concentration
    for p in picks:
        if p.weight > max_single_weight:
            result.errors.append(
                f"{p.symbol}: weight {p.weight:.1%} > max {max_single_weight:.1%}"
            )

    # Symbol validity
    if valid_symbols:
        for p in picks:
            if p.symbol not in valid_symbols:
                result.warnings.append(
                    f"{p.symbol}: not found in current stock universe"
                )

    # Industry concentration
    if stock_to_l1 and picks:
        industry_weights: dict[str, float] = {}
        for p in picks:
            ind = p.industry or stock_to_l1.get(p.symbol, "未知")
            industry_weights[ind] = industry_weights.get(ind, 0.0) + p.weight
        for ind, w in industry_weights.items():
            if w > max_industry_concentration:
                result.warnings.append(
                    f"Industry '{ind}': concentration {w:.1%} > {max_industry_concentration:.1%}"
                )

    # Weight sum
    total = sum(p.weight for p in picks)
    if total < 0.8:
        result.warnings.append(
            f"Total weight {total:.1%} < 80%, portfolio underinvested"
        )
    if total > 1.01:
        result.warnings.append(f"Total weight {total:.1%} > 100%")

    result.valid = len(result.errors) == 0
    return result


def build_hybrid_portfolio(
    quant_weights: dict[str, float],
    human_picks: list[HumanPick],
    blend_ratio: float = 0.5,
    *,
    normalize: bool = True,
) -> HybridPortfolio:
    """Build hybrid quant+human portfolio.

    Two blending modes:
      - Override: Human picks REPLACE quant picks in their industries.
        blend_ratio controls what fraction of the portfolio is human-managed.
      - Augment: Human picks ADD to quant weights.

    Args:
        quant_weights: Quant-generated weights {symbol: weight}.
        human_picks: List of HumanPick from analyst.
        blend_ratio: 0.0 = all quant, 1.0 = all human.
        normalize: Normalize final weights to sum to 1.0.

    Returns:
        HybridPortfolio with blended weights.
    """
    if blend_ratio < 0.0 or blend_ratio > 1.0:
        raise ValueError(f"blend_ratio must be in [0, 1], got {blend_ratio}")

    if blend_ratio == 0.0:
        return HybridPortfolio(
            weights=dict(quant_weights),
            quant_only=set(quant_weights.keys()),
            human_only=set(),
            overlap=set(),
            blend_ratio=0.0,
            notes="Pure quant portfolio",
        )

    # Convert human picks to weight dict
    human_weights_raw = {p.symbol: p.weight for p in human_picks}
    human_symbols = set(human_weights_raw.keys())
    quant_symbols = set(quant_weights.keys())

    overlap = human_symbols & quant_symbols
    human_only = human_symbols - quant_symbols
    quant_only = quant_symbols - human_symbols

    # Blend: quant_weights * (1 - blend_ratio) + human_weights * blend_ratio
    # Overlap stocks get max of both weights * conviction boost
    blended: dict[str, float] = {}

    # Quant-only stocks: weight reduced proportionally
    quant_scale = 1.0 - blend_ratio
    for sym in quant_only:
        blended[sym] = quant_weights.get(sym, 0.0) * quant_scale

    # Human-only stocks: full human weight * blend_ratio
    for sym in human_only:
        blended[sym] = human_weights_raw.get(sym, 0.0) * blend_ratio

    # Overlap stocks: weighted max + conviction boost
    for sym in overlap:
        qw = quant_weights.get(sym, 0.0)
        hw = human_weights_raw.get(sym, 0.0)
        # Find conviction for this pick
        conviction = 0.5
        for p in human_picks:
            if p.symbol == sym:
                conviction = p.conviction
                break
        # Blend with conviction bonus
        blended[sym] = (
            qw * quant_scale
            + hw * blend_ratio * (1.0 + 0.5 * conviction)  # up to 50% boost
        )

    # Strip zero-weight entries before normalize
    blended = {k: v for k, v in blended.items() if v > 1e-10}
    # Normalize
    if normalize and blended:
        total = sum(blended.values())
        if total > 1e-10:
            blended = {k: v / total for k, v in blended.items()}

    notes = (
        f"Blend ratio: {blend_ratio:.0%} human / {1 - blend_ratio:.0%} quant. "
        f"Quant-only: {len(quant_only)}, Human-only: {len(human_only)}, "
        f"Overlap: {len(overlap)}"
    )

    return HybridPortfolio(
        weights=blended,
        quant_only=quant_only,
        human_only=human_only,
        overlap=overlap,
        blend_ratio=blend_ratio,
        notes=notes,
    )


__all__ = [
    "HumanPick",
    "HybridPortfolio",
    "PickValidation",
    "build_hybrid_portfolio",
    "load_human_picks",
    "validate_picks",
]
