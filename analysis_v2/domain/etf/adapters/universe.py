"""ETF-specific point-in-time universe and eligibility implementations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..base import (
    BaseEligibilityProvider,
    BaseInstrumentQualityProvider,
    BaseInstrumentRepository,
    BaseUniverseProvider,
)
from ..types import (
    DecisionContext,
    ETFInstrument,
    MarketDataBundle,
    UniverseSnapshot,
    UniverseSpec,
)


class FixedETFUniverse(BaseUniverseProvider):
    """Build a fixed or metadata-filtered universe with exposure de-duplication."""

    def __init__(self, spec: UniverseSpec) -> None:
        self.spec = spec

    def build(
        self,
        context: DecisionContext,
        *,
        repository: BaseInstrumentRepository,
        market_data: MarketDataBundle | None = None,
    ) -> UniverseSnapshot:
        records = list(
            repository.list(
                context.as_of,
                asset_classes=self.spec.include_asset_classes or None,
                sleeves=self.spec.sleeves or None,
                categories=self.spec.categories or None,
            )
        )

        include = set(self.spec.include_symbols)
        exclude = set(self.spec.exclude_symbols)
        if include:
            records = [record for record in records if record.symbol in include]
        records = [record for record in records if record.symbol not in exclude]
        records = _deduplicate(records, self.spec)
        exclusions = pd.DataFrame(
            columns=["symbol", "stage", "reason_code", "reason_detail"]
        )
        symbols = tuple(record.symbol for record in records)
        exposures = {record.exposure_key: record.symbol for record in records}
        return UniverseSnapshot(
            as_of=context.as_of,
            instruments=tuple(records),
            eligible_symbols=symbols,
            exposure_to_symbol=exposures,
            exclusions=exclusions,
            metadata={"name": self.spec.name, "dedup_key": self.spec.dedup_key},
        )

    def required_history(self) -> int:
        return self.spec.required_history


class StandardETFEligibility(BaseEligibilityProvider):
    """Apply date-safe listing, liquidity and history filters."""

    def __init__(self, spec: UniverseSpec) -> None:
        self.spec = spec

    def required_fields(self) -> set[str]:
        fields = {"close"}
        if self.spec.min_adv_amount > 0:
            fields.add("amount")
        if self.spec.max_abs_premium is not None:
            fields.add("nav")
        return fields

    def required_history(self) -> int:
        return max(
            self.spec.required_history,
            self.spec.adv_window,
            2 if self.spec.max_abs_premium is not None else 0,
        )

    def apply(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> UniverseSnapshot:
        close = data.panels.get("close", pd.DataFrame())
        amount = data.panels.get("amount")
        if amount is None and "volume" in data.panels:
            amount = data.panels["volume"] * close
        exclusions = universe.exclusions.copy()
        eligible: list[ETFInstrument] = []
        for record in universe.instruments:
            reason: str | None = None
            age = (pd.Timestamp(context.as_of) - pd.Timestamp(record.listing_date)).days
            if age < self.spec.min_listing_days:
                reason = "listing_age"
            elif self.spec.require_tracking_index and not record.tracking_index:
                reason = "missing_tracking_index"
            elif self.spec.min_aum is not None:
                aum = record.metadata.get("aum")
                if (
                    aum is None
                    or not np.isfinite(float(aum))
                    or float(aum) < self.spec.min_aum
                ):
                    reason = "low_aum"

            if reason is None and record.symbol not in close.columns:
                reason = "missing_close"
            if reason is None:
                series = close[record.symbol].dropna()
                if len(series) < max(1, self.spec.required_history):
                    reason = "insufficient_history"
                elif self.spec.min_adv_amount > 0:
                    if amount is None or record.symbol not in amount.columns:
                        reason = "missing_liquidity"
                    else:
                        adv = (
                            amount[record.symbol]
                            .dropna()
                            .tail(self.spec.adv_window)
                            .mean()
                        )
                        if (
                            not np.isfinite(adv)
                            or float(adv) < self.spec.min_adv_amount
                        ):
                            reason = "low_liquidity"
                if reason is None and self.spec.max_abs_premium is not None:
                    nav = data.panels.get("nav")
                    if nav is None or record.symbol not in nav.columns:
                        reason = "missing_premium"
                    else:
                        known_nav = nav[record.symbol].shift(1).dropna()
                        if known_nav.empty or close[record.symbol].dropna().empty:
                            reason = "missing_premium"
                        else:
                            nav_value = float(known_nav.iloc[-1])
                            if not np.isfinite(nav_value) or nav_value == 0:
                                reason = "missing_premium"
                            else:
                                premium = (
                                    float(close[record.symbol].dropna().iloc[-1])
                                    / nav_value
                                    - 1.0
                                )
                                if abs(premium) > self.spec.max_abs_premium:
                                    reason = "premium_limit"
            if reason is None:
                eligible.append(record)
            else:
                exclusions.loc[len(exclusions)] = [
                    record.symbol,
                    "eligibility",
                    reason,
                    f"excluded at {context.as_of.date()}",
                ]
        return UniverseSnapshot(
            as_of=universe.as_of,
            instruments=tuple(eligible),
            eligible_symbols=tuple(record.symbol for record in eligible),
            exposure_to_symbol={
                record.exposure_key: record.symbol for record in eligible
            },
            exclusions=exclusions,
            metadata={**universe.metadata, "eligible_count": len(eligible)},
        )


class LiquidityRepresentativeSelector(BaseInstrumentQualityProvider):
    """Choose one tradable ETF for each exposure key after data is loaded.

    This is intentionally separate from ``FixedETFUniverse``: a universe can
    retain clones until point-in-time liquidity is available, then apply this
    selector as a quality stage.
    """

    def __init__(self, *, lookback: int = 20) -> None:
        if lookback < 1:
            msg = "lookback must be >= 1"
            raise ValueError(msg)
        self.lookback = int(lookback)

    def required_fields(self) -> set[str]:
        return {"close", "amount", "volume"}

    def required_history(self) -> int:
        return self.lookback

    def choose_representatives(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> UniverseSnapshot:
        amount = data.panels.get("amount")
        close = data.panels.get("close", pd.DataFrame())
        if amount is None and not close.empty and "volume" in data.panels:
            amount = data.panels["volume"] * close
        liquidity = (
            amount.tail(self.lookback).mean()
            if amount is not None and not amount.empty
            else pd.Series(dtype=float)
        )
        grouped: dict[str, list[ETFInstrument]] = {}
        for record in universe.instruments:
            grouped.setdefault(record.exposure_key, []).append(record)
        chosen: list[ETFInstrument] = []
        dropped: list[dict[str, str]] = []
        for records in grouped.values():
            representative = max(
                records,
                key=lambda item: (
                    float(liquidity.get(item.symbol, 0.0)),
                    -float(item.management_fee or 0.0),
                    item.symbol,
                ),
            )
            chosen.append(representative)
            for record in records:
                if record.symbol != representative.symbol:
                    dropped.append(
                        {
                            "symbol": record.symbol,
                            "stage": "representative",
                            "reason_code": "lower_liquidity_clone",
                            "reason_detail": f"chosen={representative.symbol}",
                        }
                    )
        exclusions = universe.exclusions.copy()
        if dropped:
            exclusions = pd.concat(
                [exclusions, pd.DataFrame(dropped)], ignore_index=True
            )
        return UniverseSnapshot(
            as_of=universe.as_of,
            instruments=tuple(chosen),
            eligible_symbols=tuple(record.symbol for record in chosen),
            exposure_to_symbol={
                record.exposure_key: record.symbol for record in chosen
            },
            exclusions=exclusions,
            metadata={**universe.metadata, "representative_count": len(chosen)},
        )


def _deduplicate(
    records: Sequence[ETFInstrument], spec: UniverseSpec
) -> list[ETFInstrument]:
    if spec.dedup_key == "none":
        return list(records)
    chosen: dict[str, list[ETFInstrument]] = {}
    for record in records:
        key = getattr(record, spec.dedup_key) or record.symbol
        bucket = chosen.setdefault(key, [])
        if len(bucket) < max(1, spec.max_per_exposure):
            bucket.append(record)
    return [record for bucket in chosen.values() for record in bucket]
