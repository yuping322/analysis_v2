from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.backtesting.data_prep import (
    align_data,
    prepare_close,
    prepare_factor_wide,
)

logger = logging.getLogger(__name__)


class BacktestTrace:
    """Record and replay backtest decisions per rebalance date.

    Usage:
        recorder = BacktestTrace(ohlcv, factor, n_quantiles=5, direction="long")
        recorder.run()
        recorder.save("data_cache/temp/backtest/<run_id>/trace.jsonl")
    """

    def __init__(
        self,
        ohlcv: pd.DataFrame,
        factor: pd.Series | pd.DataFrame,
        n_quantiles: int = 5,
        direction: str = "long",
        sector_map: dict[str, str] | None = None,
    ):
        self.n_quantiles = n_quantiles
        self.direction = direction
        self.sector_map = sector_map or {}
        self.ohlcv = ohlcv
        self.factor = factor
        self.records: list[dict[str, Any]] = []
        self._run()

    def _get_sector(self, symbol: str) -> str:
        return self.sector_map.get(symbol, "--")

    def _run(self) -> None:
        close = prepare_close(self.ohlcv)
        factor_wide = prepare_factor_wide(self.factor)
        close, factor_wide = align_data(close, factor_wide)

        rank_pct = factor_wide.rank(axis=1, pct=True)
        if self.direction == "both":
            top_threshold = (self.n_quantiles - 1) / self.n_quantiles
            bottom_threshold = 1.0 / self.n_quantiles
        elif self.direction == "long":
            top_threshold = (self.n_quantiles - 1) / self.n_quantiles
            bottom_threshold = None
        else:
            top_threshold = None
            bottom_threshold = 1.0 / self.n_quantiles

        prev_holdings: set[str] = set()
        for date_idx in factor_wide.index:
            date_str = str(date_idx)[:10]

            row = factor_wide.loc[date_idx]
            rank_row = rank_pct.loc[date_idx]

            nan_mask = row.isna()
            total = len(row)

            universe_after_nan = row.dropna()
            n_after_nan = len(universe_after_nan)

            liquid_mask = pd.Series(True, index=row.index)
            selected: pd.Series = pd.Series(dtype=float)
            if self.direction == "long":
                selected = (
                    row[row >= row.quantile(top_threshold, interpolation="higher")]
                    if top_threshold
                    else row
                )
            elif self.direction == "short":
                selected = (
                    row[row <= row.quantile(bottom_threshold, interpolation="lower")]
                    if bottom_threshold
                    else row
                )
            else:
                top = row[row >= row.quantile(top_threshold, interpolation="higher")]
                bot = row[row <= row.quantile(bottom_threshold, interpolation="lower")]
                selected = pd.concat([top, bot])

            selected = selected.dropna()
            top_k_symbols = selected.nlargest(min(20, len(selected)))

            new_holdings = set(top_k_symbols.index)
            entered = new_holdings - prev_holdings
            exited = prev_holdings - new_holdings
            carried = prev_holdings & new_holdings
            prev_holdings = new_holdings

            nan_symbols = row.index[nan_mask].tolist()

            entry_list = []
            for sym in sorted(
                top_k_symbols.index, key=lambda s: top_k_symbols[s], reverse=True
            ):
                entry_list.append(
                    {
                        "rank": entry_list[-1]["rank"] + 1 if entry_list else 1,
                        "symbol": sym,
                        "factor_value": round(float(top_k_symbols[sym]), 4),
                        "sector": self._get_sector(sym),
                        "weight": round(1.0 / len(top_k_symbols), 4)
                        if len(top_k_symbols)
                        else 0,
                    }
                )

            record = {
                "date": date_str,
                "universe": {
                    "total": total,
                    "after_liquidity": n_after_nan,
                    "filtered_nan": int(nan_mask.sum()),
                    "n_after_nan_filter": n_after_nan,
                },
                "selection": {
                    "n_selected": len(top_k_symbols),
                    "top_k": entry_list,
                },
                "positions": {
                    "previous": len(prev_holdings - new_holdings),
                    "carry_over": len(carried),
                    "new_entries": len(entered),
                    "exits": len(exited),
                    "cash_pct": 0.0,
                },
                "decision": (
                    f"factor rank > top {int((1 - (top_threshold or 0)) * 100)}% selected"
                    if self.direction == "long"
                    else f"factor rank < bottom {int((bottom_threshold or 0) * 100)}% selected"
                ),
            }
            self.records.append(record)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> list[dict[str, Any]]:
        records = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records

    @staticmethod
    def format_report(
        records: list[dict[str, Any]], run_id: str, target_date: str | None = None
    ) -> str:
        lines: list[str] = []
        lines.append(f"# Backtest Trace: {run_id}")
        lines.append("")

        for rec in records:
            if target_date and rec["date"] != target_date:
                continue
            lines.append(f"## Rebalance on {rec['date']}")
            lines.append("")
            u = rec["universe"]
            lines.append("### Universe")
            lines.append("")
            lines.append(f"- Total symbols: {u['total']}")
            lines.append(
                f"- After NaN filter: {u['after_liquidity']} (filtered: {u['filtered_nan']})"
            )
            lines.append("")
            sel = rec["selection"]
            lines.append("### Selection")
            lines.append("")
            lines.append(f"- Selected top {sel['n_selected']} symbols by factor value:")
            lines.append("")
            lines.append("| Rank | Symbol | Factor Value | Sector | Weight |")
            lines.append("|---|---|---|---|---|")
            for e in sel["top_k"]:
                lines.append(
                    f"| {e['rank']} | {e['symbol']} | {e['factor_value']} | {e['sector']} | {e['weight']:.2%} |"
                )
            lines.append("")
            pos = rec["positions"]
            lines.append("### Positions")
            lines.append("")
            lines.append(f"- Previous holdings: {pos['previous']}")
            lines.append(f"- Carry-over: {pos['carry_over']}")
            lines.append(f"- New entries: {pos['new_entries']}")
            lines.append(f"- Exits: {pos['exits']}")
            lines.append(f"- Cash %: {pos['cash_pct']:.0%}")
            lines.append("")
            lines.append("### Decision Rationale")
            lines.append("")
            lines.append(f"- {rec['decision']}")
            lines.append("")
            lines.append("---")
            lines.append("")

        if not any(rec["date"] == target_date for rec in records):
            lines.append(f"No trace found for date {target_date}.")

        return "\n".join(lines)
