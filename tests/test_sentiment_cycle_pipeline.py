from __future__ import annotations

import pandas as pd

from analysis_v2.signals.sentiment_cycle_pipeline import SentimentCyclePipeline


class _FakeFactorCache:
    def __init__(self, change_pct: pd.DataFrame) -> None:
        self._change_pct = change_pct

    def load_market_panel(
        self,
        start: str,
        end: str,
        columns: list[str],
        min_symbols: int,
    ) -> dict[str, pd.DataFrame]:
        assert start == "2026-01-01"
        assert end == "2026-01-03"
        assert columns == ["change_pct"]
        assert min_symbols == 0
        return {"change_pct": self._change_pct}


def test_load_data_preserves_next_valid_observation_semantics() -> None:
    change_pct = pd.DataFrame(
        {
            "a": [10.0, 2.0, 3.0],
            "b": [0.0, 10.0, -2.0],
            "c": [10.0, None, 5.0],
        },
        index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
    )
    pipeline = SentimentCyclePipeline(cache=_FakeFactorCache(change_pct))

    result = pipeline.load_data("2026-01-01", "2026-01-03")

    expected = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "limit_count": [2, 1],
            "premium_rate": [0.0, 2.0],
            "n_stocks": [0, 1],
        }
    )
    pd.testing.assert_frame_equal(result, expected, check_like=True)


def test_load_data_returns_stable_empty_schema() -> None:
    pipeline = SentimentCyclePipeline(cache=_FakeFactorCache(pd.DataFrame()))

    result = pipeline.load_data("2026-01-01", "2026-01-03")

    assert list(result.columns) == [
        "date",
        "premium_rate",
        "limit_count",
        "n_stocks",
    ]
    assert result.empty
