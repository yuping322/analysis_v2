from __future__ import annotations

import pandas as pd

from analysis_v2.ml.v3.pipelines.run_research_daily import run_research_daily


def _mock_daily_df() -> pd.DataFrame:
    rows = []
    for d in ["2025-01-02", "2025-01-03", "2025-01-06"]:
        for i, ins in enumerate(["A", "B", "C", "D"]):
            rows.append(
                {
                    "trade_date": d,
                    "instrument": ins,
                    "close": 10 + i,
                    "volume": 1000 if ins != "D" else 0,
                    "is_suspended": 1 if ins == "C" and d == "2025-01-03" else 0,
                    "is_st": 1 if ins == "B" and d == "2025-01-06" else 0,
                    "risk_flag": 1 if ins == "A" and d == "2025-01-02" else 0,
                    "future_return_1d": 0.01 * (i - 1),
                    "feat_mom": 0.2 * i,
                    "feat_quality": 1.0 / (i + 1),
                }
            )
    return pd.DataFrame(rows)


def test_run_research_daily_mvp() -> None:
    df = _mock_daily_df()
    result = run_research_daily(df, feature_cols=["feat_mom", "feat_quality"])

    assert not result["score"].empty
    assert not result["rule"].empty
    assert not result["weights"].empty
    assert not result["performance"].empty
    assert "block_rate" in result["rule_report"]
