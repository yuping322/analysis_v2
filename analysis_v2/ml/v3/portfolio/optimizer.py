from __future__ import annotations

import pandas as pd

from analysis_v2.ml.v3.rules.constraint_rules import cap_weights


def build_long_only_portfolio(
    score_df: pd.DataFrame, 
    rule_df: pd.DataFrame, 
    top_k: int, 
    max_weight: float,
    score_col: str = "ml_score",
) -> pd.DataFrame:
    merged = score_df.merge(rule_df[["trade_date", "instrument", "pass_flag"]], on=["trade_date", "instrument"], how="inner")
    eligible = merged[merged["pass_flag"] == 1].copy()
    eligible["rank_after_rule"] = eligible.groupby("trade_date")[score_col].rank(method="first", ascending=False)
    selected = eligible[eligible["rank_after_rule"] <= top_k].copy()
    selected["weight"] = 1.0 / selected.groupby("trade_date")["instrument"].transform("count")
    weights = selected[["trade_date", "instrument", "weight"]]
    return cap_weights(weights, max_weight=max_weight)
