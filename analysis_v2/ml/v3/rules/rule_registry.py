from __future__ import annotations

import pandas as pd

from analysis_v2.ml.v3.rules.tradability_rules import apply_tradability_rules
from analysis_v2.ml.v3.rules.risk_guard_rules import apply_risk_guard_rules


def apply_all_rules(df: pd.DataFrame) -> pd.DataFrame:
    r1 = apply_tradability_rules(df)
    r2 = apply_risk_guard_rules(df)

    merged = r1.merge(
        r2,
        on=["trade_date", "instrument"],
        how="inner",
        suffixes=("_tradability", "_risk"),
    )
    merged["pass_flag"] = ((merged["pass_flag_tradability"] == 1) & (merged["pass_flag_risk"] == 1)).astype(int)

    merged["reject_reason"] = ""
    merged.loc[merged["pass_flag_tradability"] == 0, "reject_reason"] = merged["reject_reason_tradability"]
    merged.loc[(merged["pass_flag"] == 0) & (merged["reject_reason"] == "") & (merged["pass_flag_risk"] == 0), "reject_reason"] = merged["reject_reason_risk"]
    merged["rule_id"] = "combined"

    return merged[["trade_date", "instrument", "pass_flag", "reject_reason", "rule_id"]]
