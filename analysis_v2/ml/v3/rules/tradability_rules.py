from __future__ import annotations

import pandas as pd


def apply_tradability_rules(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["trade_date", "instrument"]].copy()
    blocked = (df["is_suspended"] == 1) | (df["is_st"] == 1) | (df["volume"] <= 0)
    out["pass_flag"] = (~blocked).astype(int)
    out["reject_reason"] = ""
    out.loc[df["is_suspended"] == 1, "reject_reason"] = "suspended"
    out.loc[df["is_st"] == 1, "reject_reason"] = out["reject_reason"].mask(out["reject_reason"] == "", "st")
    out.loc[df["volume"] <= 0, "reject_reason"] = out["reject_reason"].mask(out["reject_reason"] == "", "no_volume")
    out["rule_id"] = "tradability"
    return out
