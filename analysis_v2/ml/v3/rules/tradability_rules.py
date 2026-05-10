from __future__ import annotations

import pandas as pd


def apply_tradability_rules(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["trade_date", "instrument"]].copy()
    blocked = (df["is_suspended"].fillna(0) == 1) | (df["is_st"].fillna(0) == 1) | (df["volume"].fillna(0) <= 0)
    if "is_limit" in df.columns:
        blocked = blocked | (df["is_limit"].fillna(1) == 1)
    out["pass_flag"] = (~blocked).astype(int)
    out["reject_reason"] = ""
    out.loc[df["is_suspended"].fillna(0) == 1, "reject_reason"] = "suspended"
    out.loc[df["is_st"].fillna(0) == 1, "reject_reason"] = out["reject_reason"].mask(out["reject_reason"] == "", "st")
    out.loc[df["volume"].fillna(0) <= 0, "reject_reason"] = out["reject_reason"].mask(out["reject_reason"] == "", "no_volume")
    if "is_limit" in df.columns:
        out.loc[df["is_limit"].fillna(1) == 1, "reject_reason"] = out["reject_reason"].mask(out["reject_reason"] == "", "limit")
    out["rule_id"] = "tradability"
    return out
