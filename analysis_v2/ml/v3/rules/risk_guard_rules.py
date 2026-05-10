from __future__ import annotations

import pandas as pd


def apply_risk_guard_rules(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["trade_date", "instrument"]].copy()
    if "risk_flag" not in df.columns:
        out["pass_flag"] = 1
        out["reject_reason"] = ""
        out["rule_id"] = "risk_guard"
        return out
    blocked = df["risk_flag"].fillna(1) == 1
    out["pass_flag"] = (~blocked).astype(int)
    out["reject_reason"] = ""
    out.loc[blocked, "reject_reason"] = "risk_flag"
    out["rule_id"] = "risk_guard"
    return out
