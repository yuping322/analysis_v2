"""08_llm_02 — LLM 摘要/代码生成因子（CSV 桥接占位）。"""
import os
import pandas as pd
from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

@register_plugin("llm_summary_code_bridge", direction="08_llm_bridge",
                 csv_path="data_cache/llm_code_factors.csv")
def produce(panel, csv_path="data_cache/llm_code_factors.csv"):
    if not os.path.exists(csv_path): return None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None
    if "date" not in df.columns or "symbol" not in df.columns: return None
    df["date"] = pd.to_datetime(df["date"])
    val_col = [c for c in df.columns if c not in ("date", "symbol")][0]
    wide = df.pivot_table(index="date", columns="symbol", values=val_col,
                          aggfunc="last", dropna=False)
    close = panel.column_wide("close")
    if close is not None and not close.empty:
        wide = wide.reindex(index=close.index, columns=close.columns)
    return cs_rank(wide)
