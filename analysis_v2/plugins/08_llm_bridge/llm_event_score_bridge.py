"""08_llm_01 — LLM 事件冲击（CSV 桥接）。"""
import os
import pandas as pd
from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

@register_plugin("llm_event_score_bridge", direction="08_llm_bridge",
                 csv_dir="data_cache/llm_events")
def produce(panel, csv_dir="data_cache/llm_events"):
    # 外部 LLM 输出的每日事件冲击 CSV：date, symbol, score
    # 与 ai_gen_factors.py 相同的桥接模式
    csv_path = os.path.join(csv_dir, "event_scores.csv")
    if not os.path.exists(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path, parse_dates=["date"])
    except Exception:
        return None
    wide = df.pivot_table(index="date", columns="symbol", values="score",
                          aggfunc="last", dropna=False)
    # 对齐到 panel 的日期/股票
    close = panel.column_wide("close")
    if close is not None and not close.empty:
        wide = wide.reindex(index=close.index, columns=close.columns)
    return cs_rank(wide)
