"""fusion 汇总报告：读取 fusion_01 ~ fusion_09 的 result.json，汇总成大对比表。"""

from __future__ import annotations

import json

import pandas as pd

from analysis_v2.core.cli_output import header, print_table, summary
from analysis_v2.core.config import CACHE_DIR

FUSION_DIR = CACHE_DIR / "temp" / "research" / "fusion"

METHOD_NAMES = {
    1: "IC-IR加权",
    2: "风险平价",
    3: "等权组合",
    4: "均值-方差",
    5: "黑-李特曼",
    6: "滚动IC加权",
    7: "分层回撤加权",
    8: "因子动量",
    9: "机器学习组合",
}

METHOD_GOALS = {
    1: "收益",
    2: "回撤",
    3: "稳健",
    4: "收益",
    5: "稳健",
    6: "收益",
    7: "回撤",
    8: "收益",
    9: "稳健",
}


def _load_result(num: int) -> dict | None:
    pattern = f"fusion_{num:02d}_*"
    dirs = sorted(FUSION_DIR.glob(pattern))
    if not dirs:
        return None
    rp = dirs[-1] / "result.json"
    if not rp.exists():
        return None
    return json.loads(rp.read_text())


def _extract_metrics(data: dict) -> dict:
    s = data.get("strategy", {})
    ann_ret = s.get("ann_ret", 0.0) * 100
    sharpe = s.get("sharpe", 0.0)
    mdd = s.get("max_dd", 0.0) * 100
    calmar = s.get("calmar", 0.0)
    ic = s.get("ic", float("nan"))
    ir = s.get("ir", float("nan"))
    win_rate = s.get("monthly_win", float("nan")) * 100
    return {
        "AnnRet": ann_ret,
        "Sharpe": sharpe,
        "MDD": mdd,
        "Calmar": calmar,
        "IC": ic,
        "IR": ir,
        "WinRate": win_rate,
    }


def run() -> None:
    header("Fusion Strategy Summary Report")

    rows = []
    for i in range(1, 10):
        data = _load_result(i)
        if data is None:
            continue
        m = _extract_metrics(data)
        method = METHOD_NAMES.get(i, f"fusion_{i:02d}")
        goal = METHOD_GOALS.get(i, "—")
        rows.append(
            {
                "Rank": len(rows) + 1,
                "Method": method,
                "AnnRet": f"{m['AnnRet']:.1f}%",
                "Sharpe": f"{m['Sharpe']:.2f}",
                "MDD": f"{m['MDD']:.1f}%",
                "Calmar": f"{m['Calmar']:.2f}",
                "IC": f"{m['IC']:.2f}",
                "IR": f"{m['IR']:.2f}",
                "WinRate": f"{m['WinRate']:.1f}%",
                "Goal": goal,
            }
        )

    if not rows:
        print(
            "  未找到任何 fusion 结果（data_cache/temp/research/fusion/fusion_*_*/result.json）"
        )
        return

    rows.sort(key=lambda r: float(r["Sharpe"]), reverse=True)
    for idx, r in enumerate(rows, 1):
        r["Rank"] = idx

    df = pd.DataFrame(rows)
    print_table(df.set_index("Rank"), title="全部融合策略对比（按 Sharpe 排序）")

    best_sharpe = max(rows, key=lambda r: float(r["Sharpe"]))
    best_annret = max(rows, key=lambda r: float(r["AnnRet"].rstrip("%")))
    best_mdd = min(rows, key=lambda r: float(r["MDD"].rstrip("%")))
    best_calmar = max(rows, key=lambda r: float(r["Calmar"]))
    best_winrate = max(rows, key=lambda r: float(r["WinRate"].rstrip("%")))

    summary(
        {
            "最佳 Sharpe": f"{best_sharpe['Method']}（{best_sharpe['Sharpe']}）",
            "最佳年化收益": f"{best_annret['Method']}（{best_annret['AnnRet']}）",
            "最小回撤": f"{best_mdd['Method']}（{best_mdd['MDD']}）",
            "最佳 Calmar": f"{best_calmar['Method']}（{best_calmar['Calmar']}）",
            "最佳胜率": f"{best_winrate['Method']}（{best_winrate['WinRate']}）",
        },
        title="各维度最优",
    )

    print()
    print("  ─── 建议 ───")
    print(f"  追求收益 → {best_annret['Method']}")
    print(f"  控制回撤 → {best_mdd['Method']}")
    print(f"  综合稳健 → {best_sharpe['Method']}")


if __name__ == "__main__":
    run()
