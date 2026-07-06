#!/usr/bin/env python3
"""agent10 — 汇总 agent01-agent09 结果, 生成总对比报告.

扫描 `data_cache/temp/research/fusion_agents/agent0*_*` 目录下的 result.json,
解析每个 agent 的策略结果, 提取 AnnRet/Sharpe/MDD/Calmar/IC/IR,
按 Sharpe 降序输出大对比表, 并给出"在哪个目标上哪个 agent 最优"的建议.

兼容多种 result.json 格式:
    1. agent02/agent03/agent08/f01-f10 等: 顶层 `strategy` / `results` / 顶层 strategy 字段
    2. agent02: `results` 字段下若干命名策略 (baseline_equal/ic_static/...)
    3. f08: 顶层 `baseline`/`neutralized_equal`/`neutralized_ic_weighted`
    4. f09: `strategies` 下若干命名策略
    5. f10: `strategies` 下若干命名策略 (含 ic/ir 字段)

输出:
    - 屏幕表格: cli_output.print_table
    - 报告文件: data_cache/temp/research/fusion_agents/summary_report.md

运行: uv run python3 scripts/research/fusion_agents/agent10_summary.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from analysis_v2.core.cli_output import header, print_table

FUSION_DIR = Path("data_cache/temp/research/fusion_agents")
REPORT_PATH = FUSION_DIR / "summary_report.md"

AGENT_ID_PATTERN = re.compile(r"^(agent0\d)")
METHOD_LABELS: dict[str, str] = {
    "agent02": "IC 滚动加权",
    "agent03": "风险平价",
    "agent04": "极端样本 IC",
    "agent06": "LightGBM 融合",
    "agent07": "行业市值中性化",
    "agent08": "Ledoit-Wolf 收缩",
    "agent09": "Top-K 动量轮动",
}


def _num(d: dict[str, Any], *keys: str) -> float | None:
    """从 dict 中按优先级取数值, 取不到返回 None."""
    for k in keys:
        if k in d:
            try:
                v = d[k]
                if isinstance(v, (int, float)):
                    return float(v)
            except Exception:
                continue
    return None


def _extract_strategies(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """从 result.json 顶层 dict 中提取 {策略名: 指标dict}.

    兼容多种格式:
        - 顶层 `strategy` 子 dict (agent03/08/f01-f07)
        - 顶层 `results` 子 dict (agent02)
        - 顶层 `strategies` 子 dict (f09/f10)
        - 顶层直接散落若干策略 dict (f01/f08)
    """
    pools: list[dict[str, Any]] = [
        data.get("strategy"),
        data.get("results"),
        data.get("strategies"),
    ]
    out: dict[str, dict[str, Any]] = {}
    for pool in pools:
        if isinstance(pool, dict):
            for name, val in pool.items():
                if isinstance(val, dict):
                    out[name] = val

    # 兜底: 顶层直接散落 (f01 baseline/ic_weighted; f08 baseline/neutralized_*)
    skip_keys = {
        "params",
        "method",
        "start",
        "end",
        "factors",
        "train_window",
        "hold_window",
        "str",
        "top_frac",
        "min_stocks",
        "verdict",
        "improvement",
        "improvement_vs_baseline",
        "improvement_neutralized_equal",
        "improvement_neutralized_ic",
        "conclusions",
        "correlation_with_market",
        "ic_comparison",
        "mdd_improvement",
        "per_rebalance",
        "per_rebalance_stats",
        "ic_summary",
        "weights_last_rebalance",
        "history",
        "freq_summary",
        "factor_eval",
        "elapsed_sec",
        "command",
        "skipped",
        "neutralization",
        "has_industry_data",
        "has_market_cap_data",
    }
    for name, val in data.items():
        if name in skip_keys:
            continue
        if isinstance(val, dict):
            # 必须看起来像策略指标 (含 ann_ret/sharpe/max_dd 等之一)
            if any(
                k in val
                for k in (
                    "ann_ret",
                    "sharpe",
                    "max_dd",
                    "mdd",
                    "calmar",
                    "ic_mean",
                    "ic",
                    "ir",
                )
            ):
                out.setdefault(name, val)
    return out


def _row_from_strategy(
    agent_id: str,
    strat_name: str,
    s: dict[str, Any],
) -> dict[str, Any] | None:
    """把单个策略的指标 dict 标准化为一行. 缺字段返回 None."""
    ann_ret = _num(s, "ann_ret")
    sharpe = _num(s, "sharpe")
    mdd = _num(s, "max_dd", "mdd")
    calmar = _num(s, "calmar")
    ic = _num(s, "ic_mean", "ic", "mean_ic")
    ir = _num(s, "ic_ir", "ir")
    if sharpe is None and ann_ret is None:
        return None
    return {
        "Agent": agent_id.upper(),
        "Method": METHOD_LABELS.get(agent_id, data_method_default(agent_id)),
        "Strategy": strat_name,
        "AnnRet": ann_ret,
        "Sharpe": sharpe,
        "MDD": mdd,
        "Calmar": calmar,
        "IC": ic,
        "IR": ir,
    }


def data_method_default(agent_id: str) -> str:
    return agent_id.upper()


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x * 100:.2f}%"


def _fmt_float(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "-"
    return f"{x:.{digits}f}"


def _fmt_row_md(row: dict[str, Any]) -> str:
    return (
        f"| {row['Rank']} | {row['Agent']} | {row['Method']} | {row['Strategy']} | "
        f"{_fmt_pct(row['AnnRet'])} | {_fmt_float(row['Sharpe'])} | "
        f"{_fmt_pct(row['MDD'])} | {_fmt_float(row['Calmar'])} | "
        f"{_fmt_float(row['IC'], 3)} | {_fmt_float(row['IR'], 3)} |"
    )


def _fmt_row_cli(row: dict[str, Any]) -> dict[str, str]:
    return {
        "Rank": str(row["Rank"]),
        "Agent": row["Agent"],
        "Method": row["Method"],
        "Strategy": row["Strategy"],
        "AnnRet": _fmt_pct(row["AnnRet"]),
        "Sharpe": _fmt_float(row["Sharpe"]),
        "MDD": _fmt_pct(row["MDD"]),
        "Calmar": _fmt_float(row["Calmar"]),
        "IC": _fmt_float(row["IC"], 3),
        "IR": _fmt_float(row["IR"], 3),
    }


def _scan_results() -> list[dict[str, Any]]:
    """扫描所有 agent0*_* 目录, 收集 result.json 行."""
    rows: list[dict[str, Any]] = []
    if not FUSION_DIR.exists():
        return rows

    for d in sorted(FUSION_DIR.iterdir()):
        if not d.is_dir():
            continue
        m = AGENT_ID_PATTERN.match(d.name)
        if not m:
            continue
        agent_id = m.group(1)
        rj = d / "result.json"
        if not rj.exists():
            continue
        try:
            with rj.open() as f:
                data = json.load(f)
        except Exception as e:
            print(f"  ⚠ 跳过 {rj}: 解析失败 ({e})")
            continue
        if not isinstance(data, dict):
            continue
        strats = _extract_strategies(data)
        for strat_name, strat_data in strats.items():
            row = _row_from_strategy(agent_id, strat_name, strat_data)
            if row is not None:
                rows.append(row)
    return rows


def _recommendations(rows: list[dict[str, Any]]) -> list[str]:
    """根据全部行生成建议文本."""
    if not rows:
        return ["- (无数据)"]

    valid = [r for r in rows if r["Sharpe"] is not None]
    by_sharpe = max(valid, key=lambda r: r["Sharpe"]) if valid else None
    by_ret = max(
        (r for r in rows if r["AnnRet"] is not None),
        key=lambda r: r["AnnRet"],
        default=None,
    )
    mdd_rows = [r for r in rows if r["MDD"] is not None]
    # MDD 为负值, "回撤最小"即数值最大 (最不负)
    by_mdd = (
        max(mdd_rows, key=lambda r: r["MDD"]) if mdd_rows else None
    )
    by_calmar = max(
        (r for r in rows if r["Calmar"] is not None),
        key=lambda r: r["Calmar"],
        default=None,
    )
    ic_rows = [r for r in rows if r["IC"] is not None]
    by_ic = max(ic_rows, key=lambda r: abs(r["IC"])) if ic_rows else None

    recs: list[str] = []

    def _label(r: dict[str, Any]) -> str:
        return f"{r['Agent']} / {r['Method']} / `{r['Strategy']}`"

    if by_sharpe:
        recs.append(
            f"- **收益风险综合最优 (Sharpe)**: {_label(by_sharpe)}  "
            f"(Sharpe={_fmt_float(by_sharpe['Sharpe'])}, "
            f"AnnRet={_fmt_pct(by_sharpe['AnnRet'])}, "
            f"MDD={_fmt_pct(by_sharpe['MDD'])})"
        )
    if by_ret:
        recs.append(
            f"- **绝对收益最优**: {_label(by_ret)}  "
            f"(AnnRet={_fmt_pct(by_ret['AnnRet'])})"
        )
    if by_mdd:
        recs.append(
            f"- **回撤控制最优**: {_label(by_mdd)}  "
            f"(MDD={_fmt_pct(by_mdd['MDD'])})"
        )
    if by_calmar:
        recs.append(
            f"- **Calmar 最优 (收益/回撤比)**: {_label(by_calmar)}  "
            f"(Calmar={_fmt_float(by_calmar['Calmar'])})"
        )
    if by_ic:
        recs.append(
            f"- **因子预测力最强 (|IC|)**: {_label(by_ic)}  "
            f"(IC={_fmt_float(by_ic['IC'], 3)})"
        )

    recs.append("")
    recs.append("**权衡建议**:")
    recs.append(
        "- 追收益: 选 AnnRet 最高的方案, 但需配合 MDD 检查是否在可承受范围"
    )
    recs.append(
        "- 控回撤: 选 MDD 最小 + Calmar 较高的方案, 通常风险平价/最小方差类表现更稳"
    )
    recs.append(
        "- 稳健综合: 选 Sharpe 较高 且 Calmar 较高的方案, "
        "兼顾收益与回撤; LightGBM 类 ML 融合在小样本上易过拟合, 需 walk-forward 验证"
    )
    recs.append(
        "- IC 高但策略 Sharpe 一般: 权重分配/调仓频率未必匹配 IC 周期, "
        "可调 train_window/hold_window"
    )
    return recs


def _build_report(rows: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# Fusion Agents 总对比报告 (agent01-agent09)")
    lines.append("")
    lines.append(
        f"- 扫描目录: `{FUSION_DIR}`"
    )
    lines.append(f"- 策略总数: **{len(rows)}**")
    lines.append("- 排序: 按 Sharpe 降序 (缺失 Sharpe 的排在末尾)")
    lines.append("- 缺失字段以 `-` 显示")
    lines.append("")
    lines.append("## 大对比表")
    lines.append("")
    lines.append(
        "| Rank | Agent | Method | Strategy | AnnRet | Sharpe | MDD | Calmar | IC | IR |"
    )
    lines.append("|----:|:------|:-------|:---------|------:|------:|----:|------:|----:|----:|")
    for r in rows:
        lines.append(_fmt_row_md(r))
    lines.append("")
    lines.append("## 建议 (按目标维度)")
    lines.append("")
    lines.extend(_recommendations(rows))
    lines.append("")
    lines.append("## 备注")
    lines.append(
        "- 部分 agent 的 result.json 格式不同, 已做兼容解析; "
        "个别字段 (如 IC/IR) 在某些 agent 不存在则留空"
    )
    lines.append(
        "- 同一 agent 多次运行会重复出现, 行 `Agent/Strategy` 区分"
    )
    lines.append(
        "- 不同 agent 的回测区间/调仓/股票池可能不同, "
        "AnnRet/Sharpe 跨 agent 直接比较仅供参考"
    )
    return "\n".join(lines)


def main() -> None:
    header("Fusion Agents 总对比 — agent10_summary")

    rows = _scan_results()
    if not rows:
        print("  （未找到任何 agent0*/result.json）")
        return

    rows.sort(
        key=lambda r: (r["Sharpe"] if r["Sharpe"] is not None else float("-inf")),
        reverse=True,
    )
    for i, r in enumerate(rows, 1):
        r["Rank"] = i

    cli_rows = [_fmt_row_cli(r) for r in rows]
    df = pd.DataFrame(
        cli_rows,
        columns=[
            "Rank",
            "Agent",
            "Method",
            "Strategy",
            "AnnRet",
            "Sharpe",
            "MDD",
            "Calmar",
            "IC",
            "IR",
        ],
    )
    print_table(df, title=f"全部策略对比 (共 {len(rows)} 个, 按 Sharpe 降序)")

    print("\n  === 最优策略推荐 ===")
    for line in _recommendations(rows):
        print(f"  {line}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report = _build_report(rows)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"\n  ✓ 报告已写入: {REPORT_PATH}")


if __name__ == "__main__":
    main()
