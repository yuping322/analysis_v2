"""汇总所有 CB 方向的测度卡片 + Dashboard。

生成 docs/research/cb_dashboard.md 展示所有方向的——
- Kill Pass / Fail
- 核心指标 (Sharpe, Hit Rate, n_signals)
- 数据依赖
- 结语
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CB_DIR = ROOT / "data_cache" / "temp" / "research" / "convertible_bond_20260727"
OUT_MD = ROOT / "docs" / "research" / "cb_dashboard.md"
OUT_MD.parent.mkdir(parents=True, exist_ok=True)


def load_result(name_pattern: str) -> dict | None:
    candidates = sorted(
        CB_DIR.glob(f"research_cb_{name_pattern}_*/result.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return None
    try:
        return json.load(open(candidates[0]))
    except Exception:
        return None


def fmt_hit(x):
    return f"{x:.1%}" if isinstance(x, (int, float)) else "—"


def fmt_num(x, digits=4):
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else "—"


DIRECTIONS = [
    ("dir1_longshort", "方向1: Long-Short 动量", "动量 + 截面 LS"),
    ("dir2_event_call", "方向2: 强赎事件 (t+0)", "公告后买入"),
    ("dir3_down_revision", "方向3: 下修博弈 (t+0)", "下修公告后跟单"),
    ("dir4_data_quality", "方向4: 数据质量诊断", "诊断"),
    ("dir5_akshare", "方向5: akshare 数据源", "数据源探测"),
    ("dir6_maturity_converge", "方向6: 临到期收敛", "到期前价格向面值回归"),
    ("dir7_neg_premium", "方向7: 负溢价套利", "CB<转股价值时买入"),
    ("dir8_overnight_amp", "方向8: 隔夜动量", "T-1 close → T open 收益"),
    ("dir9_conv_velocity", "方向9: 转股加速度", "转股速度突增信号"),
    ("dir10_ytm_carry", "方向10: YTM 套利", "高 YTM 持有到期"),
    ("dir11_downrev_t1", "方向11: 下修 t+1", "T+1 跟踪"),
    ("dir12_call_t1", "方向12: 强赎 t+1", "T+1 跟踪"),
    ("dir13_cross_market", "方向13: 跨市场 CB 数据源", "美/日 CB 探测"),
    ("dir14_data_upgrade", "方向14: 数据源升级", "1154 券全量回拉"),
    ("dir15_real_premium", "方向15: 真实溢价套利", "正股 + CB 双边"),
    ("dir16_vol_pricing", "方向16: BS Vol Mispricing", "BS + realized vol"),
    ("dir17_redemption_prob", "方向17: 强赎概率回避", "acc_ratio + 距到期"),
    ("dir18_segment", "方向18: 信用利差分层", "coupon × maturity 分层"),
    ("dir19_segment_coupon", "方向19: 分层 (旧)", "合并到方向18"),
    ("dir20_liq_momentum", "方向20: 流动性加权动量", "amount filter + 成本"),
]


def extract_metrics(name: str, r: dict | None) -> dict:
    if r is None:
        return {"status": "—", "kill": "—", "key": "未运行", "raw": None}
    kill = r.get("kill_pass")
    status = "✅ Pass" if kill else "❌ Fail"
    raw = r
    key = ""
    s = r.get("stats", {})
    best = r.get("best", {})

    if "sharpe_gross" in r:
        key += f"Sharpe={r['sharpe_gross']:.3f} "
    if "best_sharpe" in r:
        key += f"Sharpe={r['best_sharpe']:.3f} "
    if best and "sharpe_gross" in best:
        key += f"Sharpe={best['sharpe_gross']:.3f} "
    if best and "sharpe_net" in best:
        key += f"SharpeNet={best['sharpe_net']:.3f} "
    if "hit_rate" in s:
        key += f"hit={fmt_hit(s['hit_rate'])} "
    if "n_signals" in s:
        key += f"n={s['n_signals']} "
    if "annual_return" in s:
        key += f"年化={s['annual_return']:.3f} "
    if "annual_return" in best:
        key += f"年化={best['annual_return']:.3f} "
    if "n_records" in s:
        key += f"records={s['n_records']} "
    if "n_segments" in s:
        key += f"segs={s['n_segments']} "
    if "n_bonds" in s:
        key += f"bonds={s['n_bonds']} "
    if "premium_summary" in r:
        ps = r["premium_summary"]
        key += f"neg5%={ps.get('pct_neg5', 0):.1%} "
    if "conclusion" in r:
        key = r["conclusion"][:40]
    if "verdict" in r:
        key = r["verdict"][:50]
    if "diagnostics" in r:
        key = r.get("diagnostics", {}).get("verdict", "")[:50]
    if "results_by_hold" in r:
        h5 = r["results_by_hold"].get("hold_5d", {}).get("overall", {})
        if h5:
            key += (
                f"5d hit={fmt_hit(h5.get('hit_rate'))} avg={h5.get('avg_ret', 0):.4f} "
            )
    if "ret_results" in s:
        for label, rr in s["ret_results"].items():
            key += f"{label}: n={rr['n_signals']} avg={rr['next_day_avg_ret']:.4f} "

    return {"status": status, "kill": kill, "key": key.strip() or "—", "raw": raw}


def main():
    lines = [
        "# CB 研究全景 Dashboard",
        "",
        "数据源: `data_cache/temp/research/convertible_bond_20260727/`",
        "",
        "| # | 方向 | Status | 核心指标 |",
        "|---|------|--------|---------|",
    ]

    for prefix, label, _desc in DIRECTIONS:
        r = load_result(prefix)
        m = extract_metrics(prefix, r)
        lines.append(f"| {prefix} | {label} | {m['status']} | {m['key']} |")

    lines += [
        "",
        "## 详细信息",
        "",
    ]

    for prefix, label, desc in DIRECTIONS:
        r = load_result(prefix)
        m = extract_metrics(prefix, r)
        lines += [f"### {label}", ""]
        lines += [f"- **策略**: {desc}"]
        lines += [
            f"- **Kill**: {'✅ Pass' if m['kill'] else ('❌ Fail' if m['kill'] is False else '—')}",
            "",
        ]
        if r:
            stats = r.get("stats", {})
            for k, v in stats.items():
                if isinstance(v, (int, float, str)) and k not in (
                    "events_sample",
                    "samples",
                    "all_segments",
                    "long_segments",
                    "short_segments",
                ):
                    lines.append(f"- {k}: {v}")
        lines.append("")

    OUT_MD.write_text("\n".join(lines))
    print(f"Dashboard written → {OUT_MD}")
    print(f"Total directions: {len(DIRECTIONS)}")

    n_pass = sum(
        1
        for _, label, _ in DIRECTIONS
        if (load_result(_.split("_")[0] if False else _) or {}).get("kill_pass") is True
    )
    n_run = sum(1 for _, _, _ in DIRECTIONS if load_result(_) is not None)
    print(f"Run: {n_run}/{len(DIRECTIONS)}, Pass: {n_pass}")


if __name__ == "__main__":
    main()
