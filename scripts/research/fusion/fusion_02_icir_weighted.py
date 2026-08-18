#!/usr/bin/env python3
"""fusion_02 IC-IR 加权融合 — 比纯 IC 加权多了稳定性惩罚 (IR 低的因子被降权).

思路:
  1. 7 个核心因子 + 1 个稳定因子 (str_salience 缺失时退化为 7 个):
     - corr_c10_amt20, corr_c10_only, bias_20, rsi_14
     - money_flow_20, amt_1m_3m, mom_1y, ma_20
     - str_salience (cache 中无此因子 → 自动跳过)
  2. 滚动训练: 前 6 个月训练 → 下 1 个月用该权重 → 滚动
  3. 三策略对比:
     - baseline:    等权加权
     - ic_only:     纯 IC 加权      (权重 ∝ mean(IC), 按绝对值归一)
     - ic_ir:       IC-IR 加权      (权重 ∝ mean(IC)*IR, IR=mean/std*sqrt(N) 加入稳定性惩罚)
  4. 关键区别:
     - 纯 IC 加权只看 IC 均值, 一个 IC 高但波动大的因子仍可能拿大头
     - IC-IR 加权把 IR (信息比率) 当作稳定性惩罚, IR 低的因子即使 IC 高也被降权
  5. 月度调仓, top-50 等权持仓, 输出绩效对比表

数据范围: 2024-01-01 → 2026-06-01
输出:
   data_cache/temp/research/fusion/fusion_02_icir_weighted_<ts>/
     ├── result.json    机器读
     ├── report.md      人读 (完整对比表)
     └── manifest.json  元数据

用法:
   uv run python3 scripts/research/fusion/fusion_02_icir_weighted.py
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CACHE_DIR

# 候选因子列表 (按需求给定). str_salience 在 cache 中不可用 → 运行时自动跳过.
CANDIDATE_FACTORS: list[str] = [
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "str_salience",
]

START = "2024-01-01"
END = "2026-06-01"
TRAIN_MONTHS = 6  # 训练窗口长度 (月)
HOLD_DAYS = 20  # 调仓周期 ~1 月
IC_MIN_STOCKS = 30  # 单日 IC 计算需至少 30 只股票
TOP_N = 50  # 选 top-50 等权持仓

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("fusion_02")


# ──────────────────────────────────────────────────────────────────
# 数据准备
# ──────────────────────────────────────────────────────────────────


def _select_available_factors(cache: FactorCache, candidates: list[str]) -> list[str]:
    """从候选因子中筛出在 [START, END] 区间内可用的因子.

    str_salience 等不存在 / 0 覆盖的因子会被跳过, 并打印警告.
    """
    avail = cache.availability(candidates, START, END)
    keep: list[str] = []
    for name in candidates:
        info = avail.get(name)
        if info is None or info.get("matched", 0) == 0:
            print(f"  [skip] {name}: 区间内无数据, 跳过")
            continue
        keep.append(name)
        cov = info.get("coverage", 0.0)
        print(
            f"  [ok]   {name}: matched={info['matched']}/{info['total']} "
            f"coverage={cov:.2%}"
        )
    if not keep:
        raise RuntimeError(
            f"候选因子 {candidates} 在 {START}~{END} 区间内全部不可用, "
            f"请先用 `analysis-v2 factor pool` 计算后重试."
        )
    return keep


# ──────────────────────────────────────────────────────────────────
# IC / IR / 权重计算
# ──────────────────────────────────────────────────────────────────


def _ic_per_date(
    factor: pd.DataFrame, returns: pd.DataFrame, eval_engine: FactorEval
) -> pd.Series:
    """算单因子逐日 IC (Spearman rank)."""
    return eval_engine.ic(factor, returns, method="rank", min_stocks=IC_MIN_STOCKS)


def _ic_stats(ic_series: pd.Series) -> tuple[float, float, float]:
    """从 IC 序列返回 (mean_ic, ir, n)."""
    s = ic_series.dropna()
    n = len(s)
    if n < 5:
        return 0.0, 0.0, float(n)
    mu = float(s.mean())
    sd = float(s.std())
    if sd == 0 or pd.isna(sd):
        return mu, 0.0, float(n)
    ir = mu / sd * np.sqrt(n)
    return mu, float(ir), float(n)


def _weights_ic_only(ic_mean: dict[str, float]) -> dict[str, float]:
    """纯 IC 加权: 权重 ∝ |mean(IC)| (保留符号), 然后按绝对值归一.

    注意: 这里有正有负, 直接归一会引入符号相反的因子;
    对冲掉彼此. 使用 sign-aware 归一: w_k = ic_k / sum(|ic_k|).
    """
    keys = list(ic_mean.keys())
    arr = np.array([ic_mean[k] for k in keys], dtype=float)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    denom = np.abs(arr).sum()
    if denom == 0:
        return dict.fromkeys(keys, 0.0)
    return {k: float(v / denom) for k, v in zip(keys, arr, strict=False)}


def _weights_ic_ir(
    ic_mean: dict[str, float], ic_ir: dict[str, float]
) -> dict[str, float]:
    """IC-IR 加权: 权重 ∝ mean(IC) * IR, IR 提供稳定性惩罚.

    - mean(IC) 决定方向 & 大小
    - IR (=mean/std*sqrt(N)) 惩罚 IC 波动率大的因子
    - 一个 IC 高但 IR 低的因子会被显著降权 (相比纯 IC 加权)
    """
    keys = list(ic_mean.keys())
    arr = np.array([ic_mean[k] * ic_ir[k] for k in keys], dtype=float)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    denom = np.abs(arr).sum()
    if denom == 0:
        # fallback: 退化为等权
        return {k: 1.0 / len(keys) for k in keys}
    return {k: float(v / denom) for k, v in zip(keys, arr, strict=False)}


# ──────────────────────────────────────────────────────────────────
# 合成因子 & 回测
# ──────────────────────────────────────────────────────────────────


def _dynamic_combine(
    weights_per_date: dict[pd.Timestamp, dict[str, float]],
    factor_panels: dict[str, pd.DataFrame],
    ret_panel: pd.DataFrame,
    factors: list[str],
) -> pd.DataFrame:
    """每天用最近一次调仓日的权重动态合成因子面板."""
    sorted_reb = sorted(weights_per_date.keys())
    full = pd.DataFrame(0.0, index=ret_panel.index, columns=ret_panel.columns)
    dates = list(ret_panel.index)
    for d in dates:
        # 找 ≤ d 的最近调仓日
        latest = None
        for sd in sorted_reb:
            if sd <= d:
                latest = sd
            else:
                break
        if latest is None:
            continue
        w = weights_per_date[latest]
        row = sum(w[k] * factor_panels[k].loc[d] for k in factors if k in factor_panels)
        full.loc[d] = row
    return full


def _backtest_pnl(
    combined: pd.DataFrame,
    ret_panel: pd.DataFrame,
    top_n: int = TOP_N,
    hold_days: int = HOLD_DAYS,
) -> pd.Series:
    """月度调仓回测: top_n 等权持仓 → 日收益序列."""
    daily = combined.copy()
    dates = list(daily.index)
    pnl: list[tuple[pd.Timestamp, float]] = []
    trade_idx = list(range(0, len(dates), hold_days))
    for i in trade_idx:
        d = dates[i]
        row = daily.loc[d].dropna()
        if len(row) < top_n:
            continue
        pick = row.nlargest(top_n).index
        end_i = min(i + hold_days, len(dates) - 1)
        for j in range(i + 1, end_i + 1):
            dj = dates[j]
            r = ret_panel.loc[dj]
            pnl.append((dj, float(r.reindex(pick).mean())))
    if not pnl:
        return pd.Series(dtype=float)
    return pd.Series(dict(pnl))


def _metrics(daily_ret: pd.Series) -> dict[str, float]:
    """日收益序列 → 标准绩效指标."""
    if daily_ret.empty:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "max_dd": 0.0,
            "calmar": 0.0,
            "monthly_win": 0.0,
            "n_days": 0,
            "n_months": 0,
        }
    rets = daily_ret.dropna()
    n = len(rets)
    if n == 0:
        return {}
    total = float((1 + rets).prod())
    ann_ret = float(total ** (252 / n) - 1) if n > 0 else 0.0
    sd = float(rets.std())
    sharpe = float(rets.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0
    cum = (1 + rets).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    monthly = (1 + rets).resample("ME").apply(lambda x: x.prod() - 1)
    monthly_win = float((monthly > 0).mean()) if len(monthly) > 0 else 0.0
    return {
        "ann_ret": ann_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "calmar": calmar,
        "monthly_win": monthly_win,
        "n_days": int(n),
        "n_months": len(monthly),
    }


# ──────────────────────────────────────────────────────────────────
# 主流程: 构造三策略权重 → 合成 → 回测
# ──────────────────────────────────────────────────────────────────


def _build_strategies(cache: FactorCache, eval_engine: FactorEval, factors: list[str]):
    """返回三策略的回测日收益 + 每调仓日权重 + IC 统计."""
    factor_panels, ret_panel = cache.with_returns(factors, START, END)

    # 校验数据
    for k in factors:
        if k not in factor_panels or factor_panels[k] is None or factor_panels[k].empty:
            raise RuntimeError(f"因子 {k} 数据缺失")

    # 逐日 IC 序列 (每因子一条)
    ic_by_factor: dict[str, pd.Series] = {
        k: _ic_per_date(factor_panels[k], ret_panel, eval_engine) for k in factors
    }

    dates = list(ret_panel.index)
    rebalance_idx = list(range(HOLD_DAYS, len(dates), HOLD_DAYS))

    baseline_w: dict[pd.Timestamp, dict[str, float]] = {}
    ic_only_w: dict[pd.Timestamp, dict[str, float]] = {}
    ic_ir_w: dict[pd.Timestamp, dict[str, float]] = {}

    # 记录每次调仓的 IC 统计 (用于报告展示稳定性惩罚效果)
    per_rebalance_stats: list[dict] = []

    for i in rebalance_idx:
        d = dates[i]
        # 训练窗口 = 过去 6 月 (~126 个交易日)
        s_idx = max(0, i - int(TRAIN_MONTHS * 21))
        train_dates = dates[s_idx:i]
        if len(train_dates) < 60:
            continue

        # ── baseline: 等权 ──
        baseline_w[d] = {k: 1.0 / len(factors) for k in factors}

        # ── ic_only & ic_ir ──
        ic_mean = {}
        ic_ir = {}
        for k in factors:
            mu, ir, _n = _ic_stats(ic_by_factor[k].loc[train_dates])
            ic_mean[k] = mu
            ic_ir[k] = ir

        ic_only_w[d] = _weights_ic_only(ic_mean)
        ic_ir_w[d] = _weights_ic_ir(ic_mean, ic_ir)

        per_rebalance_stats.append(
            {
                "date": d.strftime("%Y-%m-%d"),
                "ic_mean": {k: round(v, 4) for k, v in ic_mean.items()},
                "ic_ir": {k: round(v, 4) for k, v in ic_ir.items()},
                "w_ic_only": {k: round(v, 4) for k, v in ic_only_w[d].items()},
                "w_ic_ir": {k: round(v, 4) for k, v in ic_ir_w[d].items()},
            }
        )

    base_panel = _dynamic_combine(baseline_w, factor_panels, ret_panel, factors)
    ico_panel = _dynamic_combine(ic_only_w, factor_panels, ret_panel, factors)
    irw_panel = _dynamic_combine(ic_ir_w, factor_panels, ret_panel, factors)

    base_pnl = _backtest_pnl(base_panel, ret_panel)
    ico_pnl = _backtest_pnl(ico_panel, ret_panel)
    irw_pnl = _backtest_pnl(irw_panel, ret_panel)

    return {
        "baseline": (base_pnl, baseline_w),
        "ic_only": (ico_pnl, ic_only_w),
        "ic_ir": (irw_pnl, ic_ir_w),
        "ic_stats": per_rebalance_stats,
    }


# ──────────────────────────────────────────────────────────────────
# 输出
# ──────────────────────────────────────────────────────────────────


def _write_run_dir(content: dict, report_md: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"fusion_02_icir_weighted_{ts}"
    run_dir = CACHE_DIR / "temp" / "research" / "fusion" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(
        json.dumps(content, ensure_ascii=False, indent=2, default=str)
    )
    (run_dir / "report.md").write_text(report_md)
    import subprocess

    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=CACHE_DIR.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        sha = "unknown"
    manifest = {
        "command": "fusion_02_icir_weighted",
        "params": {"start": START, "end": END, "factors": content["params"]["factors"]},
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    return run_dir


def _render_report(
    factors: list[str], m: dict, skipped: list[str], ic_stats: list[dict]
) -> str:
    lines: list[str] = []
    lines.append("# Fusion 02 — IC-IR 加权融合 vs 纯 IC 加权\n")
    lines.append(f"数据范围: {START} → {END}\n")
    lines.append(
        f"训练窗口: {TRAIN_MONTHS} 个月  |  调仓周期: {HOLD_DAYS}d  |  "
        f"持仓: top-{TOP_N} 等权\n"
    )
    lines.append(f"使用因子 ({len(factors)}): {', '.join(factors)}\n")
    if skipped:
        lines.append(f"跳过因子: {', '.join(skipped)} (cache 中无数据)\n")

    lines.append("## 1. 三策略绩效对比\n")
    rows = []
    for name, key in [
        ("baseline (等权)", "baseline"),
        ("ic_only (纯IC加权)", "ic_only"),
        ("ic_ir (IC-IR加权)", "ic_ir"),
    ]:
        s = m[key]
        rows.append(
            {
                "策略": name,
                "年化收益": f"{s.get('ann_ret', 0) * 100:+.2f}%",
                "夏普比": f"{s.get('sharpe', 0):.3f}",
                "最大回撤": f"{s.get('max_dd', 0) * 100:.2f}%",
                "Calmar": f"{s.get('calmar', 0):.2f}",
                "月胜率": f"{s.get('monthly_win', 0) * 100:.1f}%",
                "天数": s.get("n_days", 0),
            }
        )
    df = pd.DataFrame(rows)
    lines.append("```")
    lines.append(df.to_markdown(index=False))
    lines.append("```\n")

    # 最优者
    by_sharpe = max(
        [("baseline", m["baseline"]), ("ic_only", m["ic_only"]), ("ic_ir", m["ic_ir"])],
        key=lambda x: x[1].get("sharpe", 0),
    )
    lines.append(
        f"**最优策略**: {by_sharpe[0]} (Sharpe={by_sharpe[1].get('sharpe', 0):.3f})\n"
    )

    lines.append("## 2. IC-IR 加权 vs 纯 IC 加权 — 稳定性惩罚效果\n")
    lines.append("权重对比 (取最后一次调仓日):\n")
    if ic_stats:
        last = ic_stats[-1]
        rows2 = []
        for k in factors:
            rows2.append(
                {
                    "因子": k,
                    "IC_mean": f"{last['ic_mean'].get(k, 0):+.4f}",
                    "IC_IR": f"{last['ic_ir'].get(k, 0):+.4f}",
                    "w_ic_only": f"{last['w_ic_only'].get(k, 0) * 100:+.2f}%",
                    "w_ic_ir": f"{last['w_ic_ir'].get(k, 0) * 100:+.2f}%",
                }
            )
        df2 = pd.DataFrame(rows2)
        lines.append("```")
        lines.append(df2.to_markdown(index=False))
        lines.append("```\n")
        lines.append(
            "**解读**: IC-IR 加权把 IR 低的因子权重压缩 (即使 IC 高);\n"
            "IR 高 (IC 稳定) 的因子获得相对更大的权重.\n"
        )

    lines.append("## 3. ΔSharpe 对比\n")
    base_s = m["baseline"].get("sharpe", 0)
    ico_s = m["ic_only"].get("sharpe", 0)
    irw_s = m["ic_ir"].get("sharpe", 0)
    lines.append(f"- ic_only  vs baseline: ΔSharpe = {ico_s - base_s:+.3f}")
    lines.append(f"- ic_ir    vs baseline: ΔSharpe = {irw_s - base_s:+.3f}")
    lines.append(f"- ic_ir    vs ic_only: ΔSharpe = {irw_s - ico_s:+.3f}")
    lines.append(
        f"\n**IC-IR 加权相比纯 IC 加权的增量** = "
        f"{irw_s - ico_s:+.3f} (正值说明稳定性惩罚有效)\n"
    )
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    cache = FactorCache()
    eval_engine = FactorEval()

    print("=" * 70)
    print("fusion_02 IC-IR 加权融合 (vs 纯 IC 加权)")
    print("=" * 70)

    print("\n[1] 因子可用性检查:")
    factors = _select_available_factors(cache, CANDIDATE_FACTORS)
    skipped = [f for f in CANDIDATE_FACTORS if f not in factors]
    print(f"  最终使用 {len(factors)} 个因子: {factors}")

    print("\n[2] 构造三策略并回测...")
    out = _build_strategies(cache, eval_engine, factors)
    base_pnl, _ = out["baseline"]
    ico_pnl, _ = out["ic_only"]
    irw_pnl, _ = out["ic_ir"]
    ic_stats = out["ic_stats"]

    m_base = _metrics(base_pnl)
    m_ico = _metrics(ico_pnl)
    m_irw = _metrics(irw_pnl)
    metrics = {"baseline": m_base, "ic_only": m_ico, "ic_ir": m_irw}

    print("\n[3] 三策略绩效:")
    for name, s in metrics.items():
        print(
            f"  {name:10s}  ann_ret={s.get('ann_ret', 0) * 100:+.2f}%  "
            f"sharpe={s.get('sharpe', 0):.3f}  "
            f"max_dd={s.get('max_dd', 0) * 100:.2f}%  "
            f"win={s.get('monthly_win', 0) * 100:.1f}%"
        )

    report_md = _render_report(factors, metrics, skipped, ic_stats)
    print("\n" + report_md)

    content = {
        "strategy": metrics,
        "params": {
            "factors": factors,
            "skipped": skipped,
            "start": START,
            "end": END,
            "train_months": TRAIN_MONTHS,
            "hold_days": HOLD_DAYS,
            "top_n": TOP_N,
            "ic_min_stocks": IC_MIN_STOCKS,
        },
        "ic_stats_per_rebalance": ic_stats,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    run_dir = _write_run_dir(content, report_md)
    print(f"\n结果已写入: {run_dir}")
    print(f"  - result.json    {run_dir / 'result.json'}")
    print(f"  - report.md      {run_dir / 'report.md'}")
    print(f"  - manifest.json  {run_dir / 'manifest.json'}")
    print(f"耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
