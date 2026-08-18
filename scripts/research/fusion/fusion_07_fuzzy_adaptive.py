#!/usr/bin/env python3
"""fusion_07 模糊自适应融合 — 根据市场状态动态调权重.

思路:
  1. 8 个量价因子 + 1 个稳定因子 (8+1=9)
  2. 20d 截面波动率中位数划分市场状态: high_vol / low_vol
  3. 调仓日用过去 6 个月同状态样本算 IC-IR 最优权重
  4. 三种策略对比:
     - baseline: 等权
     - global_ic: 全局 IC-IR 加权
     - fuzzy: 模糊自适应 (状态权重 × 全局权重软融合)

数据范围: 2024-01-01 → 2026-06-01
输出:
  data_cache/temp/research/fusion/fusion_07_fuzzy_adaptive_<ts>/
    ├── result.json
    ├── report.md
    └── manifest.json

用法:
  uv run python3 scripts/research/fusion/fusion_07_fuzzy_adaptive.py
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import datetime

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.config import CACHE_DIR

# 9 个在 2024-01-01 ~ 2026-06-01 全部有完整覆盖率的因子
FACTORS: list[str] = [
    "flow_net_mom_20",  # 20日资金净动量
    "corr_c10_amt20",  # 量价相关性 (corr(close, amount, 20))
    "corr_c10_vol60",  # 成交量相关性 (corr(close, volume, 60))
    "llr_low_corr_amt",  # 低相关量价信号
    "beta",  # 风险暴露
    "mom_1y",  # 一年动量
    "momentum",  # 综合动量
    "close_max_div_min_1m",  # 月内振幅
    "ln_volume_mean_1m",  # 对数成交量均值
]

START = "2024-01-01"
END = "2026-06-01"
TRAIN_MONTHS = 6
HOLD_DAYS = 20
VOL_WINDOW = 20
IC_MIN_STOCKS = 30
TOP_N = 30

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("fusion_07")


# ── 市场状态划分 ──────────────────────────────────────────


def classify_regime(ohlcv: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """横截面 20d 波动率中位数 → 高/低波动二元状态.

    Returns:
        DataFrame(index=date, columns=date — each row is the regime for that day)
        实际返回 Series(date) 的字符串值.
    """
    close = ohlcv["close"]
    daily_ret = close.pct_change()
    vol_20 = daily_ret.rolling(VOL_WINDOW).std()
    cross_median = vol_20.median(axis=1)
    threshold = cross_median.median()
    return (cross_median > threshold).map({True: "high_vol", False: "low_vol"})


# ── IC / 权重工具 ─────────────────────────────────────────


def ic_per_date(
    factor: pd.DataFrame, returns: pd.DataFrame, eval_engine: FactorEval
) -> pd.Series:
    return eval_engine.ic(factor, returns, method="rank", min_stocks=IC_MIN_STOCKS)


def ic_ir_weight(ic_series: pd.Series) -> float:
    s = ic_series.dropna()
    if len(s) < 5:
        return 0.0
    mu = s.mean()
    sd = s.std()
    if sd == 0 or not np.isfinite(sd):
        return 0.0
    return float(mu / sd * np.sqrt(len(s)))


def weights_softmax(scores: dict[str, float]) -> dict[str, float]:
    keys = list(scores.keys())
    arr = np.array([scores[k] for k in keys], dtype=float)
    arr = np.nan_to_num(arr, nan=0.0)
    arr = arr - arr.min()
    if arr.sum() == 0:
        w = np.full(len(arr), 1.0 / len(arr))
    else:
        e = np.exp(arr - arr.max())
        w = e / e.sum()
    return {k: float(v) for k, v in zip(keys, w, strict=False)}


def zscore_and_combine(
    factor_panels: dict[str, pd.DataFrame],
    weights: dict[str, float],
) -> pd.DataFrame:
    """截面 zscore 后加权合成因子面板."""
    out: pd.DataFrame | None = None
    for k, w in weights.items():
        p = factor_panels.get(k)
        if p is None or p.empty:
            continue
        mu = p.mean(axis=1)
        sd = p.std(axis=1).replace(0, np.nan)
        z = p.sub(mu, axis=0).div(sd, axis=0) * w
        if out is None:
            out = z.copy()
        else:
            out = out.add(z, fill_value=0)
    return out if out is not None else pd.DataFrame()


# ── 回测 ──────────────────────────────────────────────────


def backtest_pnl(combined: pd.DataFrame, ret_panel: pd.DataFrame) -> pd.Series:
    dates = combined.index
    if len(dates) == 0:
        return pd.Series(dtype=float)
    records: list[dict] = []
    for i in range(0, len(dates), HOLD_DAYS):
        d = dates[i]
        row = combined.loc[d].dropna()
        if len(row) < max(TOP_N // 2, 10):
            continue
        pick = row.nlargest(min(TOP_N, len(row))).index
        end_i = min(i + HOLD_DAYS, len(dates) - 1)
        for j in range(i + 1, end_i + 1):
            dj = dates[j]
            r = ret_panel.loc[dj].reindex(pick)
            records.append({"date": dj, "ret": float(r.mean())})
    if not records:
        return pd.Series(dtype=float)
    return pd.DataFrame(records).set_index("date")["ret"]


def metrics(daily_ret: pd.Series) -> dict[str, float]:
    if daily_ret.empty:
        return {
            "ann_ret": 0,
            "sharpe": 0,
            "max_dd": 0,
            "calmar": 0,
            "monthly_win": 0,
            "n_days": 0,
        }
    r = daily_ret.dropna()
    n = len(r)
    if n == 0:
        return {
            "ann_ret": 0,
            "sharpe": 0,
            "max_dd": 0,
            "calmar": 0,
            "monthly_win": 0,
            "n_days": 0,
        }
    ann_ret = float(((1 + r).prod()) ** (252 / n) - 1)
    sharpe = float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 0 else 0.0
    cum = (1 + r).cumprod()
    dd = cum / cum.cummax() - 1
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    monthly = (1 + r).resample("ME").apply(lambda x: x.prod() - 1)
    win = float((monthly > 0).mean()) if len(monthly) > 0 else 0.0
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "monthly_win": round(win, 4),
        "n_days": int(n),
    }


# ── 主流程 ──────────────────────────────────────────────


def build_strategies(cache: FactorCache, eval_engine: FactorEval):
    factor_panels, ret_panel = cache.with_returns(FACTORS, START, END)
    ohlcv = cache.load_market_panel(START, END, columns=["close"])
    regime: pd.Series = classify_regime(ohlcv)  # type: ignore[assignment]
    # regime 是 Series(date -> str)

    # 逐因子 IC
    ic_series: dict[str, pd.Series] = {}
    for k in FACTORS:
        fp = factor_panels.get(k)
        if fp is None or fp.empty:
            raise RuntimeError(f"因子 {k} 数据为空")
        ic_series[k] = ic_per_date(fp, ret_panel, eval_engine)

    dates = list(ret_panel.index)
    # 对齐 regime 到 ret_panel 的日期 (regime 可能多几天因 pct_change 产生)
    regime_aligned = regime.reindex(dates).ffill()

    rebalance_idx = list(range(HOLD_DAYS, len(dates), HOLD_DAYS))

    baseline_w: dict[pd.Timestamp, dict[str, float]] = {}
    global_w: dict[pd.Timestamp, dict[str, float]] = {}
    fuzzy_w: dict[pd.Timestamp, dict[str, float]] = {}

    for i in rebalance_idx:
        d = dates[i]
        tsi = max(0, i - int(TRAIN_MONTHS * 21))
        train_dates = dates[tsi:i]
        if len(train_dates) < 60:
            continue

        # baseline: 等权
        baseline_w[d] = {k: 1.0 / len(FACTORS) for k in FACTORS}

        # global_ic: 全局 IC-IR
        global_scores = {
            k: ic_ir_weight(ic_series[k].loc[train_dates]) for k in FACTORS
        }
        global_w[d] = weights_softmax(global_scores)

        # fuzzy: 分状态 IC-IR + 软融合
        cur_state = regime_aligned.loc[d]
        if cur_state not in ("high_vol", "low_vol"):
            cur_state = "low_vol"

        train_mask = regime_aligned.loc[train_dates]
        state_ic: dict[str, dict[str, float]] = {"high_vol": {}, "low_vol": {}}
        for k in FACTORS:
            ic = ic_series[k].loc[train_dates]
            high_mask = train_mask == "high_vol"
            low_mask = train_mask != "high_vol"
            high = ic[high_mask.values].dropna()
            low = ic[low_mask.values].dropna()
            state_ic["high_vol"][k] = ic_ir_weight(high)
            state_ic["low_vol"][k] = ic_ir_weight(low)

        w_high = weights_softmax(state_ic["high_vol"])
        w_low = weights_softmax(state_ic["low_vol"])
        chosen = w_high if cur_state == "high_vol" else w_low
        gw = global_w[d]

        n_state = int((train_mask == cur_state).sum())
        n_total = len(train_dates)
        share = min(0.8, n_state / max(n_total, 1)) if n_total > 0 else 0.0
        fuzzy_raw = {
            k: share * chosen.get(k, 0) + (1 - share) * gw.get(k, 0) for k in FACTORS
        }
        s = sum(fuzzy_raw.values())
        if s > 0:
            fuzzy_raw = {k: fuzzy_raw[k] / s for k in FACTORS}
        fuzzy_w[d] = fuzzy_raw

    # ── 回测: 三种策略分别合成 → 回测 ──
    def _run_strategy(wdict):
        sd = sorted(wdict.keys())
        if not sd:
            return pd.DataFrame()
        # 找到所有因子共有的符号列，合成时只使用这些列
        common_symbols = sorted(
            set.intersection(
                *(
                    set(fp.columns)
                    for fp in factor_panels.values()
                    if fp is not None and not fp.empty
                )
            )
        )
        if not common_symbols:
            return pd.DataFrame()
        out = pd.DataFrame(index=ret_panel.index, columns=common_symbols, dtype=float)
        sd_idx = 0
        for d in dates:
            while sd_idx + 1 < len(sd) and sd[sd_idx + 1] <= d:
                sd_idx += 1
            if d < sd[0]:
                continue
            w = wdict[sd[sd_idx]]
            combined = sum(
                w[k] * factor_panels[k].loc[d].reindex(common_symbols).fillna(0)
                for k in FACTORS
                if k in factor_panels
            )
            out.loc[d] = combined.values if hasattr(combined, "values") else combined
        return out

    base_full = _run_strategy(baseline_w)
    glob_full = _run_strategy(global_w)
    fuzzy_full = _run_strategy(fuzzy_w)

    base_pnl = backtest_pnl(base_full, ret_panel)
    glob_pnl = backtest_pnl(glob_full, ret_panel)
    fuzzy_pnl = backtest_pnl(fuzzy_full, ret_panel)

    # ── 各状态平均权重 ──
    sw: dict[str, dict[str, float]] = {"high_vol": {}, "low_vol": {}}
    for state in ("high_vol", "low_vol"):
        sums = dict.fromkeys(FACTORS, 0.0)
        cnt = 0
        for d, w in fuzzy_w.items():
            st = regime_aligned.loc[d]
            if st == state:
                for k in FACTORS:
                    sums[k] += w.get(k, 0)
                cnt += 1
        if cnt > 0:
            sw[state] = {k: sums[k] / cnt for k in FACTORS}

    n_high = int((regime_aligned == "high_vol").sum())
    n_low = int((regime_aligned == "low_vol").sum())

    return {
        "baseline": metrics(base_pnl),
        "global_ic": metrics(glob_pnl),
        "fuzzy": metrics(fuzzy_pnl),
        "state_weights": sw,
        "n_high_days": n_high,
        "n_low_days": n_low,
        "regime_aligned": regime_aligned,
        "fuzzy_weights": fuzzy_w,
    }


# ── 输出 ────────────────────────────────────────────────


def write_run_dir(content: dict, report_md: str) -> None:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (
        CACHE_DIR / "temp" / "research" / "fusion" / f"fusion_07_fuzzy_adaptive_{ts}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "result.json").write_text(
        json.dumps(content, ensure_ascii=False, indent=2, default=str)
    )
    (run_dir / "report.md").write_text(report_md)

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
        "command": "fusion_07_fuzzy_adaptive",
        "params": {"start": START, "end": END, "factors": FACTORS},
        "git_sha": sha,
        "exit_code": 0,
        "timestamp": ts,
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    print(f"\n结果已写入: {run_dir}")


def render_report(m: dict, sw: dict, n_high: int, n_low: int) -> str:
    lines: list[str] = []
    lines.append("# Fusion 07 — 模糊自适应融合\n")
    lines.append(f"- 数据范围: {START} → {END}")
    lines.append(f"- 因子 ({len(FACTORS)}): {', '.join(FACTORS)}")
    lines.append(f"- 训练窗口: {TRAIN_MONTHS} 月 | 调仓周期: {HOLD_DAYS}日\n")

    lines.append("## 1. 市场状态分布\n")
    lines.append("| 状态 | 交易日数 |")
    lines.append("|------|---------|")
    lines.append(f"| high_vol | {n_high} |")
    lines.append(f"| low_vol  | {n_low} |\n")

    lines.append("## 2. 三策略绩效对比\n")
    lines.append("| Strategy | AnnRet | Sharpe | MaxDD | Calmar | WinRate | NDays |")
    lines.append("|----------|--------|--------|-------|--------|---------|-------|")
    for name in ("baseline", "global_ic", "fuzzy"):
        s = m[name]
        lines.append(
            f"| {name} | {s.get('ann_ret', 0) * 100:+.2f}% | "
            f"{s.get('sharpe', 0):.3f} | {s.get('max_dd', 0) * 100:.2f}% | "
            f"{s.get('calmar', 0):.2f} | "
            f"{s.get('monthly_win', 0) * 100:.1f}% | {s.get('n_days', 0)} |"
        )
    lines.append("")

    lines.append("## 3. 各状态下权重分布 (模糊自适应平均权重)\n")
    for state in ("high_vol", "low_vol"):
        lines.append(f"### 状态 = {state}")
        w = sw.get(state, {})
        if not w:
            lines.append("(无样本)")
            lines.append("")
            continue
        sorted_w = sorted(w.items(), key=lambda x: -x[1])
        lines.append("| 因子 | 权重 |")
        lines.append("|------|------|")
        for k, v in sorted_w:
            lines.append(f"| {k} | {v * 100:.2f}% |")
        lines.append("")

    fz = m["fuzzy"].get("sharpe", 0)
    bl = m["baseline"].get("sharpe", 0)
    gl = m["global_ic"].get("sharpe", 0)
    best_name = "fuzzy"
    best_sharpe = fz
    if bl > best_sharpe:
        best_name, best_sharpe = "baseline", bl
    if gl > best_sharpe:
        best_name, best_sharpe = "global_ic", gl

    lines.append("## 4. 结论\n")
    lines.append(f"- **最优策略**: {best_name} (Sharpe={best_sharpe:.3f})")
    lines.append(f"- fuzzy vs baseline  ΔSharpe = {fz - bl:+.3f}")
    lines.append(f"- fuzzy vs global_ic ΔSharpe = {fz - gl:+.3f}\n")

    # 权重差异摘要: 高低波动状态下权重最大的因子
    lines.append("### 附件: 高/低波动状态下权重差异最大的因子\n")
    if sw.get("high_vol") and sw.get("low_vol"):
        diffs = {k: sw["high_vol"].get(k, 0) - sw["low_vol"].get(k, 0) for k in FACTORS}
        sorted_diff = sorted(diffs.items(), key=lambda x: -abs(x[1]))
        lines.append("| 因子 | high_vol - low_vol |")
        lines.append("|------|-------------------|")
        for k, v in sorted_diff:
            lines.append(f"| {k} | {v * 100:+.2f}% |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    cache = FactorCache()
    eval_engine = FactorEval()

    print("=" * 70)
    print("fusion_07 模糊自适应融合")
    print("=" * 70)

    print("[1] 检查因子可用性...")
    for name in FACTORS:
        df = cache.get(name, START, END)
        if df is None or df.empty:
            raise RuntimeError(f"因子 {name} 在 {START}~{END} 区间数据为空")
    print(f"    {len(FACTORS)} 个因子均可用")

    print("[2] 构建策略...")
    out = build_strategies(cache, eval_engine)
    report_md = render_report(
        out, out["state_weights"], out["n_high_days"], out["n_low_days"]
    )
    print(report_md)

    content: dict = {
        "strategy": {
            "baseline": out["baseline"],
            "global_ic": out["global_ic"],
            "fuzzy": out["fuzzy"],
        },
        "weights": {
            "state_days": {
                "high_vol": out["n_high_days"],
                "low_vol": out["n_low_days"],
            },
            "state_weights": out["state_weights"],
        },
        "params": {
            "factors": FACTORS,
            "start": START,
            "end": END,
            "train_months": TRAIN_MONTHS,
            "hold_days": HOLD_DAYS,
            "vol_window": VOL_WINDOW,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    write_run_dir(content, report_md)
    print(f"\n耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
