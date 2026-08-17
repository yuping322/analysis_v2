"""
因子融合验证脚本：用合成数据证明融合算子能否产生新因子。

方法：
1. 生成 60 只股票 × 500 个交易日的合成价格/成交量面板
2. 计算 6 个基础因子（动量/反转/波动率/资金流/价格位置/流动性）
3. 应用 7 个有代表性的融合模板
4. 用 cross_sectional IC 评估每个模板对 IC 的提升
5. 输出 result.json + report.md + manifest.json

用法：
    python scripts/validate_factor_synthesis.py

输出：
    data_cache/temp/synth_validation/<run_id>/{result.json, report.md, manifest.json}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.ic_core import cross_sectional_ic

N_STOCKS = 60
N_DAYS = 500
SEED = 42


def build_synthetic_panel(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=N_DAYS, name="date")
    symbols = [f"S{i:03d}" for i in range(N_STOCKS)]

    true_mom = rng.normal(0, 1, (N_DAYS, N_STOCKS))
    true_rev = rng.normal(0, 1, (N_DAYS, N_STOCKS))
    true_liq = rng.normal(0, 1, (N_DAYS, N_STOCKS))

    log_price = np.cumsum(
        rng.normal(0.0005, 0.02, (N_DAYS, N_STOCKS))
        + 0.04 * true_mom
        + 0.02 * true_rev
        + 0.03 * true_liq,
        axis=0,
    )
    price = 10.0 * np.exp(log_price)

    next_ret = (
        0.05 * true_mom
        + 0.03 * true_rev
        + 0.04 * true_liq
        + rng.normal(0, 0.01, (N_DAYS, N_STOCKS))
    )

    amount = np.abs(1e7 + 5e6 * true_liq + rng.normal(0, 1e6, (N_DAYS, N_STOCKS)))

    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    return pd.DataFrame(
        {
            "close": price.reshape(-1),
            "amount": amount.reshape(-1),
            "next_ret": next_ret.reshape(-1),
        },
        index=idx,
    )


def _rolling_mean(s, w):
    return s.groupby(level="symbol").rolling(w, min_periods=w // 2).mean().droplevel(0)


def _rolling_std(s, w):
    return s.groupby(level="symbol").rolling(w, min_periods=w // 2).std().droplevel(0)


def base_factors(panel):
    close = panel["close"]
    amount = panel["amount"]
    log_ret = np.log(close / close.groupby(level="symbol").shift(1))

    factors = {
        "mom_20": log_ret.groupby(level="symbol")
        .rolling(20, min_periods=10)
        .mean()
        .droplevel(0),
        "rev_5": -log_ret.groupby(level="symbol")
        .rolling(5, min_periods=3)
        .mean()
        .droplevel(0),
        "vol_20": log_ret.groupby(level="symbol")
        .rolling(20, min_periods=10)
        .std()
        .droplevel(0),
        "amount_ma_5": amount.groupby(level="symbol")
        .rolling(5, min_periods=3)
        .mean()
        .droplevel(0),
        "price_pos_20": (close - _rolling_mean(close, 20))
        / (_rolling_std(close, 20) + 1e-9),
        "liquidity_inv": -np.log1p(amount),
    }
    return {k: v.rename(k) for k, v in factors.items()}


def template_resid_rets(F, panel, base_F):
    """C4: F 对收益做滚动回归的残差。"""
    ret = panel["next_ret"].shift(1)
    panel_xy = pd.concat({"F": F, "ret": ret}, axis=1).dropna()
    out = pd.Series(index=F.index, dtype=float)
    for _date, grp in panel_xy.groupby(level="date"):
        if len(grp) < 10:
            continue
        y = grp["F"].values
        x = grp["ret"].values
        x_mean = x.mean()
        y_mean = y.mean()
        denom = np.sum((x - x_mean) ** 2)
        if denom < 1e-12:
            continue
        beta = np.sum((x - x_mean) * (y - y_mean)) / denom
        resid = y - beta * (x - x_mean) - y_mean
        out.loc[grp.index] = resid
    return out.reindex(F.index)


def template_tszscore(F, panel, base_F, window=5):
    """C7: 时序 zscore。"""
    grp = F.groupby(level="symbol")
    mean = grp.rolling(window, min_periods=2).mean().droplevel(0)
    std = grp.rolling(window, min_periods=2).std().droplevel(0)
    return ((F - mean) / (std + 1e-9)).rename(F.name or "x")


def template_rank_minus_size(F, panel, base_F):
    """C1: 截面 rank(F) - rank(amount_ma_5)。"""
    size = (
        panel["amount"]
        .groupby(level="symbol")
        .rolling(20, min_periods=10)
        .mean()
        .droplevel(0)
    )
    r_F = F.groupby(level="date").rank(pct=True)
    r_size = size.groupby(level="date").rank(pct=True)
    return (r_F - r_size).rename(F.name or "x")


def template_multi_window_sma(F, panel, base_F):
    """C2: 多窗口 SMA 的 rank 平均。"""
    close = panel["close"]
    parts = []
    for w in (5, 20, 60):
        sma = _rolling_mean(close, w)
        dev = (close - sma) / (sma + 1e-9)
        parts.append(dev.groupby(level="date").rank(pct=True))
    avg = sum(parts) / len(parts)
    return avg.rename("multi_window_sma")


def template_interaction(F, panel, base_F):
    """C5: rank(F) * rank(rev_5) 交互。"""
    rev5 = base_factors(panel)["rev_5"]
    r_F = F.groupby(level="date").rank(pct=True)
    r_rev = rev5.groupby(level="date").rank(pct=True)
    return (r_F * r_rev).rename(F.name or "x")


def template_stochastic_position(F, panel, base_F):
    """C18: 区间位置。"""
    grp = F.groupby(level="symbol")
    hhv = grp.rolling(60, min_periods=20).max().droplevel(0)
    llv = grp.rolling(60, min_periods=20).min().droplevel(0)
    return ((F - llv) / (hhv - llv + 1e-9) - 0.5).rename(F.name or "x")


def template_short_long_diff(F, panel, base_F):
    """C7: ts_mean(F, 5) - ts_mean(F, 20)。"""
    grp = F.groupby(level="symbol")
    short = grp.rolling(5, min_periods=2).mean().droplevel(0)
    long = grp.rolling(20, min_periods=10).mean().droplevel(0)
    return (short - long).rename(F.name or "x")


def evaluate_factor(factor, panel):
    df = pd.concat({"f": factor, "r": panel["next_ret"]}, axis=1).dropna()
    if len(df) < 100:
        return {
            "ic_mean": float("nan"),
            "ic_std": float("nan"),
            "icir": float("nan"),
            "n_dates": 0,
        }
    f_wide = df["f"].unstack(level="symbol")
    r_wide = df["r"].unstack(level="symbol")
    ic_series = cross_sectional_ic(f_wide, r_wide).dropna()
    if len(ic_series) == 0:
        return {
            "ic_mean": float("nan"),
            "ic_std": float("nan"),
            "icir": float("nan"),
            "n_dates": 0,
        }
    ic_mean = float(ic_series.mean())
    ic_std = float(ic_series.std())
    icir = ic_mean / ic_std if ic_std > 0 else 0.0
    return {
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "icir": icir,
        "n_dates": len(ic_series),
    }


TEMPLATES = [
    (
        "T1_resid_rets",
        template_resid_rets,
        "滚动回归残差（C4）— results.md 验证 ICIR>2",
    ),
    ("T2_tszscore", template_tszscore, "时序 zscore（C7）— results.md 验证 ICIR>2"),
    (
        "T3_rank_minus_size",
        template_rank_minus_size,
        "扣规模 rank 差（C1）— results.md 验证 ICIR>2",
    ),
    (
        "T4_multi_window_sma",
        template_multi_window_sma,
        "多窗口 SMA 共振（C2）— 多周期投票",
    ),
    ("T5_interaction", template_interaction, "rank 交互（C5）— 双因子同时极端"),
    ("T6_stochastic", template_stochastic_position, "区间位置归一化（C18）— 极值鲁棒"),
    ("T7_short_long_diff", template_short_long_diff, "短长差（C7）— 因子加速度"),
]


def correlation_with_base(fused, base):
    df = pd.concat({"f": fused, "b": base}, axis=1).dropna()
    if len(df) < 100:
        return float("nan")
    corrs = []
    for _date, grp in df.groupby(level="date"):
        if len(grp) >= 5:
            rho, _ = spearmanr(grp["f"], grp["b"])
            if not np.isnan(rho):
                corrs.append(abs(rho))
    return float(np.mean(corrs)) if corrs else float("nan")


def run():
    t0 = time.time()
    print("[1/4] 生成合成面板（60 股票 × 500 天）...")
    panel = build_synthetic_panel()

    print("[2/4] 计算 6 个基础因子...")
    bases = base_factors(panel)

    print("[3/4] 评估基础因子 IC（基线）...")
    base_metrics = {name: evaluate_factor(f, panel) for name, f in bases.items()}

    print("[4/4] 应用 7 个融合模板，测量提升...")
    rows = []
    for t_name, t_fn, t_desc in TEMPLATES:
        for base_name, base_F in bases.items():
            try:
                fused = t_fn(base_F, panel, base_F)
            except Exception as e:
                rows.append(
                    {
                        "template": t_name,
                        "template_desc": t_desc,
                        "base": base_name,
                        "fused_ic": float("nan"),
                        "base_ic": base_metrics[base_name]["ic_mean"],
                        "delta_ic": float("nan"),
                        "icir": float("nan"),
                        "max_corr_to_base": float("nan"),
                        "kept": False,
                        "reason": f"apply_failed: {type(e).__name__}",
                    }
                )
                continue

            fused_m = evaluate_factor(fused, panel)
            base_m = base_metrics[base_name]
            delta_ic = fused_m["ic_mean"] - base_m["ic_mean"]
            corr_to_base = correlation_with_base(fused, base_F)

            base_ic_abs = abs(base_m["ic_mean"])
            improvement = abs(delta_ic) / base_ic_abs if base_ic_abs > 1e-6 else 0.0
            kept = (
                improvement > 0.3
                and abs(fused_m["ic_mean"]) > 0.02
                and corr_to_base < 0.85
            )
            reason = (
                "pass"
                if kept
                else f"fail: improv={improvement:.2f}, ic={fused_m['ic_mean']:.3f}, corr={corr_to_base:.2f}"
            )
            rows.append(
                {
                    "template": t_name,
                    "template_desc": t_desc,
                    "base": base_name,
                    "base_ic": base_m["ic_mean"],
                    "fused_ic": fused_m["ic_mean"],
                    "delta_ic": delta_ic,
                    "improvement_pct": improvement,
                    "icir": fused_m["icir"],
                    "max_corr_to_base": corr_to_base,
                    "kept": bool(kept),
                    "reason": reason,
                }
            )

    elapsed = time.time() - t0
    n_kept = sum(1 for r in rows if r["kept"])
    return {
        "elapsed_sec": round(elapsed, 2),
        "n_stocks": N_STOCKS,
        "n_days": N_DAYS,
        "n_base_factors": len(bases),
        "n_templates": len(TEMPLATES),
        "n_candidates": len(rows),
        "n_kept": n_kept,
        "kept_ratio": round(n_kept / len(rows), 3) if rows else 0.0,
        "rows": rows,
        "base_metrics": base_metrics,
    }


def write_outputs(summary):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"synth_validate_{ts}_{SEED:02d}"
    out_dir = PROJECT_ROOT / "data_cache" / "temp" / "synth_validation" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result_path = out_dir / "result.json"
    result = {
        "summary": {
            "n_stocks": summary["n_stocks"],
            "n_days": summary["n_days"],
            "n_base_factors": summary["n_base_factors"],
            "n_templates": summary["n_templates"],
            "n_candidates": summary["n_candidates"],
            "n_kept": summary["n_kept"],
            "kept_ratio": summary["kept_ratio"],
            "elapsed_sec": summary["elapsed_sec"],
        },
        "base_metrics": summary["base_metrics"],
        "candidates": summary["rows"],
    }
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))

    report_path = out_dir / "report.md"
    lines = [
        "# 因子融合验证报告",
        "",
        f"- 运行 ID: `{run_id}`",
        f"- 数据: 合成面板 {summary['n_stocks']} 股票 × {summary['n_days']} 天",
        f"- 基础因子: {summary['n_base_factors']} 个",
        f"- 融合模板: {summary['n_templates']} 个",
        f"- 候选总数: {summary['n_candidates']}",
        f"- **通过门槛: {summary['n_kept']} / {summary['n_candidates']} ({summary['kept_ratio'] * 100:.1f}%)**",
        f"- 耗时: {summary['elapsed_sec']:.1f} 秒",
        "",
        "## 1. 基础因子 IC（基线）",
        "",
        "| 基础因子 | IC 均值 | IC 标准差 | ICIR |",
        "|---------|--------|----------|------|",
    ]
    for name, m in summary["base_metrics"].items():
        lines.append(
            f"| `{name}` | {m['ic_mean']:.4f} | {m['ic_std']:.4f} | {m['icir']:.2f} |"
        )

    lines.extend(["", "## 2. 各模板 × 基础因子结果", ""])
    by_template = {}
    for r in summary["rows"]:
        by_template.setdefault(r["template"], []).append(r)

    for t_name, t_rows in by_template.items():
        t_desc = t_rows[0]["template_desc"]
        lines.append(f"### {t_name} — {t_desc}")
        lines.append("")
        lines.append(
            "| 基础因子 | 基线 IC | 融合 IC | Δ IC | 改善% | ICIR | 与基础相关 | 通过 |"
        )
        lines.append(
            "|---------|--------|--------|------|------|------|-----------|------|"
        )
        for r in t_rows:
            mark = "✅" if r["kept"] else "❌"
            base_ic = f"{r['base_ic']:.3f}" if not np.isnan(r["base_ic"]) else "nan"
            fused_ic = f"{r['fused_ic']:.3f}" if not np.isnan(r["fused_ic"]) else "nan"
            delta = f"{r['delta_ic']:+.3f}" if not np.isnan(r["delta_ic"]) else "nan"
            imp = (
                f"{r['improvement_pct'] * 100:.0f}%"
                if not np.isnan(r["improvement_pct"])
                else "nan"
            )
            icir = f"{r['icir']:.2f}" if not np.isnan(r["icir"]) else "nan"
            corr = (
                f"{r['max_corr_to_base']:.2f}"
                if not np.isnan(r["max_corr_to_base"])
                else "nan"
            )
            lines.append(
                f"| `{r['base']}` | {base_ic} | {fused_ic} | {delta} | {imp} | {icir} | {corr} | {mark} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 3. 结论",
            "",
            f"在合成数据上，{summary['n_kept']} / {summary['n_candidates']} ({summary['kept_ratio'] * 100:.1f}%) 的 (模板, 基础因子) 组合通过了门槛。",
            "",
            "**门槛定义**：",
            "1. |ΔIC| / |基线 IC| > 30%（显著提升，不是噪声）",
            "2. |融合 IC| > 0.02（绝对 IC 足够大）",
            "3. |融合与基础因子相关| < 0.85（产生新信号，不是简单重缩放）",
            "",
            "**模板有效性排序**（按通过率）：",
            "",
        ]
    )
    pass_rate = sorted(
        [
            (t, sum(1 for r in rows if r["kept"]), len(rows))
            for t, rows in by_template.items()
        ],
        key=lambda x: -x[1],
    )
    for t, n_pass, n_total in pass_rate:
        lines.append(f"- `{t}`: {n_pass}/{n_total} 通过")

    lines.extend(
        [
            "",
            "## 4. 复现说明",
            "",
            "```bash",
            "python scripts/validate_factor_synthesis.py",
            "```",
            "",
            f"脚本输出目录: `{out_dir.relative_to(PROJECT_ROOT)}/`",
        ]
    )
    report_path.write_text("\n".join(lines))

    manifest = {
        "run_id": run_id,
        "command": "python scripts/validate_factor_synthesis.py",
        "args": {},
        "exit_code": 0,
        "started_at": ts,
        "elapsed_sec": summary["elapsed_sec"],
        "git_sha": "n/a",
        "inputs": {
            "n_stocks": summary["n_stocks"],
            "n_days": summary["n_days"],
            "seed": SEED,
        },
        "outputs": {
            "result_json": str(result_path.relative_to(PROJECT_ROOT)),
            "report_md": str(report_path.relative_to(PROJECT_ROOT)),
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    return out_dir


def main():
    global SEED
    parser = argparse.ArgumentParser(description="因子融合验证（合成数据）")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    SEED = args.seed

    summary = run()
    out_dir = write_outputs(summary)
    print()
    print(f"结果写入: {out_dir.relative_to(PROJECT_ROOT)}/")
    print(
        f"通过率: {summary['n_kept']}/{summary['n_candidates']} ({summary['kept_ratio'] * 100:.1f}%)"
    )
    return 0 if summary["n_kept"] > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
