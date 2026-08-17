#!/usr/bin/env python3
"""Task 01 — Walk-forward Top-4 策略稳定性验证 (2018 → 2025).

每年一个 walk-forward 窗口, 全年固定权重.
Fusion_RiskParity 每年初用上一年全年 LS 日收益标准差计算逆波动率权重.

Top-4:
  - ML_S3_LiqOnly:       liquidity_amihud 单因子
  - Fusion_RiskParity:   8 因子逆波动率加权
  - ML_S1_YoyOnly:       yoy_eps_q 单因子
  - ML_S8_GrowthDefense: dim_quality + yoy_eps_q 等权

Walk-forward: 每年窗口 (2018 .. 2025), 每年内固定权重, 20d 调仓 Top-30.

输出: data_cache/temp/research/task01_walkforward_top4/report.md + result.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import print_table

START = "2018-01-01"
END = "2025-12-31"
YEARS = list(range(2018, 2026))

OUT_DIR = Path("data_cache/temp/research/task01_walkforward_top4")
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUT_DIR / "report.md"
RESULT_PATH = OUT_DIR / "result.json"

TOP_N = 30
REBAL_DAYS = 20

STRATEGY_NAMES = [
    "ML_S3_LiqOnly",
    "Fusion_RiskParity",
    "ML_S1_YoyOnly",
    "ML_S8_GrowthDefense",
]

FUSION_FACTORS = [
    "corr_c10_amt20",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
    "corr_c10_only",
]


def _rank_pct(panel: pd.DataFrame) -> pd.DataFrame:
    return panel.rank(axis=1, pct=True)


def _common_intersect(*dfs: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
    idx = dfs[0].index
    cols = dfs[0].columns
    for d in dfs[1:]:
        idx = idx.intersection(d.index)
        cols = cols.intersection(d.columns)
    return idx, cols


def _load_factor(
    cache: FactorCache, name: str, start: str, end: str, fallback: str | None = None
) -> pd.DataFrame:
    p = cache.get(name, start, end, ffill_days=5, ohlcv_fallback=False)
    if (p is None or p.empty or p.notna().sum().sum() == 0) and fallback:
        p2 = cache.get(fallback, start, end, ffill_days=5, ohlcv_fallback=False)
        if p2 is not None and not p2.empty and p2.notna().sum().sum() > 0:
            return p2
    return p if (p is not None and not p.empty) else pd.DataFrame()


def load_factors_for_year(cache: FactorCache, year: int) -> dict[str, pd.DataFrame]:
    sy, ey = f"{year}-01-01", f"{year}-12-31"
    result: dict[str, pd.DataFrame] = {}

    liq = _load_factor(cache, "liquidity_amihud", sy, ey, fallback="liquidity")
    if liq is not None and not liq.empty:
        result["liquidity_amihud"] = liq

    yoy = _load_factor(cache, "yoy_eps_q", sy, ey, fallback="yoy_eps")
    if yoy is not None and not yoy.empty:
        result["yoy_eps_q"] = yoy

    dq = cache.get("dim_quality", sy, ey, ffill_days=5, ohlcv_fallback=False)
    if dq is not None and not dq.empty and dq.notna().sum().sum() > 0:
        result["dim_quality"] = dq

    for fn in FUSION_FACTORS:
        p = cache.get(fn, sy, ey, ffill_days=5, ohlcv_fallback=False)
        if p is not None and not p.empty and p.notna().sum().sum() > 0:
            result[fn] = p

    return result


def build_composite(
    strategy: str,
    factors: dict[str, pd.DataFrame],
    year: int,
    prev_ls_std: pd.Series | None = None,
) -> pd.DataFrame:
    sy, ey = f"{year}-01-01", f"{year}-12-31"

    if strategy == "ML_S3_LiqOnly":
        p = factors.get("liquidity_amihud")
        if p is None or p.empty:
            return pd.DataFrame()
        r = _rank_pct(-p.loc[sy:ey])
        return r.dropna(axis=1, how="all")

    if strategy == "ML_S1_YoyOnly":
        p = factors.get("yoy_eps_q")
        if p is None or p.empty:
            return pd.DataFrame()
        r = _rank_pct(p.loc[sy:ey])
        return r.dropna(axis=1, how="all")

    if strategy == "ML_S8_GrowthDefense":
        dq = factors.get("dim_quality")
        yoy = factors.get("yoy_eps_q")
        if dq is None or yoy is None or dq.empty or yoy.empty:
            return pd.DataFrame()
        dq_r = _rank_pct(dq.loc[sy:ey])
        yoy_r = _rank_pct(yoy.loc[sy:ey])
        idx, cols = _common_intersect(dq_r, yoy_r)
        if len(idx) < 5 or len(cols) < TOP_N:
            return pd.DataFrame()
        return ((dq_r.loc[idx, cols] + yoy_r.loc[idx, cols]) / 2.0).dropna(
            axis=1, how="all"
        )

    if strategy == "Fusion_RiskParity":
        avail = [n for n in FUSION_FACTORS if n in factors]
        if not avail:
            return pd.DataFrame()
        panels = {}
        for n in avail:
            sub = factors[n].loc[sy:ey]
            if sub.empty or sub.notna().sum().sum() == 0:
                continue
            panels[n] = _rank_pct(sub).dropna(axis=1, how="all")

        if not panels:
            return pd.DataFrame()

        # 逆波动率权重
        if prev_ls_std is not None and not prev_ls_std.dropna().empty:
            inv = 1.0 / prev_ls_std.reindex(panels.keys()).replace(0, np.nan)
            inv = inv.fillna(0.0)
            total = inv.sum()
            if total > 0 and np.isfinite(total):
                weights = {n: float(inv[n] / total) for n in panels}
            else:
                weights = {n: 1.0 / len(panels) for n in panels}
        else:
            weights = {n: 1.0 / len(panels) for n in panels}

        panels_list = list(panels.values())
        idx, cols = _common_intersect(*panels_list)
        if len(idx) < 5 or len(cols) < TOP_N:
            return pd.DataFrame()

        composite = pd.DataFrame(0.0, index=idx, columns=cols)
        for n, w in weights.items():
            composite += panels[n].loc[idx, cols] * w
        return composite

    raise ValueError(f"Unknown strategy: {strategy}")


def compute_factor_ls_std(
    factors: dict[str, pd.DataFrame], returns: pd.DataFrame, year: int
) -> pd.Series:
    """计算各因子在该年的 LS 日收益标准差."""
    sy, ey = f"{year}-01-01", f"{year}-12-31"
    result: dict[str, float] = {}
    for n, p in factors.items():
        sub = p.loc[sy:ey]
        ret = returns.loc[sy:ey]
        common_c = sub.columns.intersection(ret.columns)
        common_d = sub.index.intersection(ret.index)
        if len(common_c) < TOP_N or len(common_d) < 20:
            result[n] = np.nan
            continue
        f = sub.loc[common_d, common_c]
        r = ret.loc[common_d, common_c]
        daily: list[float] = []
        for dt in f.index:
            row_f = f.loc[dt].dropna()
            row_r = r.loc[dt]
            common = row_f.index.intersection(row_r.dropna().index)
            if len(common) < TOP_N * 2:
                continue
            top = row_f.loc[common].nlargest(TOP_N)
            bot = row_f.loc[common].nsmallest(TOP_N)
            ls = float(row_r.loc[top.index].mean() - row_r.loc[bot.index].mean())
            daily.append(ls)
        if len(daily) >= 20:
            result[n] = float(pd.Series(daily).std() * np.sqrt(252))
        else:
            result[n] = np.nan
    return pd.Series(result)


def topk_backtest_20d(composite: pd.DataFrame, returns: pd.DataFrame) -> dict:
    common_d = composite.index.intersection(returns.index)
    if len(common_d) < REBAL_DAYS:
        return {
            "ann_ret": np.nan,
            "sharpe": np.nan,
            "mdd": np.nan,
            "n_days": 0,
            "win_rate": np.nan,
        }

    daily_rets: list[float] = []
    trade_dates = [d for d in common_d]
    pos: set[str] | None = None

    for i, dt in enumerate(trade_dates):
        is_rebal = i % REBAL_DAYS == 0
        if is_rebal:
            fv = composite.loc[dt].dropna()
            rv = returns.loc[dt]
            common = fv.index.intersection(rv.dropna().index)
            if len(common) < TOP_N:
                daily_rets.append(np.nan)
                pos = None
                continue
            pos = set(fv.loc[common].nlargest(TOP_N).index)
        if pos is None or len(pos) == 0:
            daily_rets.append(np.nan)
            continue
        rv = returns.loc[dt]
        holders = [s for s in pos if s in rv.index and not np.isnan(rv[s])]
        if not holders:
            daily_rets.append(0.0)
            continue
        daily_rets.append(float(rv[holders].mean()))

    s = pd.Series(daily_rets, index=trade_dates).dropna()
    if len(s) < 10:
        return {
            "ann_ret": np.nan,
            "sharpe": np.nan,
            "mdd": np.nan,
            "n_days": len(s),
            "win_rate": np.nan,
        }

    mean_d = float(s.mean())
    std_d = float(s.std())
    if std_d <= 0:
        return {
            "ann_ret": mean_d * 252,
            "sharpe": np.nan,
            "mdd": np.nan,
            "n_days": len(s),
            "win_rate": float((s > 0).mean()),
        }

    ann = mean_d * 252
    sharpe = (mean_d / std_d) * np.sqrt(252) if std_d > 1e-10 else np.nan
    cum = (1 + s).cumprod()
    mdd = float((cum / cum.cummax() - 1).min())
    wr = float((s > 0).mean())
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": len(s),
        "win_rate": wr,
    }


def yearly_ic_summary(composite: pd.DataFrame, returns: pd.DataFrame) -> dict:
    common_c = composite.columns.intersection(returns.columns)
    common_d = composite.index.intersection(returns.index)
    if len(common_d) < 10 or len(common_c) < TOP_N:
        return {"mean_ic": np.nan, "ir": np.nan, "n_days": 0}
    f = composite.loc[common_d, common_c]
    r = returns.loc[common_d, common_c].shift(-1).iloc[:-1]
    f = f.iloc[:-1]
    ev = FactorEval()
    ic = ev.ic(f, r, method="rank", min_stocks=TOP_N)
    s = ev.ic_summary(ic)
    return {
        "mean_ic": s.get("mean_ic", np.nan),
        "ir": s.get("ir", np.nan),
        "n_days": s.get("n_days", 0),
    }


def main() -> None:
    t0 = time.time()
    cache = FactorCache()
    returns = cache.daily_returns(START, END)
    print(f"Returns: {len(returns)}d x {len(returns.columns)} stocks")

    yearly_metrics: dict[str, dict[int, dict]] = {s: {} for s in STRATEGY_NAMES}
    yearly_ic: dict[str, dict[int, dict]] = {s: {} for s in STRATEGY_NAMES}
    weight_log: dict[int, dict] = {}

    prev_ls_std: pd.Series | None = None

    for year in YEARS:
        print(f"\n=== {year} ===")
        factors = load_factors_for_year(cache, year)
        print(f"  Factors loaded: {list(factors.keys())}")

        for strat in STRATEGY_NAMES:
            composite = build_composite(strat, factors, year, prev_ls_std)
            if composite.empty:
                yearly_metrics[strat][year] = {
                    "ann_ret": np.nan,
                    "sharpe": np.nan,
                    "mdd": np.nan,
                    "n_days": 0,
                    "win_rate": np.nan,
                }
                yearly_ic[strat][year] = {"mean_ic": np.nan, "ir": np.nan, "n_days": 0}
                print(f"  {strat:<22s} SKIP")
                continue

            bt = topk_backtest_20d(composite, returns)
            ic = yearly_ic_summary(composite, returns)
            yearly_metrics[strat][year] = bt
            yearly_ic[strat][year] = ic
            print(
                f"  {strat:<22s} AnnRet={bt['ann_ret'] * 100 if not np.isnan(bt['ann_ret']) else float('nan'):+.2f}%"
                f" Sharpe={bt['sharpe'] if not np.isnan(bt['sharpe']) else float('nan'):.2f}"
                f" MDD={bt['mdd'] * 100 if not np.isnan(bt['mdd']) else float('nan'):.2f}%"
                f" IC={ic['mean_ic'] if not np.isnan(ic['mean_ic']) else float('nan'):+.4f}"
            )

        # 对 Fusion_RiskParity, 用当年数据算各因子 LS 日收益标准差给下一年
        fusion_names = [n for n in FUSION_FACTORS if n in factors]
        if fusion_names:
            f_avail = {n: factors[n] for n in fusion_names}
            prev_ls_std = compute_factor_ls_std(f_avail, returns, year)
            weight_log[year] = {
                k: round(v, 6) for k, v in prev_ls_std.dropna().to_dict().items()
            }
        else:
            prev_ls_std = pd.Series(dtype=float)

    # ── Summary table ──
    rows = []
    for strat in STRATEGY_NAMES:
        valid_ys = [
            y
            for y in YEARS
            if not np.isnan(yearly_metrics[strat][y].get("ann_ret", np.nan))
        ]
        if not valid_ys:
            rows.append(
                {
                    "Strategy": strat,
                    "AvgAnnRet(%)": float("nan"),
                    "AvgSharpe": float("nan"),
                    "AvgMDD(%)": float("nan"),
                    "AvgWinRate": float("nan"),
                    "AvgIC": float("nan"),
                    "AvgIR": float("nan"),
                    "N_Years": 0,
                }
            )
            continue
        anns = [yearly_metrics[strat][y]["ann_ret"] for y in valid_ys]
        shps = [
            yearly_metrics[strat][y]["sharpe"]
            for y in valid_ys
            if not np.isnan(yearly_metrics[strat][y].get("sharpe", np.nan))
        ]
        mdds = [yearly_metrics[strat][y]["mdd"] for y in valid_ys]
        wrs = [
            yearly_metrics[strat][y]["win_rate"]
            for y in valid_ys
            if not np.isnan(yearly_metrics[strat][y].get("win_rate", np.nan))
        ]
        ics = [
            yearly_ic[strat][y]["mean_ic"]
            for y in valid_ys
            if not np.isnan(yearly_ic[strat][y].get("mean_ic", np.nan))
        ]
        irs = [
            yearly_ic[strat][y]["ir"]
            for y in valid_ys
            if not np.isnan(yearly_ic[strat][y].get("ir", np.nan))
        ]
        rows.append(
            {
                "Strategy": strat,
                "AvgAnnRet(%)": round(float(np.mean(anns)) * 100, 2),
                "AvgSharpe": round(float(np.mean(shps)), 3) if shps else float("nan"),
                "AvgMDD(%)": round(float(np.mean(mdds)) * 100, 2),
                "AvgWinRate": round(float(np.mean(wrs)), 4) if wrs else float("nan"),
                "AvgIC": round(float(np.mean(ics)), 4) if ics else float("nan"),
                "AvgIR": round(float(np.mean(irs)), 3) if irs else float("nan"),
                "N_Years": len(valid_ys),
            }
        )
    summary_df = pd.DataFrame(rows)

    # ── Write report.md ──
    lines: list[str] = []
    lines.append("# Task 01 — Walk-forward Top-4 策略稳定性验证 (2018 → 2025)\n")
    lines.append(f"\n**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    lines.append(
        f"\n**参数**: Top-N={TOP_N}, 调仓周期={REBAL_DAYS}d, 等权持仓, 日度成交价\n"
    )

    lines.append("\n## 1. 策略定义\n")
    lines.append("\n| 策略 | 构成 | 权重 |")
    lines.append("\n|---|---|---|")
    lines.append(
        "\n| ML_S3_LiqOnly | liquidity_amihud | 单因子 (取负: 流动性越好得分越高) |"
    )
    lines.append(
        "\n| Fusion_RiskParity | corr_c10_amt20, bias_20, rsi_14, money_flow_20, amt_1m_3m, mom_1y, ma_20, corr_c10_only | 逆波动率加权 (上一年 LS 日收益标准差) |"
    )
    lines.append("\n| ML_S1_YoyOnly | yoy_eps_q | 单因子 |")
    lines.append(
        "\n| ML_S8_GrowthDefense | dim_quality + yoy_eps_q | 等权 (0.5, 0.5) |"
    )
    lines.append("\n")

    lines.append("\n## 2. 每年绩效明细\n")
    for strat in STRATEGY_NAMES:
        lines.append(f"\n### {strat}\n")
        lines.append(
            "\n| 年份 | AnnRet(%) | Sharpe | MDD(%) | WinRate | IC均值 | IR | n_days |"
        )
        lines.append("\n|---:|---:|---:|---:|---:|---:|---:|---:|")
        for year in YEARS:
            bt = yearly_metrics[strat][year]
            ic = yearly_ic[strat][year]
            if np.isnan(bt.get("ann_ret", np.nan)):
                lines.append(f"\n| {year} | — | — | — | — | — | — | 0 |")
                continue
            lines.append(
                f"\n| {year} | {bt['ann_ret'] * 100:+.2f} | {bt['sharpe']:.2f} | {bt['mdd'] * 100:.2f} | "
                f"{bt['win_rate']:.2%} | {ic['mean_ic']:+.4f} | {ic['ir']:.2f} | {bt['n_days']} |"
            )
        lines.append("\n")

    lines.append("\n## 3. 全周期汇总\n")
    lines.append(
        "\n| 策略 | AvgAnnRet(%) | AvgSharpe | AvgMDD(%) | AvgWinRate | AvgIC | AvgIR | 有效年数 |"
    )
    lines.append("\n|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, row in summary_df.iterrows():
        if np.isnan(row["AvgAnnRet(%)"]):
            lines.append(f"\n| {row['Strategy']} | — | — | — | — | — | — | 0 |")
        else:
            lines.append(
                f"\n| {row['Strategy']} | {row['AvgAnnRet(%)']:+.2f} | {row['AvgSharpe']:.3f} | "
                f"{row['AvgMDD(%)']:.2f} | {row['AvgWinRate']:.2%} | {row['AvgIC']:.4f} | "
                f"{row['AvgIR']:.3f} | {row['N_Years']} |"
            )
    lines.append("\n")

    lines.append("\n## 4. 数据覆盖情况\n")
    lines.append("\n| 因子 | 完整年份 |")
    lines.append("\n|---|---|")
    for fn in ["liquidity_amihud", "yoy_eps_q", "dim_quality", *FUSION_FACTORS]:
        yrs = []
        for year in YEARS:
            factors = load_factors_for_year(cache, year)
            if fn in factors:
                yrs.append(str(year))
        lines.append(f"\n| {fn} | {', '.join(yrs) if yrs else '无数据'} |")
    lines.append("\n")

    REPORT_PATH.write_text("".join(lines), encoding="utf-8")
    print(f"\nReport: {REPORT_PATH}")

    # ── JSON ──
    def _safe(v):
        if isinstance(v, float) and np.isnan(v):
            return None
        if isinstance(v, (np.floating, np.integer)):
            return float(v)
        return v

    result = {
        "strategies": STRATEGY_NAMES,
        "years": YEARS,
        "yearly_metrics": {
            s: {
                str(y): {k: _safe(v) for k, v in yearly_metrics[s][y].items()}
                for y in YEARS
            }
            for s in STRATEGY_NAMES
        },
        "yearly_ic": {
            s: {
                str(y): {k: _safe(v) for k, v in yearly_ic[s][y].items()} for y in YEARS
            }
            for s in STRATEGY_NAMES
        },
        "summary": [
            {
                "Strategy": r["Strategy"],
                "AvgAnnRet(%)": _safe(r.get("AvgAnnRet(%)")),
                "AvgSharpe": _safe(r.get("AvgSharpe")),
                "AvgMDD(%)": _safe(r.get("AvgMDD(%)")),
                "AvgWinRate": _safe(r.get("AvgWinRate")),
                "AvgIC": _safe(r.get("AvgIC")),
                "AvgIR": _safe(r.get("AvgIR")),
                "N_Years": r.get("N_Years", 0),
            }
            for _, r in summary_df.iterrows()
        ],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    RESULT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Result: {RESULT_PATH}")

    # ── Print summary table ──
    print()
    print_table(summary_df, title="Task 01 Walk-forward Summary")
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
