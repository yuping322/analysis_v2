"""N1.1 + N1.2: pv_comp 季度 rolling IC/IR + alpha 衰减.

来源: docs/research/beta_alpha_next_steps_20260722.md §1 N1.1 + N1.2
依赖: scripts/debug/eval_jincang_strict.py (复用 ALPHA_FUNCS 的 pv_comp / vpt20)
       analysis_v2.evaluation.statistics.facade.FactorEval (ic / ic_decay / ic_summary)

设计:
  - universe: hs300_zz500 PIT (wide baseline, 文档 N1 的标准轨)
  - 因子面板: alpha_scores_d (date×symbol) — 已经过截面 rank pct 化
  - forward return: close.shift(-N)/close - 1, N ∈ {1, 5, 10, 20}
  - 季度 rolling IC/IR: 按月 bar 组合到季度, 算每季 mean_ic / std_ic / ir / t_stat
  - alpha 衰减: FactorEval.ic_decay(max_lag=30)

判 (N1.1 PASS):
  - pv_comp 季度 IR 都 >= vpt20 → 结构上更强 alpha
  - pv_comp 季度 IR 衰减明显 / 频繁转负 → 不稳, 不能升级

判 (N1.2 PASS):
  - 半衰期 >= 10d, 且 pv_comp 半衰期 >= vpt20 → 信号有持续信息量
  - 半衰期 < 5d 或衰减更快 → 短期信号, 需要更短持有期, 与 D=10 不匹配

输出: data_cache/temp/research/research_pv_comp_rolling_<run_id>/
  rolling_ic_quarterly.csv   # (alpha, quarter, mean_ic, std_ic, ir, t_stat, p)
  decay.csv                   # alpha_x_lag (alpha, lag, ic_mean, ic_std, ic_pos_pct, n_days)
  report.md
  manifest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats as sp_stats

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts" / "debug"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_jincang_strict import (  # type: ignore
    ALPHA_FUNCS,
    load_stock_ohlcv,
    panel_to_close_volume,
)

from analysis_v2.cli_commands.etf import (
    _load_hs300_pit,
    _load_index_pit,
    _merge_pit,
)
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import init_run_context
from analysis_v2.evaluation.statistics.facade import FactorEval


def quarter_of(date_str: str) -> str:
    """YYYY-MM-DD → YYYY-QN."""
    y, m, _ = date_str.split("-")
    q = (int(m) - 1) // 3 + 1
    return f"{y}-Q{q}"


def compute_quarterly_rolling_ic(
    alpha_panel: pd.DataFrame,
    close: pd.DataFrame,
    horizon: int = 10,
    universe_set: dict[str, set[str]] | None = None,
) -> pd.DataFrame:
    """对每个 alpha 算逐日截面 rank IC, 再按季度聚合 mean/std/ir/t.

    Args:
        alpha_panel: date×symbol 的因子面板 (alpha_scores_d[alpha_name])
        close: date×symbol 收盘价
        horizon: forward return 天数
        universe_set: 可选, 限制每月只在 PIT universe 内算 IC
    """
    # 用 FactorEval.ic() 算逐日截面 IC, 内部用 cross_sectional_ic
    # forward return: close.shift(-h)/close - 1
    fwd_ret = close.shift(-horizon) / close - 1
    # 对齐 index/columns
    common_dates = alpha_panel.index.intersection(fwd_ret.index)
    common_syms = alpha_panel.columns.intersection(fwd_ret.columns).unique()
    a = alpha_panel.loc[common_dates, common_syms]
    r = fwd_ret.loc[common_dates, common_syms]

    # 如有 universe PIT, 把 universe 外的股票置 NaN
    if universe_set:
        # universe_set 是 {date_str: set[symbol]}, 按月对齐 bar
        # 简化: 把 alpha_panel 的 cell 在 universe 之外置 NaN
        mask_df = pd.DataFrame(0.0, index=a.index, columns=a.columns)
        for d_str, syms in universe_set.items():
            # 找到该月对应的交易日 (>=d_str 的下一交易日)
            ts = pd.to_datetime(d_str)
            month_dates = a.index[
                (a.index >= ts) & (a.index < ts + pd.Timedelta(days=32))
            ]
            for d in month_dates:
                mask_df.loc[d, list(syms)] = 1.0
        a = a.where(mask_df == 1.0, np.nan)
        r = r.where(mask_df == 1.0, np.nan)

    ic_series = FactorEval.ic(a, r, method="rank", min_stocks=30)
    ic_df = ic_series.dropna().to_frame("ic")
    ic_df.index = pd.to_datetime(ic_df.index)
    if ic_df.empty:
        return pd.DataFrame()

    # 季度聚合
    rows = []
    for q, sub in ic_df.groupby([ic_df.index.year, (ic_df.index.quarter)]):
        year, qn = q
        quarter_str = f"{year}-Q{qn}"
        ics = sub["ic"].values
        if len(ics) < 5:
            continue
        mean_ic = float(np.mean(ics))
        std_ic = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        ir = float(mean_ic / std_ic * np.sqrt(len(ics))) if std_ic > 0 else 0.0
        t_stat = float(sp_stats.ttest_1samp(ics, 0)[0]) if len(ics) > 1 else 0.0
        p_val = float(sp_stats.ttest_1samp(ics, 0)[1]) if len(ics) > 1 else 1.0
        rows.append(
            {
                "quarter": quarter_str,
                "n_days": len(ics),
                "mean_ic": mean_ic,
                "std_ic": std_ic,
                "ir": ir,
                "t_stat": t_stat,
                "p_value": p_val,
            }
        )
    return pd.DataFrame(rows)


def compute_alpha_decay(
    alpha_panel: pd.DataFrame,
    close: pd.DataFrame,
    max_lag: int = 30,
    universe_set: dict[str, set[str]] | None = None,
) -> pd.DataFrame:
    """用 FactorEval.ic_decay 算 alpha 1..max_lag 天前向 IC."""
    common_dates = alpha_panel.index.intersection(close.index)
    common_syms = alpha_panel.columns.intersection(close.columns).unique()
    a = alpha_panel.loc[common_dates, common_syms]
    c = close.loc[common_dates, common_syms]
    if universe_set:
        mask_df = pd.DataFrame(0.0, index=a.index, columns=a.columns)
        for d_str, syms in universe_set.items():
            ts = pd.to_datetime(d_str)
            month_dates = a.index[
                (a.index >= ts) & (a.index < ts + pd.Timedelta(days=32))
            ]
            for d in month_dates:
                mask_df.loc[d, list(syms)] = 1.0
        a = a.where(mask_df == 1.0, np.nan)
        c = c.where(mask_df == 1.0, np.nan)
    return FactorEval.ic_decay(a, c, max_lag=max_lag, method="rank", min_stocks=30)


def estimate_halflife(decay_df: pd.DataFrame) -> float | None:
    """从衰减曲线估计半衰期(lag 天数), 越大越持久.

    用 |ic_mean| 在 lag 1..max_lag 上拟合 e^{-k*lag}, 反解 lag where |ic| drops to half.
    """
    ics = decay_df["ic_mean"].abs().values
    lags = np.arange(1, len(ics) + 1)
    if len(ics) < 5:
        return None
    ic1 = ics[0]
    if ic1 <= 0:
        return None
    # 半衰期 = 第一个 lag k where |ic_mean[k]| <= |ic1| * 0.5
    half_threshold = ic1 * 0.5
    below = np.where(ics <= half_threshold)[0]
    if len(below) == 0:
        return float(len(ics))  # 整段都没衰减到一半 → 半衰期 > max_lag
    return float(below[0] + 1)  # lag 从 1 开始


def main(start="2020-01-01", end="2026-06-30", horizon: int = 10, max_lag: int = 30):
    ctx = init_run_context(domain="research", command="pv_comp-rolling")
    out_dir = ctx.output_dir(TEMP_DIR / "research")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[n1.1] {start} → {end}, horizon={horizon}d, max_lag={max_lag}")
    print(f"[n1.1] out_dir={out_dir}")

    conn = duckdb.connect()
    # universe: hs300_zz500 PIT
    hs300_pit = _load_hs300_pit(conn)
    zz500_pit = _load_index_pit(conn, "000905.SH")
    wide_pit = _merge_pit(hs300_pit, zz500_pit) if zz500_pit else hs300_pit
    print(
        f"[n1.1] wide (hs300_zz500) PIT: {len(wide_pit)} dates [{time.time() - t0:.0f}s]"
    )

    all_syms: set[str] = set()
    for s in wide_pit.values():
        all_syms.update(s)
    print(f"[n1.1] union of symbols: {len(all_syms)}")

    panel = load_stock_ohlcv(conn, list(all_syms), "2019-06-01", end, min_obs=120)
    print(f"[n1.1] OHLCV panel={panel.shape} [{time.time() - t0:.0f}s]")
    conn.close()

    stock_close, stock_volume = panel_to_close_volume(panel)
    # 切到 [start, end]
    mask = (stock_close.index >= pd.Timestamp(start)) & (
        stock_close.index <= pd.Timestamp(end)
    )
    stock_close = stock_close.loc[mask]
    stock_volume = stock_volume.loc[mask]
    print(f"[n1.1] stock_close={stock_close.shape}")

    # 算 4 个核心 alpha: vpt20 (baseline), pv_comp (升级候选), mom20 (内嵌), rev20d (反转对照)
    alpha_to_run = ["vpt20", "pv_comp", "mom20_", "rev20d"]

    # mom20 不在 ALPHA_FUNCS, 单独造
    def alpha_mom20(stock_close, stock_volume):
        return stock_close.pct_change(20).rank(axis=1, pct=True).fillna(0.5)

    alpha_panels = {}
    for aname in alpha_to_run:
        if aname == "mom20_":
            asc = alpha_mom20(stock_close, stock_volume)
            label = "mom20"
        else:
            asc = ALPHA_FUNCS[aname](stock_close, stock_volume)
            label = aname
        asc = asc.reindex(columns=stock_close.columns, index=stock_close.index)
        alpha_panels[label] = asc
        print(f"  {label}: finite={int(np.isfinite(asc.values).sum())}")

    # ── 季度 rolling IC (horizon=10d) ──
    print(f"\n[n1.1] 季度 rolling IC (horizon={horizon}d) ...")
    quarterly_dfs = []
    for label, asc in alpha_panels.items():
        q_df = compute_quarterly_rolling_ic(
            asc, stock_close, horizon=horizon, universe_set=wide_pit
        )
        if q_df.empty:
            print(f"  {label}: empty")
            continue
        q_df["alpha"] = label
        quarterly_dfs.append(q_df)
        # 全期 summary
        ics_full = q_df["mean_ic"].values
        full_mean = float(np.mean(q_df["mean_ic"]))
        full_ir = float(np.mean(q_df["ir"]))
        n_q = len(q_df)
        pos_q = int((q_df["ir"] > 0).sum())
        print(
            f"  {label}: {n_q} quarters, mean IC={full_mean:.4f}, mean IR={full_ir:.4f}, "
            f"IR>0 在 {pos_q}/{n_q} 季度"
        )
    if quarterly_dfs:
        quarterly_df = pd.concat(quarterly_dfs, ignore_index=True)
    else:
        quarterly_df = pd.DataFrame()
    quarterly_df.to_csv(out_dir / "rolling_ic_quarterly.csv", index=False)

    # ── alpha 衰减 (1..max_lag d) ──
    print(f"\n[n1.2] alpha 衰减 (max_lag={max_lag}d) ...")
    decay_dfs = []
    for label, asc in alpha_panels.items():
        d_df = compute_alpha_decay(
            asc, stock_close, max_lag=max_lag, universe_set=wide_pit
        )
        if d_df.empty:
            print(f"  {label}: empty")
            continue
        d_df["alpha"] = label
        d_df["lag"] = range(1, max_lag + 1)
        decay_dfs.append(d_df)
        # 估算半衰期
        hl = estimate_halflife(d_df)
        ic1 = float(d_df["ic_mean"].iloc[0])
        ic5 = float(d_df["ic_mean"].iloc[4]) if len(d_df) >= 5 else float("nan")
        ic10 = float(d_df["ic_mean"].iloc[9]) if len(d_df) >= 10 else float("nan")
        ic20 = float(d_df["ic_mean"].iloc[19]) if len(d_df) >= 20 else float("nan")
        print(
            f"  {label}: IC@1d={ic1:.4f}, @5d={ic5:.4f}, @10d={ic10:.4f}, @20d={ic20:.4f}, "
            f"半衰期≈{hl}"
        )
    if decay_dfs:
        decay_df = pd.concat(decay_dfs, ignore_index=True)
    else:
        decay_df = pd.DataFrame()
    decay_df.to_csv(out_dir / "decay.csv", index=False)

    # ── 报告 ──
    write_report(quarterly_df, decay_df, alpha_panels.keys(), out_dir, horizon, max_lag)
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "universe": "hs300_zz500_pit",
                "horizon_ic_days": horizon,
                "max_lag_decay": max_lag,
                "alphas": list(alpha_panels.keys()),
                "n_quarters_total": len(quarterly_df) if not quarterly_df.empty else 0,
                "is_period": "2020-01-01 ~ 2023-12-31",
                "oos_period": "2024-01-01 ~ 2026-06-30",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[n1.1] DONE, out_dir={out_dir}, total time={time.time() - t0:.0f}s")


def write_report(
    quarterly_df: pd.DataFrame,
    decay_df: pd.DataFrame,
    alpha_names,
    out_dir: Path,
    horizon: int,
    max_lag: int,
):
    md = []
    md.append("# N1.1 + N1.2: pv_comp 季度 rolling IC/IR + alpha 衰减\n")
    md.append("## 1. 实验设计\n")
    md.append("- Universe: hs300_zz500 PIT (wide baseline)")
    md.append(f"- IC horizon: {horizon}d forward return")
    md.append(f"- Decay max_lag: {max_lag}d")
    md.append(f"- Alphas: {', '.join(alpha_names)}")
    md.append("- IS: 2020-01-01 ~ 2023-12-31, OOS: 2024-01-01 ~ 2026-06-30\n")

    # ── Quarterly pivot ──
    md.append(f"## 2. 季度 rolling mean IC (horizon={horizon}d)\n")
    if not quarterly_df.empty:
        piv_ic = quarterly_df.pivot(index="quarter", columns="alpha", values="mean_ic")
        md.append("| quarter | " + " | ".join(piv_ic.columns) + " |")
        md.append("|---|" + "|".join(["---:"] * len(piv_ic.columns)) + "|")
        for q, row in piv_ic.iterrows():
            vals = " | ".join(f"{v:.4f}" if pd.notna(v) else "n/a" for v in row)
            md.append(f"| {q} | {vals} |")

        md.append("\n## 3. 季度 rolling IR (annualized-ish)\n")
        piv_ir = quarterly_df.pivot(index="quarter", columns="alpha", values="ir")
        md.append("| quarter | " + " | ".join(piv_ir.columns) + " |")
        md.append("|---|" + "|".join(["---:"] * len(piv_ir.columns)) + "|")
        for q, row in piv_ir.iterrows():
            vals = " | ".join(f"{v:+.2f}" if pd.notna(v) else "n/a" for v in row)
            md.append(f"| {q} | {vals} |")

        md.append("\n## 4. 季度 IC > 0 比例 & 显著性\n")
        agg = (
            quarterly_df.groupby("alpha")
            .agg(
                n_quarters=("quarter", "count"),
                mean_ic=("mean_ic", "mean"),
                mean_ir=("ir", "mean"),
                pos_quarters=("ir", lambda x: int((x > 0).sum())),
                sig_quarters=("p_value", lambda x: int((x < 0.05).sum())),
            )
            .reset_index()
        )
        md.append(
            "| alpha | n_quarters | mean IC | mean IR | IR>0 季度数 | p<.05 季度数 |"
        )
        md.append("|---|---:|---:|---:|---:|---:|")
        for _, r in agg.iterrows():
            md.append(
                f"| {r['alpha']} | {r['n_quarters']} | {r['mean_ic']:.4f} | "
                f"{r['mean_ir']:.3f} | {r['pos_quarters']} | {r['sig_quarters']} |"
            )

    # ── Decay ──
    md.append(f"\n## 5. Alpha 衰减曲线 (IC@1..{max_lag}d)\n")
    if not decay_df.empty:
        piv_d = decay_df.pivot(index="lag", columns="alpha", values="ic_mean")
        md.append("| lag | " + " | ".join(piv_d.columns) + " |")
        md.append("|---|" + "|".join(["---:"] * len(piv_d.columns)) + "|")
        for lag, row in piv_d.iterrows():
            vals = " | ".join(f"{v:.4f}" if pd.notna(v) else "n/a" for v in row)
            md.append(f"| {lag} | {vals} |")

        md.append("\n## 6. 半衰期估计 (|IC| 衰减到 lag1 的一半所需的 lag 天数)\n")
        md.append("| alpha | lag1 IC | lag5 IC | lag10 IC | lag20 IC | 半衰期 (lag) |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for a in alpha_names:
            sub = decay_df[decay_df.alpha == a].sort_values("lag")
            if sub.empty:
                continue
            ic1 = float(sub["ic_mean"].iloc[0])
            ic5 = float(sub["ic_mean"].iloc[4]) if len(sub) >= 5 else float("nan")
            ic10 = float(sub["ic_mean"].iloc[9]) if len(sub) >= 10 else float("nan")
            ic20 = float(sub["ic_mean"].iloc[19]) if len(sub) >= 20 else float("nan")
            hl = estimate_halflife(sub)
            hl_str = f"{hl:.0f}" if hl is not None else "n/a"
            md.append(
                f"| {a} | {ic1:.4f} | {ic5:.4f} | {ic10:.4f} | {ic20:.4f} | {hl_str} |"
            )

    # ── 关键结论 ──
    md.append("\n## 7. 关键判定 (vs vpt20 baseline)\n")
    if (
        not quarterly_df.empty
        and "vpt20" in quarterly_df.alpha.unique()
        and "pv_comp" in quarterly_df.alpha.unique()
    ):
        v20 = quarterly_df[quarterly_df.alpha == "vpt20"].sort_values("quarter")
        pv = quarterly_df[quarterly_df.alpha == "pv_comp"].sort_values("quarter")
        v20_mean_ic = float(v20["mean_ic"].mean())
        pv_mean_ic = float(pv["mean_ic"].mean())
        v20_mean_ir = float(v20["ir"].mean())
        pv_mean_ir = float(pv["ir"].mean())
        v20_pos = int((v20["ir"] > 0).sum())
        pv_pos = int((pv["ir"] > 0).sum())
        v20_n = len(v20)
        pv_n = len(pv)

        md.append(
            f"- 平均季度 IC: vpt20={v20_mean_ic:.4f} vs pv_comp={pv_mean_ic:.4f} "
            f"(Δ={pv_mean_ic - v20_mean_ic:+.4f})"
        )
        md.append(
            f"- 平均季度 IR: vpt20={v20_mean_ir:.3f} vs pv_comp={pv_mean_ir:.3f} "
            f"(Δ={pv_mean_ir - v20_mean_ir:+.3f})"
        )
        md.append(
            f"- IR>0 季度占比: vpt20={v20_pos}/{v20_n} ({v20_pos / v20_n:.0%}) "
            f"vs pv_comp={pv_pos}/{pv_n} ({pv_pos / pv_n:.0%})"
        )
        if pv_mean_ir > v20_mean_ir and pv_pos / pv_n > v20_pos / v20_n:
            md.append(
                "- **N1.1 PASS**: pv_comp 季度 IC/IR 结构上优于 vpt20, 可继续 N1.2 衰减验证"
            )
        elif abs(pv_mean_ir - v20_mean_ir) < 0.10:
            md.append(
                "- **N1.1 弱平**: pv_comp 与 vpt20 季度 IC/IR 接近, 无明显 alpha 升级"
            )
        else:
            md.append("- **N1.1 FAIL**: pv_comp 季度 IC/IR 不优于 vpt20, 升级证伪")

    if (
        not decay_df.empty
        and "vpt20" in decay_df.alpha.unique()
        and "pv_comp" in decay_df.alpha.unique()
    ):
        v20_hl = estimate_halflife(
            decay_df[decay_df.alpha == "vpt20"].sort_values("lag")
        )
        pv_hl = estimate_halflife(
            decay_df[decay_df.alpha == "pv_comp"].sort_values("lag")
        )
        md.append(f"\n- 半衰期: vpt20≈{v20_hl:.0f}d vs pv_comp≈{pv_hl:.0f}d")
        if pv_hl is not None and v20_hl is not None:
            if pv_hl >= 10 and pv_hl >= v20_hl:
                md.append(
                    "- **N1.2 PASS**: pv_comp 半衰期 ≥ 10d 且 ≥ vpt20, 信号持续信息量足够"
                )
            elif pv_hl >= 10:
                md.append(
                    f"- **N1.2 部分 PASS**: pv_comp 半衰期 ≥ 10d, 但短于 vpt20 ({v20_hl:.0f}d)"
                )
            else:
                md.append(
                    f"- **N1.2 FAIL**: pv_comp 半衰期 < 10d ({pv_hl:.0f}d), 与 D=10 持有期错配"
                )

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    p.add_argument(
        "--horizon", type=int, default=10, help="季度 IC 用的 forward horizon (d)"
    )
    p.add_argument("--max-lag", type=int, default=30, help="衰减曲线最大 lag (d)")
    args = p.parse_args()
    main(args.start, args.end, args.horizon, args.max_lag)
