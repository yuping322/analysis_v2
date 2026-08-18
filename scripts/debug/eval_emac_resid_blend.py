"""N5: emac_* 对 vpt20 回归取残差再叠加 — wide universe backtest.

来源: docs/research/beta_alpha_next_steps_20260722.md §1 N5
依赖: scripts/debug/eval_jincang_strict.py + FactorCache(emac_*) + ETF backtest

设计:
  - alpha 候选 (synthetic):
      baseline:  vpt20
      N5-a:      vpt20 + w * resid(emac_10  ~ vpt20)
      N5-b:      vpt20 + w * resid(emac_20  ~ vpt20)
      N5-c:      vpt20 + w * resid(emac_60  ~ vpt20)
      N5-d:      vpt20 + w * resid(emac_120 ~ vpt20)
      N5-e:      vpt20 + w * mean_residuals(emac_{10,20,60,120})
    w ∈ {0.5, 1.0, 2.0}

  - universe: hs300_zz500 PIT (wide baseline, 文档标准轨)
  - period: full / IS / OOS
  - metric: Sharpe / AnnRet / MaxDD

判 (N5 PASS):
  - 任一 N5-* 在 OOS Sharpe > 1.10 (OOS baseline 2.067) → 升级成功 → 可考虑作 production
  - 所有 N5-* OOS Sharpe <= baseline 2.067 → emac 残差不提供独立 backtest alpha

输出: data_cache/temp/research/research_emac_resid_blend_<run_id>/
  results.csv   # alpha × period × weight
  report.md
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

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts" / "debug"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_jincang_strict import (  # type: ignore
    ALPHA_FUNCS,
    load_etf_close,
    load_stock_ohlcv,
    panel_to_close_volume,
    run_beta_alpha_with_alpha,
)

from analysis_v2.backtesting.etf_backtest import _compute_metrics
from analysis_v2.cli_commands.etf import (
    _load_hs300_pit,
    _load_index_pit,
    _load_industry_map,
    _merge_pit,
)
from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import init_run_context

EMAC_FACTORS = ["emac_10", "emac_20", "emac_60", "emac_120"]
WEIGHTS = [0.5, 1.0, 2.0]


def per_day_ols_residual(
    target: pd.DataFrame, control: pd.DataFrame, min_stocks: int = 30
) -> pd.DataFrame:
    """每日截面 OLS: target ~ control, 返回残差面板."""
    common_dates = target.index.intersection(control.index)
    common_syms = target.columns.intersection(control.columns).unique()
    target = target.loc[common_dates, common_syms]
    control = control.loc[common_dates, common_syms]
    out = pd.DataFrame(np.nan, index=target.index, columns=target.columns, dtype=float)
    for d in target.index:
        av = target.loc[d].values
        bv = control.loc[d].values
        mask = np.isfinite(av) & np.isfinite(bv)
        if mask.sum() < min_stocks:
            continue
        x = bv[mask]
        y = av[mask]
        beta, alpha = np.polyfit(x, y, 1)
        resid = y - (alpha + beta * x)
        row = np.full(target.shape[1], np.nan)
        row[mask] = resid
        out.loc[d] = row
    return out


def rank_pct(panel: pd.DataFrame) -> pd.DataFrame:
    """跨 section rank pct, 跟 ALPHA_FUNCS 一致."""
    return panel.rank(axis=1, pct=True).fillna(0.5)


def standardize_for_blend(panel: pd.DataFrame) -> pd.DataFrame:
    """把因子面板变成 cross-section comparable 的尺度."""
    return (
        panel.sub(panel.mean(axis=1), axis=0)
        .div(panel.std(axis=1).replace(0, np.nan), axis=0)
        .fillna(0.0)
    )


def main(start="2020-01-01", end="2026-06-30"):
    ctx = init_run_context(domain="research", command="emac-resid-blend")
    out_dir = ctx.output_dir(TEMP_DIR / "research")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[n5] {start} → {end}, out_dir={out_dir}")

    conn = duckdb.connect()
    etf_close, etf_volume = load_etf_close(conn, start, end)
    print(f"[n5] etf_close={etf_close.shape} [{time.time() - t0:.0f}s]")

    hs300_pit = _load_hs300_pit(conn)
    zz500_pit = _load_index_pit(conn, "000905.SH")
    wide_pit = _merge_pit(hs300_pit, zz500_pit) if zz500_pit else hs300_pit
    print(f"[n5] wide PIT: {len(wide_pit)} dates [{time.time() - t0:.0f}s]")

    all_syms: set[str] = set()
    for s in wide_pit.values():
        all_syms.update(s)
    print(f"[n5] union of symbols: {len(all_syms)}")

    panel = load_stock_ohlcv(conn, list(all_syms), "2019-06-01", end, min_obs=120)
    print(f"[n5] OHLCV panel={panel.shape} [{time.time() - t0:.0f}s]")
    conn.close()

    stock_close, stock_volume = panel_to_close_volume(panel)
    mask = (stock_close.index >= pd.Timestamp(start)) & (
        stock_close.index <= pd.Timestamp(end)
    )
    stock_close = stock_close.loc[mask]
    stock_volume = stock_volume.loc[mask]
    print(f"[n5] stock_close={stock_close.shape}")

    # 算 vpt20 (基础 alpha) 并 rank pct 化 (jincang_strict 用法)
    vpt20_raw = ALPHA_FUNCS["vpt20"](stock_close, stock_volume)
    vpt20_raw = vpt20_raw.reindex(columns=stock_close.columns, index=stock_close.index)
    vpt20_panel = rank_pct(vpt20_raw)

    # 用 FactorCache 获取 emac_* 因子面板, 对齐到 stock_close 的 universe
    cache = FactorCache()
    emac_panels: dict[str, pd.DataFrame] = {}
    for f in EMAC_FACTORS:
        print(f"[n5] loading {f} from FactorCache ...")
        df = cache.get(f, start, end)
        if df is None or df.empty:
            print(f"  {f}: empty, skip")
            continue
        # FactorCache 返回小写 column, 重对齐到大写 stock_close
        df.columns = [str(c).upper() for c in df.columns]
        df = df.reindex(index=stock_close.index, columns=stock_close.columns)
        emac_panels[f] = df
        print(
            f"  {f}: shape={df.shape}, finite={int(np.isfinite(df.values).sum())} "
            f"[{time.time() - t0:.0f}s]"
        )

    # 因子 IC 验证 (sanity check emac 与 vpt20 的关系)
    print("\n[n5] emac 与 vpt20 的 IC 对比 (sanity):")
    fwd_ret_10 = stock_close.shift(-10) / stock_close - 1
    from analysis_v2.evaluation.statistics.facade import FactorEval

    for fname, p in [("vpt20", vpt20_raw), *emac_panels.items()]:
        ic = FactorEval.ic(p, fwd_ret_10, method="rank", min_stocks=30).dropna()
        if not ic.empty:
            print(
                f"  {fname}: mean IC={ic.mean():.4f}, IR={ic.mean() / ic.std() * np.sqrt(len(ic)):.3f}, n={len(ic)}"
            )

    # 残差化 emac
    print("\n[n5] per-day OLS residual: emac_X ~ vpt20 ...")
    resid_panels: dict[str, pd.DataFrame] = {}
    for fname, emac_p in emac_panels.items():
        resid = per_day_ols_residual(emac_p, vpt20_raw, min_stocks=30)
        resid_panels[fname] = resid
        # 残差 IC (sanity)
        ic = FactorEval.ic(resid, fwd_ret_10, method="rank", min_stocks=30).dropna()
        if not ic.empty:
            print(
                f"  resid({fname}|vpt20): mean IC={ic.mean():.4f}, "
                f"IR={ic.mean() / ic.std() * np.sqrt(len(ic)):.3f}, n={len(ic)}"
            )
        else:
            print(f"  resid({fname}|vpt20): empty")

    # 残差 rank pct 化
    resid_rank_pct: dict[str, pd.DataFrame] = {}
    for fname, r in resid_panels.items():
        rr = r.rank(axis=1, pct=True).fillna(0.5)
        resid_rank_pct[fname] = rr

    # 构造合成 alpha
    blend_alphas: dict[str, pd.DataFrame] = {"vpt20_baseline": vpt20_panel}
    for fname, rr in resid_rank_pct.items():
        for w in WEIGHTS:
            label = f"vpt20+{w:g}*resid({fname}|vpt20)"
            # blend: vpt20 panel (rank pct) + w * resid (rank pct)
            # 都已在 [0,1] 范围, 直接加权即可
            blend_alphas[label] = (vpt20_panel + w * rr) / (1 + w)
    # 集成版: 平均所有 emac 残差
    if resid_rank_pct:
        mean_resid = sum(resid_rank_pct.values()) / len(resid_rank_pct)
        for w in WEIGHTS:
            label = f"vpt20+{w:g}*mean_resid(all_emac|vpt20)"
            blend_alphas[label] = (vpt20_panel + w * mean_resid) / (1 + w)

    print(f"\n[n5] 共构造 {len(blend_alphas)} 个 alpha 候选 (含 baseline)")

    # 跑 ETF backtest (wide universe)
    print("\n[n5] 跑 ETF backtest (wide universe) ...")
    ind_map = _load_industry_map(duckdb.connect())
    all_w_syms = list(set().union(*wide_pit.values()))
    u_cols = [s for s in stock_close.columns if s in all_w_syms]
    print(f"[n5] wide universe: {len(u_cols)} symbols in OHLCV panel")

    rows = []
    total = len(blend_alphas) * 3
    cnt = 0
    for aname, asc in blend_alphas.items():
        for pname, p_start, p_end in [
            ("full", start, end),
            ("IS", "2020-01-01", "2023-12-31"),
            ("OOS", "2024-01-01", "2026-06-30"),
        ]:
            cnt += 1
            t1 = time.time()
            e_mask = (etf_close.index >= pd.Timestamp(p_start)) & (
                etf_close.index <= pd.Timestamp(p_end)
            )
            s_mask = (stock_close.index >= pd.Timestamp(p_start)) & (
                stock_close.index <= pd.Timestamp(p_end)
            )
            ec_p = etf_close.loc[e_mask]
            ev_p = etf_volume.loc[e_mask]
            sc_p = stock_close.loc[s_mask, u_cols]
            sv_p = stock_volume.loc[s_mask, u_cols]
            pit_p = {d: s for d, s in wide_pit.items() if p_start <= d <= p_end}
            asc_p = asc.loc[s_mask, u_cols]

            if not pit_p or ec_p.shape[0] < 60:
                rows.append(
                    {
                        "alpha": aname,
                        "period": pname,
                        "sharpe": np.nan,
                        "ann_ret": np.nan,
                        "max_dd": np.nan,
                        "n_dates": int(ec_p.shape[0]),
                        "n_pit": len(pit_p),
                        "error": "too short",
                    }
                )
                continue

            try:
                nav = run_beta_alpha_with_alpha(
                    ec_p,
                    ev_p,
                    sc_p,
                    sv_p,
                    pit_p,
                    ind_map,
                    asc_p,
                )
                m = _compute_metrics(nav)
                rows.append(
                    {
                        "alpha": aname,
                        "period": pname,
                        "sharpe": m["sharpe_ratio"],
                        "ann_ret": m["annual_return"],
                        "max_dd": m["max_drawdown"],
                        "n_dates": int(ec_p.shape[0]),
                        "n_pit": len(pit_p),
                        "error": "",
                    }
                )
                print(
                    f"  [{cnt}/{total}] {aname}+{pname}: "
                    f"Sh={m['sharpe_ratio']:.3f} Ret={m['annual_return']:.3f} "
                    f"DD={m['max_drawdown']:.3f} [{time.time() - t1:.0f}s]"
                )
            except Exception as e:
                rows.append(
                    {
                        "alpha": aname,
                        "period": pname,
                        "sharpe": np.nan,
                        "ann_ret": np.nan,
                        "max_dd": np.nan,
                        "n_dates": int(ec_p.shape[0]),
                        "n_pit": len(pit_p),
                        "error": str(e)[:80],
                    }
                )
                print(
                    f"  [{cnt}/{total}] {aname}+{pname}: ERR {type(e).__name__}: {str(e)[:60]}"
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)
    print(
        f"\n[n5] wrote results.csv shape={df.shape}, total time={time.time() - t0:.0f}s"
    )

    write_report(df, out_dir)
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "universe": "hs300_zz500_pit",
                "alphas": list(blend_alphas.keys()),
                "emac_factors": EMAC_FACTORS,
                "weights": WEIGHTS,
                "is_period": "2020-01-01 ~ 2023-12-31",
                "oos_period": "2024-01-01 ~ 2026-06-30",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[n5] DONE, out_dir={out_dir}, total={time.time() - t0:.0f}s")


def write_report(df: pd.DataFrame, out_dir: Path):
    md = []
    md.append("# N5: emac_* 对 vpt20 残差正交化 — wide universe backtest\n")
    md.append("## 1. 实验设计\n")
    md.append("- universe: hs300_zz500 PIT (wide baseline)")
    md.append("- alpha 候选:")
    md.append("  - baseline: vpt20")
    md.append("  - blend: vpt20 + w * resid(emac_X ~ vpt20), w ∈ {0.5, 1.0, 2.0}")
    md.append("  - 集成: vpt20 + w * mean_resid(all_emac ~ vpt20)")
    md.append("- emac_X 来自 FactorCache (consolidated_v4 因子面板)")
    md.append("- 残差: per-day OLS 截面回归 emac_X = α + β·vpt20 + ε, 取 ε")
    md.append("- 评估: full / IS (2020-2023) / OOS (2024-2026)")
    md.append("")

    md.append("## 2. 全部结果\n")
    md.append("| alpha | period | Sharpe | AnnRet | MaxDD | n_pit |")
    md.append("|---|---|---:|---:|---:|---:|")
    for _, r in df.iterrows():
        if pd.isna(r["sharpe"]):
            md.append(
                f"| {r['alpha']} | {r['period']} | n/a | n/a | n/a | {r['n_pit']} |"
            )
        else:
            md.append(
                f"| {r['alpha']} | {r['period']} | {r['sharpe']:.3f} | "
                f"{r['ann_ret']:.3f} | {r['max_dd']:.3f} | {r['n_pit']} |"
            )

    md.append("\n## 3. OOS Sharpe 排序 (vs vpt20 baseline)\n")
    oos = df[df.period == "OOS"].sort_values("sharpe", ascending=False)
    base_oos = df[(df.alpha == "vpt20_baseline") & (df.period == "OOS")]
    base_sh = float(base_oos.iloc[0]["sharpe"]) if not base_oos.empty else float("nan")
    md.append(f"baseline OOS Sharpe = {base_sh:.3f}\n")
    md.append("| rank | alpha | OOS Sharpe | Δ vs baseline |")
    md.append("|---:|---|---:|---:|")
    for i, (_, r) in enumerate(oos.iterrows(), 1):
        if pd.isna(r["sharpe"]):
            continue
        delta = r["sharpe"] - base_sh
        marker = "✓超" if delta > 0.05 else ("✗低" if delta < -0.05 else "≈")
        md.append(f"| {i} | {r['alpha']} | {r['sharpe']:.3f} | {delta:+.3f} {marker} |")

    md.append("\n## 4. IS Sharpe 排序\n")
    iss = df[df.period == "IS"].sort_values("sharpe", ascending=False)
    md.append("| rank | alpha | IS Sharpe |")
    md.append("|---:|---|---:|")
    for i, (_, r) in enumerate(iss.iterrows(), 1):
        if pd.isna(r["sharpe"]):
            continue
        md.append(f"| {i} | {r['alpha']} | {r['sharpe']:.3f} |")

    md.append("\n## 5. 关键判定\n")
    if not oos.empty and not base_oos.empty:
        best = oos.iloc[0]
        delta_best = best["sharpe"] - base_sh
        n_beat = int((oos["sharpe"] > base_sh + 0.05).sum())
        n_total = int((~oos["sharpe"].isna()).sum())
        md.append(f"- baseline (vpt20) OOS Sharpe = {base_sh:.3f}")
        md.append(
            f"- best OOS: {best['alpha']} Sharpe = {best['sharpe']:.3f} (Δ = {delta_best:+.3f})"
        )
        md.append(f"- 超 baseline 5% 的 alpha 数: {n_beat}/{n_total}")
        if delta_best > 0.1:
            md.append(
                f"- **N5 PASS**: emac 残差叠加能提 Sharpe, 最佳 {best['alpha']} (OOS Δ={delta_best:+.3f})"
            )
        elif delta_best > 0:
            md.append(
                f"- **N5 弱 PASS**: 最佳仅提升 {delta_best:+.3f}, 升级幅度小, 需 narrative"
            )
        else:
            md.append(
                f"- **N5 FAIL**: emac 残差不提 Sharpe, 最佳 {best['alpha']} 仍在 baseline 之下, "
                f"emac 残差在 vpt20 协变量下无独立 backtest alpha"
            )

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2026-06-30")
    args = p.parse_args()
    main(args.start, args.end)
