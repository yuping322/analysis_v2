#!/usr/bin/env python3
"""新闻情绪因子 kill-gate 评估

设计依据: docs/research/news_sentiment_alpha_design_20260727.md §4.2

输入:
  - 已采集 30-60 天 news_sentiment_daily 数据 (data_cache/market_data/daily/news_sentiment_daily/)
  - 已计算 cgo/dt_inst_net 等参考因子面板 (现: capital_gain_overhang, dragon_tiger)

输出 (写到 data_cache/temp/research/news_sentiment_kill_gate_<run_id>/):
  - result.json: 结构化指标 (机器读)
  - report.md: Markdown 报告 (人读)
  - manifest.json: run 元数据

评估步骤:
  1. 用 FactorCache 加载所有 news_* 类别因子面板
  2. 现场计算 capital_gain_overhang (cgo) 和 dt_inst_net (lhb) 作为参考因子
  3. 计算 5d / 10d forward returns
  4. 用 FactorEval.ic 计算每个 news 因子的截面 IC 序列
  5. 用 FactorEval.ic_summary 汇总 (mean_ic, ir, t_stat, p_value)
  6. 对每个 (news_factor, reference_factor) 对:
     - 找共同有效日期
     - 用 scipy.stats.spearmanr 计算截面 rank correlation 时间序列
     - 报告 mean / std / max |rho|
  7. 计算 coverage / n_dates / sample_sufficiency_flag
  8. 写 result.json + report.md + manifest.json

判 kill-gate:
  - 任何 news 因子 |IC IR| > 0.5 且 p < 0.05  → 通过 (有 alpha)
  - news 与所有参考因子 |ρ| < 0.6  → 通过 (有增量信息)
  - 任一满足即不杀；全部不满足则结论"短线量价已隐含情绪信息，写负结论文档"

注: 30-60 天数据对 IC 是不足的 (设计文档 §4.2 Kill A 明确说明"IC 结果仅供参考")，
    但 cross-sectional rank correlation 不需要时序深度，是更可靠的判据。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time as _time
from datetime import datetime
from datetime import timezone as _tz
from typing import Any

import numpy as np
import pandas as pd

# 复用设施，禁止从零实现 (AGENTS.md §6 第 1-9 条)
from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.facade import FactorEval

try:
    from scipy.stats import spearmanr
except ImportError:
    spearmanr = None


def _upper(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    df = df.copy()
    df.columns = [str(c).upper() if isinstance(c, str) else c for c in df.columns]
    return df


def _valid_date_count(panel: pd.DataFrame) -> int:
    if panel is None or panel.empty:
        return 0
    return int(panel.notna().any(axis=1).sum())


def _meaningful_date_count(panel: pd.DataFrame, min_unique: int = 2) -> int:
    """统计有意义截面数（剔除全 NaN + 全单一值的退化日期）。

    news_sentiment_trend 等 factor 在无新闻时填 0 → 整行 0 是退化截面，
    Spearman / IC 在这种截面上无意义。
    """
    if panel is None or panel.empty:
        return 0
    n = 0
    for dt in panel.index:
        row = panel.loc[dt]
        mask = row.notna()
        if mask.sum() < 30:
            continue
        if row[mask].nunique() < min_unique:
            continue
        n += 1
    return n


def _filter_meaningful_dates(panel: pd.DataFrame, min_unique: int = 2) -> pd.DataFrame:
    """只保留有意义截面，并把退化日期的整行置 NaN。"""
    if panel is None or panel.empty:
        return panel
    out = panel.copy()
    for dt in out.index:
        row = out.loc[dt]
        mask = row.notna()
        if mask.sum() < 30:
            out.loc[dt] = np.nan
            continue
        if row[mask].nunique() < min_unique:
            out.loc[dt] = np.nan
    return out


def _load_news_factors(
    cache: FactorCache, start: str, end: str
) -> dict[str, pd.DataFrame]:
    """加载所有 news 类别因子。

    ① 先用 cache；② cache miss 时直接从 news_sentiment_daily 原始表现场构造核心因子。
    明确 disclaimer: 仅构造能从 raw 表推出的轻量因子；
    alpha/v2/structure/sector 系列因子的完整实现需要 factor_batch 跑，留待后续 round。
    """
    panels: dict[str, pd.DataFrame] = {}

    # ① cache 候选
    candidates = [
        "news_sentiment_score",
        "news_sentiment_raw",
        "news_sentiment_trend",
        "news_volume",
        "news_burst_intensity",
        "news_heat_rank",
        "news_sentiment_dispersion",
        "news_sentiment_consensus",
        "news_volume_anomaly",
        "news_composite_attention",
    ]
    for f in candidates:
        try:
            p = cache.get(f, start, end, ohlcv_fallback=False)
            if p is not None and not p.empty:
                p = _upper(p)
                p = _filter_meaningful_dates(p)
                if _meaningful_date_count(p) > 0:
                    panels[f] = p
        except Exception:
            pass

    # ② cache miss → 从 news_sentiment_daily 现场构造核心因子
    if not panels:
        panels.update(_build_news_factors_from_raw(start, end))

    return panels


def _build_news_factors_from_raw(start: str, end: str) -> dict[str, pd.DataFrame]:
    """从 news_sentiment_daily 原始表构造轻量新闻因子。

    raw 表列: symbol, date, sentiment_mean, sentiment_std, news_volume,
              positive_ratio, sentiment_zscore, source_count
    """
    try:
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        df = ds.get_news_sentiment_daily(start_date=start, end_date=end)
    except Exception as e:
        print(f"[kill-gate] WARNING: cannot load news_sentiment_daily: {e}")
        return {}

    if df is None or df.empty:
        print("[kill-gate] WARNING: news_sentiment_daily empty in [{start}, {end}]")
        return {}

    df = df.copy()
    df["symbol"] = df["symbol"].astype(str).str.upper()
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["symbol", "date"])

    # Pivot helper
    def _pivot(col: str) -> pd.DataFrame:
        sub = df[["date", "symbol", col]].drop_duplicates(
            subset=["date", "symbol"],
            keep="last",
        )
        return sub.pivot(index="date", columns="symbol", values=col)

    panels: dict[str, pd.DataFrame] = {}
    for col in [
        "sentiment_mean",
        "sentiment_zscore",
        "news_volume",
        "positive_ratio",
        "source_count",
        "sentiment_std",
    ]:
        if col not in df.columns:
            continue
        p = _pivot(col)
        if p.empty:
            continue
        p = _filter_meaningful_dates(p)
        if _meaningful_date_count(p) > 0:
            panels[f"raw_{col}"] = p

    # 衍生: 5d rolling mean of sentiment
    if "sentiment_mean" in df.columns:
        sm = _pivot("sentiment_mean")
        if not sm.empty:
            sm_5d = sm.rolling(5, min_periods=1).mean()
            sm_5d = _filter_meaningful_dates(sm_5d)
            if _meaningful_date_count(sm_5d) > 0:
                panels["raw_sentiment_mean_5d"] = sm_5d

    return panels


def _compute_cgo_panel(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    turnover: pd.DataFrame,
    window: int = 100,
) -> pd.DataFrame:
    """现场计算 capital_gain_overhang (cgo) panel; 与 capital_gain_overhang.py 口径一致。

    CGO_t = close_t / cost_price_t - 1
    cost_price_t = Σ(avg_price_i × w_i) / Σ(w_i), i ∈ [t-99, t]
    w_i = (turnover_i / 100) × ∏_{j=i+1}^{t} (1 - turnover_j / 100)

    全 vector 化，避免逐股票循环。
    """
    if close is None or volume is None or amount is None or turnover is None:
        return pd.DataFrame()
    if close.empty:
        return pd.DataFrame()

    avg_price = np.where(volume.values > 0, amount.values / volume.values, np.nan)
    tr = turnover.values.astype(float) / 100.0
    tr = np.where(np.isnan(tr), 0.0, tr)
    close_arr = close.values.astype(float)
    n_rows, n_cols = close_arr.shape

    if n_rows < window:
        return pd.DataFrame(np.nan, index=close.index, columns=close.columns)

    out = np.full((n_rows, n_cols), np.nan)
    # 滚动窗口 (100d)；从右到左累乘 (1 - tr_j)
    for end in range(window - 1, n_rows):
        start = end - window + 1
        tr_sl = tr[start : end + 1, :]  # (window, n_cols)
        avg_sl = avg_price[start : end + 1, :]
        w = np.empty(tr_sl.shape)
        w[-1, :] = tr_sl[-1, :]
        for k in range(window - 2, -1, -1):
            w[k, :] = tr_sl[k, :] * np.cumprod(1.0 - tr_sl[k + 1 :, :], axis=0)[-1, :]
        w_sum = np.nansum(w, axis=0)
        w_avg = np.where(w_sum > 0, np.nansum(w * avg_sl, axis=0) / w_sum, np.nan)
        cgo = np.where(w_avg > 0, close_arr[end, :] / w_avg - 1.0, np.nan)
        out[end, :] = cgo

    return pd.DataFrame(out, index=close.index, columns=close.columns)


def _compute_simple_pv_refs(
    close: pd.DataFrame,
    volume: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """现场计算 1 个简短价量参考: 5d 动量 + 20d 波动率 + 振幅。

    作为 cgo / lhb 之外的"短线量价"代理; 命名后缀 _proxy 强调不是原 short_alpha 因子。
    与 pv_short_cycle / lhb / pead 的对应关系见 report。
    """
    refs: dict[str, pd.DataFrame] = {}
    if close is None or volume is None:
        return refs
    # 5d 收益率 (price momentum proxy)
    refs["pv_short_cycle_proxy_ret5d"] = close.pct_change(5, fill_method=None)
    # 20d 日收益率波动率 (volume volatility proxy)
    daily_ret = close.pct_change(1, fill_method=None)
    refs["pv_vol20_proxy"] = daily_ret.rolling(20, min_periods=10).std()
    # 5d 成交量变化率
    refs["pv_volume_chg5d_proxy"] = volume.pct_change(5, fill_method=None)
    return {k: _upper(v) for k, v in refs.items() if not v.empty}


def _compute_returns_panel(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """T 日因子 → T+horizon 日收益"""
    return close.pct_change(horizon, fill_method=None).shift(-horizon)


def _xs_rank_corr(
    a: pd.DataFrame,
    b: pd.DataFrame,
    min_stocks: int = 30,
) -> pd.Series:
    """截面 Spearman 秩相关时间序列。

    Args:
        a, b: date×symbol 因子面板
        min_stocks: 截面最少共同非 NaN 股票数

    Returns:
        Series(index=date, value=ρ)
    """
    if a is None or b is None or a.empty or b.empty:
        return pd.Series(dtype=float, name="rho")
    common_dates = a.index.intersection(b.index)
    if len(common_dates) == 0:
        return pd.Series(dtype=float, name="rho")

    if spearmanr is not None:
        rhos: dict[Any, float] = {}
        for dt in common_dates:
            a_row = a.loc[dt]
            b_row = b.loc[dt]
            common = a_row.index.intersection(b_row.index)
            mask = a_row.loc[common].notna() & b_row.loc[common].notna()
            if mask.sum() < min_stocks:
                rhos[dt] = float("nan")
                continue
            x = a_row.loc[common][mask].astype(float).values
            y = b_row.loc[common][mask].astype(float).values
            rho, _ = spearmanr(x, y)
            rhos[dt] = float(rho) if not np.isnan(rho) else float("nan")
        return pd.Series(rhos, name="rho")
    # Fallback: rank correlation via pandas
    rank_a = a.rank(axis=1)
    rank_b = b.rank(axis=1)
    rhos: dict[Any, float] = {}
    for dt in common_dates:
        a_row = rank_a.loc[dt]
        b_row = rank_b.loc[dt]
        common = a_row.index.intersection(b_row.index)
        mask = a_row.loc[common].notna() & b_row.loc[common].notna()
        if mask.sum() < min_stocks:
            rhos[dt] = float("nan")
            continue
        x = a_row.loc[common][mask].astype(float)
        y = b_row.loc[common][mask].astype(float)
        rhos[dt] = float(x.corr(y))
    return pd.Series(rhos, name="rho")


def _ic_summary_safe(ic: pd.Series) -> dict[str, float]:
    if ic is None or ic.empty or ic.notna().sum() == 0:
        return {
            "mean_ic": float("nan"),
            "ir": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "n_dates": 0,
        }
    try:
        s = FactorEval.ic_summary(ic)
        return {
            "mean_ic": float(s.get("mean_ic", float("nan"))),
            "ir": float(s.get("ir", float("nan"))),
            "t_stat": float(s.get("t_stat", float("nan"))),
            "p_value": float(s.get("p_value", float("nan"))),
            "n_dates": int(ic.notna().sum()),
        }
    except Exception as e:
        return {
            "mean_ic": float("nan"),
            "ir": float("nan"),
            "t_stat": float("nan"),
            "p_value": float("nan"),
            "n_dates": int(ic.notna().sum()),
            "error": str(e),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start", default="2026-05-01", help="评估起日期 (default: 2026-05-01)"
    )
    parser.add_argument(
        "--end", default="2026-07-28", help="评估止日期 (default: 2026-07-28)"
    )
    parser.add_argument(
        "--horizons", default="5,10", help="forward return horizons (days, comma-sep)"
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="输出目录 (default: data_cache/temp/research/news_sentiment_kill_gate_<ts>)",
    )
    args = parser.parse_args()

    t0 = _time.time()
    ts = datetime.now(_tz.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"news_sentiment_kill_gate_{ts}"
    out_dir = (
        pathlib.Path(args.output_dir)
        if args.output_dir
        else (pathlib.Path("data_cache/temp/research") / run_id)
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    horizons = [int(x.strip()) for x in args.horizons.split(",") if x.strip()]

    # ── 1. 加载数据 ──
    cache = FactorCache()
    news_panels = _load_news_factors(cache, args.start, args.end)
    n_candidates = 60
    print(f"[kill-gate] news factors loaded: {len(news_panels)} / {n_candidates}")
    for name, p in news_panels.items():
        print(f"  {name}: shape={p.shape}, valid_dates={_valid_date_count(p)}")

    # ── 2. 加载 OHLCV 计算 forward returns + 现场参考因子 ──
    ohlcv = cache.load_market_panel(args.start, args.end)
    close = ohlcv.get("close")
    volume = ohlcv.get("volume")
    amount = ohlcv.get("amount")
    turnover = ohlcv.get("turnover_rate")
    if close is None:
        print("[kill-gate] ERROR: close panel unavailable")
        return 1
    close = _upper(close)
    if volume is not None:
        volume = _upper(volume)
    if amount is not None:
        amount = _upper(amount)
    if turnover is not None:
        turnover = _upper(turnover)

    print(
        f"[kill-gate] close panel: shape={close.shape}, "
        f"range=[{close.index[0]}, {close.index[-1]}]"
    )

    # 参考因子: cgo 现场算 + 简短价量代理
    cgo_panel = _compute_cgo_panel(close, volume, amount, turnover)
    if not cgo_panel.empty:
        news_panels_for_corr = news_panels
        ref_panels = {"cgo": _upper(cgo_panel)}
        ref_panels.update(
            _compute_simple_pv_refs(close, volume) if volume is not None else {}
        )
        # 加 dragon_tiger 系列从 cache
        for ref_name in [
            "dt_inst_net",
            "dt_retail_net",
            "dt_follow_inst",
            "dt_inst_concentration",
            "dt_inst_net_agg",
            "limit_up_20d_count",
            "limit_down_20d_count",
        ]:
            try:
                p = cache.get(ref_name, args.start, args.end, ohlcv_fallback=False)
                if p is not None and not p.empty and _valid_date_count(p) > 0:
                    ref_panels[ref_name] = _upper(p)
            except Exception:
                pass
    else:
        ref_panels = {}
        if turnover is None or turnover.empty:
            print("[kill-gate] WARNING: turnover unavailable; cgo unavailable")

    print(f"[kill-gate] reference factors: {len(ref_panels)}")
    for name, p in ref_panels.items():
        print(f"  {name}: shape={p.shape}, valid_dates={_valid_date_count(p)}")

    # ── 3. 计算 IC for news factors ──
    ic_results: dict[str, dict[str, Any]] = {}
    for h in horizons:
        fwd = _compute_returns_panel(close, h)
        for name, panel in news_panels.items():
            ic = FactorEval.ic(panel, fwd, method="rank", min_stocks=30)
            summary = _ic_summary_safe(ic)
            key = f"{name}_h{h}"
            ic_results[key] = {
                "factor": name,
                "horizon": h,
                **summary,
                "valid_dates": _valid_date_count(panel),
            }

    # ── 4. 计算截面 rank correlation ──
    corr_results: list[dict[str, Any]] = []
    for nf_name, nf_panel in news_panels.items():
        for ref_name, ref_panel in ref_panels.items():
            rho_series = _xs_rank_corr(nf_panel, ref_panel, min_stocks=30)
            if rho_series.empty or rho_series.notna().sum() == 0:
                corr_results.append(
                    {
                        "news_factor": nf_name,
                        "ref_factor": ref_name,
                        "n_dates": 0,
                        "mean_rho": float("nan"),
                        "std_rho": float("nan"),
                        "max_abs_rho": float("nan"),
                    }
                )
                continue
            corr_results.append(
                {
                    "news_factor": nf_name,
                    "ref_factor": ref_name,
                    "n_dates": int(rho_series.notna().sum()),
                    "mean_rho": float(rho_series.mean()),
                    "std_rho": float(rho_series.std()),
                    "max_abs_rho": float(rho_series.abs().max()),
                }
            )

    # ── 5. 判 kill-gate ──
    ic_pass = []  # |IR| > 0.5 and p < 0.05
    for key, r in ic_results.items():
        if (
            (not np.isnan(r["ir"]))
            and abs(r["ir"]) > 0.5
            and (not np.isnan(r["p_value"]))
            and r["p_value"] < 0.05
        ):
            ic_pass.append(key)

    corr_pass = []  # max |ρ| < 0.6 against all references
    for nf_name in news_panels:
        rhos = [
            r
            for r in corr_results
            if r["news_factor"] == nf_name and not np.isnan(r["max_abs_rho"])
        ]
        if rhos and all(r["max_abs_rho"] < 0.6 for r in rhos):
            corr_pass.append(nf_name)

    kill = (not ic_pass) and (not corr_pass)
    kill_reason = []
    if kill:
        if not news_panels:
            kill_reason.append("no news factor panels")
        elif not corr_pass:
            kill_reason.append(
                "all news factors have |ρ| ≥ 0.6 with reference → no incremental info"
            )
        if not ic_pass and news_panels:
            kill_reason.append("no factor with |IC IR| > 0.5 and p < 0.05")

    elapsed = _time.time() - t0
    git_sha = "unknown"
    try:
        import subprocess as _sp

        git_sha = _sp.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=_sp.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass

    # ── 6. 写 result.json ──
    result = {
        "run_id": run_id,
        "kill": kill,
        "kill_reason": kill_reason,
        "ic_pass_factors": ic_pass,
        "corr_pass_factors": corr_pass,
        "news_factors_evaluated": list(news_panels.keys()),
        "reference_factors": list(ref_panels.keys()),
        "ic_results": ic_results,
        "corr_results": corr_results,
        "config": {
            "start": args.start,
            "end": args.end,
            "horizons": horizons,
            "n_news_factors": len(news_panels),
            "n_reference_factors": len(ref_panels),
        },
        "elapsed_seconds": round(elapsed, 2),
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ── 7. 写 report.md ──
    _write_report(out_dir / "report.md", result, args, news_panels, ref_panels)

    # ── 8. 写 manifest.json ──
    manifest = {
        "command": "news_sentiment_kill_gate",
        "args": vars(args),
        "run_id": run_id,
        "exit_code": 0,
        "time": datetime.now(_tz.utc).isoformat(),
        "git_sha": git_sha,
        "elapsed_seconds": round(elapsed, 2),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[kill-gate] DONE in {elapsed:.1f}s")
    print(f"[kill-gate] kill = {kill}")
    print(f"[kill-gate] outputs: {out_dir}")
    return 0


def _write_report(path, result, args, news_panels, ref_panels) -> None:
    lines: list[str] = []
    lines.append("# 新闻情绪因子 Kill-Gate 评估报告")
    lines.append("")
    lines.append(f"- **Run ID**: {result['run_id']}")
    lines.append(f"- **评估窗口**: {args.start} → {args.end}")
    lines.append(f"- **Horizons**: {args.horizons}")
    lines.append(f"- **新闻因子数**: {len(news_panels)}")
    lines.append(f"- **参考因子数**: {len(ref_panels)}")
    lines.append(
        f"- **结论**: {'KILL (写负结论文档)' if result['kill'] else 'PASS (继续 W2/W3 验证)'}"
    )
    if result["kill"]:
        lines.append(f"- **Kill 原因**: {'; '.join(result['kill_reason'])}")
    lines.append("")
    lines.append("## 1. 配置")
    lines.append("")
    lines.append("依据 `docs/research/news_sentiment_alpha_design_20260727.md` §4.2。")
    lines.append("评估在样本不足 30-60 天的情况下做 kill-gate 快检：")
    lines.append("- IC 序列统计仅作参考（设计文档 §4.2 Kill A 明确说明）。")
    lines.append("- **截面 rank correlation 不需时序深度**，是更可靠判据。")
    lines.append("")
    lines.append("## 2. IC 评估结果")
    lines.append("")
    lines.append(
        "| Factor | Horizon | mean_IC | IR | t_stat | p_value | n_dates | valid_dates |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for _key, r in sorted(
        result["ic_results"].items(),
        key=lambda kv: (
            -abs(kv[1].get("ir") or 0)
            if not np.isnan(kv[1].get("ir") or float("nan"))
            else 0
        ),
    ):
        lines.append(
            f"| {r['factor']} | {r['horizon']} | "
            f"{r['mean_ic']:.4f} | {r['ir']:.3f} | "
            f"{r['t_stat']:.2f} | {r['p_value']:.3f} | "
            f"{r['n_dates']} | {r['valid_dates']} |"
        )
    lines.append("")
    lines.append("IC 通过条件（|IR| > 0.5 且 p < 0.05）的因子:")
    if result["ic_pass_factors"]:
        for f in result["ic_pass_factors"]:
            lines.append(f"- ✅ {f}")
    else:
        lines.append("- (无)")
    lines.append("")

    lines.append("## 3. 截面秩相关 (news × reference)")
    lines.append("")
    lines.append(
        "| News Factor | Reference Factor | n_dates | mean_ρ | std_ρ | max_|ρ| |"
    )
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in sorted(
        result["corr_results"],
        key=lambda r: (
            -abs(r.get("max_abs_rho") or 0)
            if not np.isnan(r.get("max_abs_rho") or float("nan"))
            else 0
        ),
    ):
        lines.append(
            f"| {r['news_factor']} | {r['ref_factor']} | "
            f"{r['n_dates']} | {r['mean_rho']:.3f} | "
            f"{r['std_rho']:.3f} | {r['max_abs_rho']:.3f} |"
        )
    lines.append("")
    lines.append("增量信息通过条件（与所有参考因子 max |ρ| < 0.6）的因子:")
    if result["corr_pass_factors"]:
        for f in result["corr_pass_factors"]:
            lines.append(f"- ✅ {f}")
    else:
        lines.append("- (无)")
    lines.append("")

    lines.append("## 4. 参考因子说明")
    lines.append("")
    lines.append("| 参考因子 | 来源 | 对应 short-alpha 因子 |")
    lines.append("|---|---|---|")
    lines.append("| cgo | 本仓 capital_gain_overhang 现场计算 | cgo |")
    lines.append(
        "| pv_short_cycle_proxy_ret5d | close.pct_change(5) | pv_short_cycle (代理) |"
    )
    lines.append(
        "| pv_vol20_proxy | daily_ret.rolling(20).std | pv_short_cycle (波动率代理) |"
    )
    lines.append(
        "| pv_volume_chg5d_proxy | volume.pct_change(5) | pv_short_cycle (量能代理) |"
    )
    lines.append("| dt_inst_net / dt_retail_net 等 | 本仓 dragon_tiger.py 注册 | lhb |")
    lines.append("| limit_up_20d_count | 本仓 defense_event.py 注册 | (pead 代理) |")
    lines.append("")
    lines.append(
        "**注**：本仓未直接实现 `pv_short_cycle` 和 `pead` 因子，"
        "已用最贴近的代理 (5d 价格动量、20d 波动率、5d 量能变化、limit_up 频次)"
    )
    lines.append(
        "作为短线量价代理；如需更严谨的对比需要 short_alpha_admission 仓的原实现。"
    )
    lines.append("")
    lines.append("## 5. 最终决策")
    lines.append("")
    if result["kill"]:
        lines.append("**结论：KILL**")
        lines.append("")
        lines.append(
            "依据 `docs/research/news_sentiment_alpha_design_20260727.md` §4.2："
        )
        lines.append("> 若普遍 |ρ| ≥ 0.6 → 新闻相对已有因子无增量，")
        lines.append('> 结论"短线量价已隐含情绪信息"，写负结论文档。')
        lines.append("")
        lines.append("**下一步动作**:")
        lines.append(
            "1. 写负结论文档到 `docs/research/news_sentiment_kill_negative_<date>.md`"
        )
        lines.append(
            "2. 通知产品停止每日规则打分 (`scripts/news_sentiment/daily_collect.py` 仍跑，但仅raw层)"
        )
        lines.append("3. 数据采集不停：raw 仍按日累积，留待 short-alpha 联调时复用")
    else:
        lines.append("**结论：PASS** (继续 W2/W3 验证)")
        lines.append("")
        lines.append("依据 §4.2 双判据：")
        lines.append(f"- IC 通过因子数: {len(result['ic_pass_factors'])}")
        lines.append(f"- 增量信息通过因子数: {len(result['corr_pass_factors'])}")
        lines.append("")
        lines.append("**下一步动作**:")
        lines.append("1. 启用 LLM 重打分对 IC 通过的子集做 30-60 天累积")
        lines.append("2. 累积到 60 天后做第二批 conditional-IC")
        lines.append(
            "3. 配合 `analysis-v2 eval conditional-ic --start --end --factor-list <子集>` 全库对比"
        )
    lines.append("")
    lines.append("## 6. 复跑命令")
    lines.append("")
    lines.append("```bash")
    lines.append("uv run python scripts/news_sentiment/kill_gate_eval.py \\")
    lines.append(f"  --start {args.start} --end {args.end} \\")
    lines.append(f"  --horizons {args.horizons}")
    lines.append("```")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
