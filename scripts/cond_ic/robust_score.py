"""S1: RobustScore - 抗周期评分漏斗.

定义：
  对每个因子 F，在多个滚动窗口上计算 IC 序列，统计：
  - P(|IC_W| > 0.03)  : 信号稳定率
  - sign 一致率         : 方向稳定性
  - mean(IC_W) / std   : 信号强度 / 噪声
  - RobustScore: 综合分

判据：
  C 类（抗周期）: 任意窗口下 |IC|>0.03 的占比 ≥ 0.7，sign 一致率 ≥ 0.85
  D 类（周期失效）: 50%+ 窗口 |IC|<0.02，但 max|IC|>0.10
  灰区：其它

执行：
  uv run python3 scripts/cond_ic/robust_score.py --sample 30
  uv run python3 scripts/cond_ic/robust_score.py --full
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.core import FactorCache

# ---------------- Rolling IC engine ----------------


def _cs_ic(factor_df: pd.DataFrame, returns_df: pd.DataFrame) -> float:
    """单截面 Spearman IC，要求 ≥30 只有效对。"""
    mask = factor_df.notna() & returns_df.notna()
    n = int(mask.sum())
    if n < 30:
        return np.nan
    f = factor_df[mask].rank()
    r = returns_df[mask].rank()
    return float(f.corr(r))


def factor_cum_ic_series(
    factor_df: pd.DataFrame,
    returns_df: pd.DataFrame,
) -> pd.Series:
    """逐日截面 IC，返回 Series（index=date）。"""
    ic_list = []
    for dt in factor_df.index:
        ic = _cs_ic(factor_df.loc[dt], returns_df.loc[dt])
        ic_list.append((dt, ic))
    s = pd.Series(dict(ic_list))
    s.index.name = "date"
    return s


def rolling_window_ic(
    factor_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    window: int,
    step: int = 5,
) -> dict:
    """对每个滚动窗口 W：在窗口内的所有截面上求均值 IC + t_stat。

    返回 dict: {window_id: {start, end, mean_ic, std_ic, n_dates, t_stat, sign_frac}}
    """
    dates = factor_df.index
    n = len(dates)
    out = {}
    wid = 0
    for start_idx in range(0, n - window + 1, step):
        end_idx = start_idx + window
        if end_idx > n:
            break
        sub_f = factor_df.iloc[start_idx:end_idx]
        sub_r = returns_df.iloc[start_idx:end_idx]
        # 逐截面 IC
        ics = []
        for dt in sub_f.index:
            ic = _cs_ic(sub_f.loc[dt], sub_r.loc[dt])
            if not np.isnan(ic):
                ics.append(ic)
        if len(ics) < 5:
            continue
        ics_arr = np.array(ics)
        mean_ic = float(np.mean(ics_arr))
        std_ic = float(np.std(ics_arr, ddof=1)) if len(ics_arr) > 1 else 0.0
        n_dates = len(ics_arr)
        t_stat = mean_ic / (std_ic / np.sqrt(n_dates)) if std_ic > 0 else 0.0
        sign_frac = (
            float((np.sign(ics_arr) == np.sign(mean_ic)).mean())
            if mean_ic != 0
            else 0.0
        )
        out[wid] = {
            "start": str(sub_f.index[0]),
            "end": str(sub_f.index[-1]),
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "n_dates": n_dates,
            "t_stat": t_stat,
            "sign_frac": sign_frac,
            "abs_ic": abs(mean_ic),
        }
        wid += 1
    return out


def rolling_window_ic_from_series(
    ic_series: pd.Series,
    window: int,
    step: int = 5,
) -> dict:
    """与 rolling_window_ic 数值恒等，但输入是预计算的逐日 IC 序列。

    统计公式与 rolling_window_ic 完全一致（mean/std/t_stat/sign_frac），
    只是跳过窗口内重复的单截面 Spearman。
    """
    vals = ic_series.values
    dates = ic_series.index
    n = len(vals)
    out = {}
    wid = 0
    for start_idx in range(0, n - window + 1, step):
        end_idx = start_idx + window
        if end_idx > n:
            break
        sub = vals[start_idx:end_idx]
        ics_arr = sub[~np.isnan(sub)]
        if len(ics_arr) < 5:
            continue
        mean_ic = float(np.mean(ics_arr))
        std_ic = float(np.std(ics_arr, ddof=1)) if len(ics_arr) > 1 else 0.0
        n_dates = len(ics_arr)
        t_stat = mean_ic / (std_ic / np.sqrt(n_dates)) if std_ic > 0 else 0.0
        sign_frac = (
            float((np.sign(ics_arr) == np.sign(mean_ic)).mean())
            if mean_ic != 0
            else 0.0
        )
        out[wid] = {
            "start": str(dates[start_idx]),
            "end": str(dates[end_idx - 1]),
            "mean_ic": mean_ic,
            "std_ic": std_ic,
            "n_dates": n_dates,
            "t_stat": t_stat,
            "sign_frac": sign_frac,
            "abs_ic": abs(mean_ic),
        }
        wid += 1
    return out


# ---------------- RobustScore ----------------


def robust_score(window_results: dict) -> dict:
    """对窗口结果计算 RobustScore + C/D 分类标签。"""
    if not window_results:
        return {
            "n_windows": 0,
            "mean_ic": np.nan,
            "std_ic": np.nan,
            "robust_score": np.nan,
            "signal_frac": np.nan,
            "sign_consistency": np.nan,
            "max_abs_ic": np.nan,
            "class": "EMPTY",
        }
    ics = np.array([w["mean_ic"] for w in window_results.values()])
    abs_ics = np.abs(ics)
    signs = np.sign(ics)
    n = len(ics)

    signal_frac = float((abs_ics > 0.03).mean())  # 信号稳定率
    sign_consistency = float((signs == signs[0]).mean()) if n > 0 else 0.0
    mean_ic = float(np.mean(ics))
    std_ic = float(np.std(ics, ddof=1)) if n > 1 else 0.0
    max_abs_ic = float(abs_ics.max()) if n > 0 else 0.0
    # RobustScore: 1 - std/|mean| × sign_consistency × signal_frac
    cv = std_ic / (abs(mean_ic) + 1e-9)
    raw = (1.0 / (1.0 + cv)) * signal_frac * sign_consistency
    out = {
        "n_windows": n,
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "robust_score": float(raw),
        "signal_frac": signal_frac,
        "sign_consistency": sign_consistency,
        "max_abs_ic": max_abs_ic,
    }
    # 分类
    abs_mean = abs(mean_ic)
    if signal_frac >= 0.7 and sign_consistency >= 0.85 and abs_mean >= 0.02:
        out["class"] = "C"  # 抗周期
    elif float((abs_ics < 0.02).mean()) >= 0.5 and max_abs_ic > 0.10:
        out["class"] = "D"  # 周期失效
    elif abs_mean >= 0.02 and signal_frac >= 0.5:
        out["class"] = "A"  # 全局弱信号
    else:
        out["class"] = "GRAY"
    return out


# ---------------- Factor pool ----------------


def list_all_factors(start: str = "2024-01-01", end: str = "2026-07-31") -> list[str]:
    """从 FactorCache 拉真正可用的因子名清单。"""
    cache = FactorCache()
    return list(cache.list_available(start, end))


def sample_factors(
    n: int,
    seed: int = 42,
    include: list[str] | None = None,
    start: str = "2024-01-01",
    end: str = "2026-07-31",
) -> list[str]:
    all_f = list_all_factors(start, end)
    rng = np.random.default_rng(seed)
    if include:
        selected = [f for f in include if f in all_f]
        rest = [f for f in all_f if f not in selected]
        n_rest = max(0, n - len(selected))
        rest_sample = (
            list(rng.choice(rest, size=min(n_rest, len(rest)), replace=False))
            if rest
            else []
        )
        return selected + rest_sample
    return list(rng.choice(all_f, size=min(n, len(all_f)), replace=False))


# ---------------- Main ----------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=30, help="抽样因子数（含 champion）")
    ap.add_argument("--full", action="store_true", help="跑全库")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--end", default="2026-07-31")
    ap.add_argument("--windows", default="20,40,60", help="滑窗长度列表")
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--out", default="scripts/cond_ic/output/robust_score_v2.csv")
    ap.add_argument(
        "--prefilter",
        default="",
        help="使用既有 full_eval.csv 预筛，输入文件路径，仅对该表中 p_value < 0.05 的因子打分",
    )
    ap.add_argument(
        "--resume", action="store_true", help="读已有 --out CSV，跳过已完成因子续跑"
    )
    args = ap.parse_args()

    print(f"=== S1 RobustScore | window={args.windows} step={args.step} ===")
    cache = FactorCache()
    windows = [int(x) for x in args.windows.split(",")]

    # 抽样
    champions = [
        "cr_20",
        "bear_power",
        "emac_60",
        "volume_1m",
        "mass",
        "mom20",
        "cci_88",
        "price_3m",
        "talib_cci_20",
        "talib_mfi_14",
        "talib_ad",
    ]

    # 预筛：基于既有 full_eval 取显著因子
    if args.prefilter:
        pre_path = ROOT / args.prefilter
        if pre_path.exists():
            pre_df = pd.read_csv(pre_path)
            # p_value < 0.05 + n_dates >= 30
            if "ic_p_value" in pre_df.columns:
                pre_df = pre_df[
                    (pre_df["ic_p_value"] < 0.05) & (pre_df["n_dates"] >= 30)
                ]
                pre_factors = pre_df["factor"].tolist()
                print(
                    f"prefilter: {len(pre_factors)} factors pass (p<0.05 & n_dates>=30)"
                )
                if args.full:
                    factors = pre_factors
                else:
                    # 把 champion 也加进去
                    factors = list(set(pre_factors + champions))
                    if args.sample > 0 and len(factors) > args.sample:
                        # 排序后取 top sample
                        if "ic_ir" in pre_df.columns:
                            pre_df_sorted = (
                                pre_df.set_index("factor")
                                .loc[
                                    [f for f in factors if f in pre_df["factor"].values]
                                ]
                                .sort_values(
                                    "ic_ir", key=lambda s: s.abs(), ascending=False
                                )
                            )
                            factors = list(pre_df_sorted.head(args.sample).index)
                            factors = list(set(factors + champions))
                    print(f"sample: {len(factors)} factors")
            else:
                print("prefilter file missing 'ic_p_value' col, fallback to all")
                factors = (
                    list_all_factors(args.start, args.end)
                    if args.full
                    else sample_factors(
                        args.sample, include=champions, start=args.start, end=args.end
                    )
                )
        else:
            print(f"prefilter path not found: {pre_path}")
            factors = (
                list_all_factors(args.start, args.end)
                if args.full
                else sample_factors(
                    args.sample, include=champions, start=args.start, end=args.end
                )
            )
    elif args.full:
        factors = list_all_factors(args.start, args.end)
        print(f"full mode: {len(factors)} factors")
    else:
        factors = sample_factors(
            args.sample,
            include=champions,
            start=args.start,
            end=args.end,
        )
        print(f"sample mode: {len(factors)} factors (incl. {len(champions)} champions)")

    # 加载收益一次
    print("loading returns panel...")
    ohlcv = cache.load_market_panel(start=args.start, end=args.end)
    close = ohlcv["close"]
    returns_panel = np.log(close / close.shift(1))
    returns_panel = returns_panel.iloc[1:]  # 去掉首行 NaN
    print(f"returns panel: {returns_panel.shape}")
    print(
        "note: 2024-2025 many champion are sparse, expect RAW coverage in many windows."
    )

    rows = []
    t0 = time.time()
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume and out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(prev["factor"])
        rows = prev.to_dict("records")
        factors = [f for f in factors if f not in done]
        print(f"resume: skip {len(done)} done, {len(factors)} remaining")

    # 增量保存：每完成一个因子就 flush
    def save_incremental(rows_so_far):
        df = pd.DataFrame(rows_so_far)
        if not df.empty:
            df = df.sort_values(
                "robust_score", ascending=False, na_position="last"
            ).reset_index(drop=True)
        df.to_csv(out_path, index=False)

    for i, f in enumerate(factors, 1):
        try:
            t_factor = time.time()
            fdf = cache.get(f, start=args.start, end=args.end)
            if fdf is None or fdf.empty:
                print(f"  [{i}/{len(factors)}] {f:<25} empty", flush=True)
                continue
            # 对齐日期
            common_dates = fdf.index.intersection(returns_panel.index)
            common_syms = fdf.columns.intersection(returns_panel.columns)
            if len(common_dates) < 60 or len(common_syms) < 30:
                print(
                    f"  [{i}/{len(factors)}] {f:<25} insufficient: dates={len(common_dates)} syms={len(common_syms)}",
                    flush=True,
                )
                continue
            fdf = fdf.loc[common_dates, common_syms]
            rdt = returns_panel.loc[common_dates, common_syms]

            # 逐日 IC 只算一遍（612 次 Spearman），窗口统计从序列切片
            daily_ic = factor_cum_ic_series(fdf, rdt)
            per_window = {}
            for w in windows:
                per_window[w] = rolling_window_ic_from_series(
                    daily_ic, window=w, step=args.step
                )

            # 综合：3 个窗口结果取平均
            all_results = {}
            for w, res in per_window.items():
                for wid, stats in res.items():
                    all_results[f"w{w}_{wid}"] = stats

            score = robust_score(all_results)

            row = {
                "factor": f,
                "n_dates_panel": len(common_dates),
                "n_symbols": len(common_syms),
                **{
                    k: score[k]
                    for k in (
                        "n_windows",
                        "mean_ic",
                        "std_ic",
                        "robust_score",
                        "signal_frac",
                        "sign_consistency",
                        "max_abs_ic",
                        "class",
                    )
                },
            }
            for w in windows:
                wres = per_window[w]
                if wres:
                    sub_ics = np.array([v["mean_ic"] for v in wres.values()])
                    sub_abs = np.abs(sub_ics)
                    row[f"w{w}_signal_frac"] = float((sub_abs > 0.03).mean())
                    row[f"w{w}_mean_ic"] = float(sub_ics.mean())
                    row[f"w{w}_n_windows"] = len(sub_ics)
                else:
                    row[f"w{w}_signal_frac"] = np.nan
                    row[f"w{w}_mean_ic"] = np.nan
                    row[f"w{w}_n_windows"] = 0

            rows.append(row)
            el_factor = time.time() - t_factor
            el_total = time.time() - t0
            print(
                f"  [{i}/{len(factors)}] {f:<25} class={score['class']} "
                f"R={score['robust_score']:.3f} frac={score['signal_frac']:.2f} "
                f"ic={score['mean_ic']:+.4f}  ({el_factor:.1f}s factor / {el_total:.1f}s total)",
                flush=True,
            )

            # 每 5 个因子保存一次
            if i % 5 == 0:
                save_incremental(rows)
        except Exception as e:
            print(f"  [ERR] {f}: {type(e).__name__}: {e}", flush=True)
            continue

    # 最终保存
    save_incremental(rows)
    print(f"\n[OK] saved {out_path} rows={len(rows)}")

    # 摘要
    if rows:
        df = (
            pd.DataFrame(rows)
            .sort_values("robust_score", ascending=False, na_position="last")
            .reset_index(drop=True)
        )
        print("\n=== Class distribution ===")
        print(df["class"].value_counts().to_string())
        print("\n=== Top 10 robust ===")
        cols = [
            "factor",
            "class",
            "robust_score",
            "signal_frac",
            "sign_consistency",
            "mean_ic",
            "std_ic",
        ]
        print(df.head(10)[cols].to_string(index=False))
        print("\n=== Bottom 10 (likely D class) ===")
        cols2 = [
            "factor",
            "class",
            "robust_score",
            "signal_frac",
            "max_abs_ic",
            "mean_ic",
        ]
        print(df.tail(10)[cols2].to_string(index=False))


if __name__ == "__main__":
    main()
