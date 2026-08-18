"""纯量价版 ens_equal — 2年IC验证 (pyarrow dataset + vectorized)"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from scipy.stats import spearmanr, ttest_1samp

SRC = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
MKT = str(SRC / "data_cache/market_data/daily/stock_daily")


def compute_ic(start="2024-06-01", end="2026-06-30"):
    t0 = time.time()
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    warmup_s = (s - pd.Timedelta(days=250)).strftime("%Y-%m-%d")

    # Use pyarrow dataset to load efficiently
    dataset = ds.dataset(MKT, format="parquet", partitioning="hive")
    table = dataset.to_table(
        filter=(pc.field("date") >= warmup_s) & (pc.field("date") <= end),
        columns=["date", "symbol", "close", "volume", "amount", "change_pct"],
    )
    df_full = table.to_pandas()
    df_full["symbol"] = df_full["symbol"].str.lower()
    df_full["dt"] = pd.to_datetime(df_full["date"])
    print(
        f"Loaded: {len(df_full)} rows, {df_full['symbol'].nunique()} symbols, "
        f"{df_full['dt'].nunique()} days ({time.time() - t0:.1f}s)"
    )

    df_full = df_full.sort_values(["symbol", "dt"]).reset_index(drop=True)

    # Vectorized factor computation per symbol
    print("Computing factors...", flush=True)
    grps = df_full.groupby("symbol", sort=False)

    results = []
    for _name, grp in grps:
        grp = grp.sort_values("dt").copy()
        n = len(grp)
        c = grp["close"].values
        v = grp["volume"].values
        a = grp["amount"].values
        ret = grp["change_pct"].values / 100.0
        dts = grp["dt"].values

        # EMA(close, 120)
        alpha = 2 / (120 + 1)
        ema = np.full(n, np.nan)
        ema[0] = c[0]
        for i in range(1, n):
            ema[i] = alpha * c[i] + (1 - alpha) * ema[i - 1]
        # NaN first 119
        ema[:119] = np.nan

        # BBIC: rolling 20 SMA + std
        bbic = np.full(n, np.nan)
        if n >= 20:
            for i in range(19, n):
                window = c[i - 19 : i + 1]
                sma = window.mean()
                std = window.std(ddof=0)
                if std > 1e-10:
                    bbic[i] = (c[i] - (sma - 2 * std)) / (4 * std)
                else:
                    bbic[i] = 0.5

        # Force index: (close - prev_close) * volume
        fi = np.full(n, np.nan)
        fi[1:] = np.diff(c) * v[1:]
        # EMA-13 of force_index
        fi_ma = np.full(n, np.nan)
        alpha13 = 2 / (13 + 1)
        valid_fi = np.argwhere(~np.isnan(fi)).flatten()
        if len(valid_fi) >= 13:
            start_idx = valid_fi[0]
            fi_ma[start_idx] = fi[start_idx]
            for i in range(start_idx + 1, n):
                if np.isnan(fi[i]):
                    fi_ma[i] = fi_ma[i - 1]
                else:
                    fi_ma[i] = alpha13 * fi[i] + (1 - alpha13) * fi_ma[i - 1]
            fi_ma[: start_idx + 12] = np.nan  # min_periods=13

        # VPT: cumsum(volume * close.pct_change()), then 12-day diff
        pct_chg = np.zeros(n)
        pct_chg[1:] = (c[1:] - c[:-1]) / c[:-1]
        pct_chg[0] = 0
        vpt = np.cumsum(v * pct_chg)
        vpt_12 = np.full(n, np.nan)
        vpt_12[12:] = vpt[12:] - vpt[:-12]

        # Next-day return
        ret_next = np.full(n, np.nan)
        ret_next[:-1] = ret[1:]

        results.append(
            pd.DataFrame(
                {
                    "dt": dts,
                    "symbol": grp["symbol"].values,
                    "emac_120": ema,
                    "bbic": bbic,
                    "force_index_ma": fi_ma,
                    "vpt_12": vpt_12,
                    "amount": a,
                    "volume": v,
                    "ret_next": ret_next,
                }
            )
        )
        if len(results) % 1000 == 0:
            print(f"  ... {len(results)} stocks ({time.time() - t0:.1f}s)", flush=True)

    df_full = pd.concat(results, ignore_index=True)
    print(f"Factors done ({time.time() - t0:.1f}s)")

    # Filter to eval period
    mask = (df_full["dt"] >= s) & (df_full["dt"] <= e)
    needed = [
        "emac_120",
        "bbic",
        "force_index_ma",
        "vpt_12",
        "amount",
        "volume",
        "ret_next",
    ]
    df_eval = df_full[mask].dropna(subset=needed)
    df_eval = df_eval[(df_eval["ret_next"] > -0.11) & (df_eval["ret_next"] < 0.11)]
    print(f"Eval rows: {len(df_eval)} ({time.time() - t0:.1f}s)")

    ic_vals = []
    for dt, day in df_eval.groupby("dt"):
        if len(day) < 200:
            continue
        r = day[needed[:-1]].rank(pct=True)
        mf_rev = (
            -0.35 * r["amount"]
            - 0.25 * r["volume"]
            - 0.15 * r["vpt_12"]
            - 0.15 * r["force_index_ma"]
        )
        aplus = (
            0.15 * r["emac_120"]
            + 0.12 * r["bbic"]
            - 0.07 * r["amount"]
            - 0.05 * r["volume"]
        )
        champ = (
            0.20 * r["emac_120"]
            + 0.15 * r["bbic"]
            - 0.15 * r["amount"]
            - 0.10 * r["volume"]
            - 0.05 * r["force_index_ma"]
        )
        pure = (
            -0.30 * r["amount"]
            - 0.25 * r["volume"]
            - 0.15 * r["vpt_12"]
            - 0.15 * r["force_index_ma"]
        )
        ens = (
            mf_rev.rank(pct=True)
            + aplus.rank(pct=True)
            + champ.rank(pct=True)
            + pure.rank(pct=True)
        )
        ic_val, _ = spearmanr(ens, day["ret_next"])
        ic_vals.append(
            {"date": str(dt.date()), "ic": round(float(ic_val), 6), "n": len(day)}
        )

    if len(ic_vals) < 10:
        return None

    ic_s = [x["ic"] for x in ic_vals]
    ic_mean, ic_std = float(np.mean(ic_s)), float(np.std(ic_s))
    ic_ir = ic_mean / ic_std * math.sqrt(len(ic_s)) if ic_std > 0 else 0
    t_stat, p_val = ttest_1samp(ic_s, 0)
    pos_pct = float((np.array(ic_s) > 0).mean())

    print(f"\n{'=' * 70}")
    print(f"  纯量价版 ens_equal — 日频 IC ({start} ~ {end})")
    print(f"  IC天数: {len(ic_vals)}  耗时: {time.time() - t0:.1f}s")
    print(f"  mean_IC={ic_mean:+.4f}  std={ic_std:.4f}  IR={ic_ir:+.2f}")
    print(f"  t={t_stat:+.2f}  p={p_val:.6f}  pos={pos_pct:.1%}")
    print(f"  min={min(ic_s):+.4f}  max={max(ic_s):+.4f}")
    verdict = (
        "✅ 有信号 (IC≥0.05, IR≥0.4)"
        if abs(ic_mean) >= 0.05 and ic_ir >= 0.4
        else "⚠️ 弱信号 (0.02≤IC<0.05)"
        if abs(ic_mean) >= 0.02
        else "❌ 无信号"
    )
    print(f"  {verdict}")
    print(f"{'=' * 70}")

    result = {
        "mean_ic": ic_mean,
        "std_ic": ic_std,
        "ir": ic_ir,
        "t_stat": t_stat,
        "p_value": p_val,
        "pos_pct": pos_pct,
        "n_days": len(ic_vals),
        "start": start,
        "end": end,
        "elapsed_seconds": round(time.time() - t0, 1),
        "verdict": verdict,
    }
    out = SRC / "data_cache" / "temp" / "backtest" / "ens_equal_pure_pv_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"结果 -> {out}")
    return result


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-06-01")
    ap.add_argument("--end", default="2026-06-30")
    args = ap.parse_args()
    compute_ic(args.start, args.end)
