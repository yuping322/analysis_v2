"""纯量价版 ens_equal — 2年IC验证 (panel-vectorized)"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from scipy.stats import spearmanr, ttest_1samp

SRC = Path(__file__).resolve().parent.parent
MKT = str(SRC / "data_cache/market_data/daily/stock_daily")


def compute_ic(start="2024-06-01", end="2026-06-30"):
    t0 = time.time()
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    warmup = (s - pd.Timedelta(days=250)).strftime("%Y-%m-%d")

    # 1. 批量读取
    dataset = ds.dataset(MKT, format="parquet", partitioning="hive")
    table = dataset.to_table(
        filter=(pc.field("date") >= warmup) & (pc.field("date") <= end),
        columns=["date", "symbol", "close", "volume", "amount", "change_pct"],
    )
    df = table.to_pandas()
    df["symbol"] = df["symbol"].str.lower()
    # 去重 (同一天同一股票)
    df = df.drop_duplicates(subset=["date", "symbol"], keep="first")
    print(
        f"Loaded: {len(df)} rows, {df['symbol'].nunique()} symbols, "
        f"{df['date'].nunique()} days ({time.time() - t0:.1f}s)"
    )

    # 2. Pivot → date×symbol panel
    df = df.set_index(["date", "symbol"])
    close = df["close"].unstack()
    volume = df["volume"].unstack()
    amount = df["amount"].unstack()
    ret_raw = df["change_pct"].unstack()
    dates = close.index.astype(str).tolist()
    N = close.shape[1]
    print(f"Panel: {len(dates)}d × {N}s ({time.time() - t0:.1f}s)")

    # 3. 向量化因子计算
    # 先对列排序 —— ewm/rolling 需要按 date 排序, unstack 后的 index 已有序
    emac_120 = close.ewm(span=120, min_periods=120, adjust=False).mean()
    bb_sma = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    bb_span = bb_sma + 2 * bb_std - (bb_sma - 2 * bb_std)
    bbic = (close - (bb_sma - 2 * bb_std)) / bb_span.replace(0, np.nan)
    bbic = bbic.clip(0, 1)
    fi = close.diff() * volume
    fi_ma = fi.ewm(span=13, min_periods=13, adjust=False).mean()
    pct_chg = close.pct_change()
    vpt = (volume * pct_chg).fillna(0).cumsum()
    vpt_12 = vpt.diff(12)
    ret_fwd = (ret_raw / 100.0).shift(-1)
    print(f"Factors done ({time.time() - t0:.1f}s)")

    # 4. 逐日 IC
    eval_idx = [i for i, d in enumerate(dates) if start <= d <= end]
    ic_vals, last_log = [], time.time()

    for idx in eval_idx:
        day = pd.DataFrame(
            {
                "emac_120": emac_120.iloc[idx],
                "bbic": bbic.iloc[idx],
                "force_index_ma": fi_ma.iloc[idx],
                "vpt_12": vpt_12.iloc[idx],
                "amount": amount.iloc[idx],
                "volume": volume.iloc[idx],
                "ret_next": ret_fwd.iloc[idx],
            }
        ).dropna()
        if len(day) < 200:
            continue
        day = day[(day["ret_next"] > -0.11) & (day["ret_next"] < 0.11)]

        r = day[
            ["amount", "volume", "vpt_12", "force_index_ma", "emac_120", "bbic"]
        ].rank(pct=True)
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
            {"date": dates[idx], "ic": round(float(ic_val), 6), "n": len(day)}
        )

        if len(ic_vals) % 50 == 0 and len(ic_vals) > 0:
            recent = np.mean([x["ic"] for x in ic_vals[-50:]]) if ic_vals else 0
            print(f"  ... {len(ic_vals)}d, avg_IC={recent:+.4f}", flush=True)

    elapsed = time.time() - t0
    if len(ic_vals) < 10:
        print(f"Only {len(ic_vals)} IC values")
        return None

    ic_s = np.array([x["ic"] for x in ic_vals])
    ic_mean, ic_std = float(ic_s.mean()), float(ic_s.std())
    ic_ir = ic_mean / ic_std * math.sqrt(len(ic_s)) if ic_std > 0 else 0
    t_stat, p_val = ttest_1samp(ic_s, 0)
    pos_pct = float((ic_s > 0).mean())

    print(f"\n{'=' * 70}")
    print(f"  纯量价版 ens_equal — 日频 IC ({start} ~ {end})")
    print(f"  IC天数: {len(ic_vals)}/{len(eval_idx)}  耗时: {elapsed:.1f}s")
    print(f"  mean_IC={ic_mean:+.4f}  std={ic_std:.4f}  IR={ic_ir:+.2f}")
    print(f"  t={t_stat:+.2f}  p={p_val:.6f}  pos={pos_pct:.1%}")
    print(f"  min={ic_s.min():+.4f}  max={ic_s.max():+.4f}")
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
        "elapsed_seconds": round(elapsed, 1),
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
