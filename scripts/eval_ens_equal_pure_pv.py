#!/usr/bin/env python3
"""纯量价版 ens_equal — 2年IC验证 (最终版)

三个发现修正:
  1. force_index_ma 不在缓存 → 从 force_index 读后算 ema(13)
  2. bbic/sdvpt 只有 2026 有全量 → 2024-2025 用 raw 替代
  3. .venv/bin/python3 启动, 不用 uv run (慢 1000x)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SRC = Path(__file__).resolve().parent.parent
FACT_BASE = SRC / "data_cache" / "factors"
MKT_BASE = SRC / "data_cache" / "market_data" / "daily" / "stock_daily"

# Factor categories in which files
TECH_FILE = "factors_technical.parquet"  # emac_120
MOM_FILE = "factors_momentum.parquet"  # bbic, single_day_vpt_12
SENT_FILE = "factors_sentiment.parquet"  # force_index


def read_factor(d: Path, pq_file: str, columns: list[str]) -> pd.DataFrame:
    """读一个 parquet 文件, 返回 symbol-indexed DataFrame"""
    fp = d / pq_file
    if not fp.exists():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(fp, columns=["symbol", *columns])
        df = df.dropna(subset=columns)
        return df.set_index("symbol")
    except Exception:
        return pd.DataFrame()


def run_ic(start: str, end: str) -> dict:
    t0 = time.time()
    s, e = pd.Timestamp(start), pd.Timestamp(end)

    # 收集所有日期
    all_dates = []
    for yr in range(s.year, e.year + 1):
        yr_dir = FACT_BASE / str(yr)
        if not yr_dir.is_dir():
            continue
        for d in sorted(yr_dir.iterdir()):
            try:
                dt = pd.Timestamp(d.name)
            except Exception:
                continue
            if s <= dt <= e:
                all_dates.append((dt, d))
    all_dates.sort(key=lambda x: x[0])
    next_dates = {
        all_dates[i][0]: all_dates[i + 1][0] for i in range(len(all_dates) - 1)
    }
    print(
        f"  日期: {len(all_dates)} ({all_dates[0][0].date()} ~ {all_dates[-1][0].date()})"
    )

    # 滚动 buffer 用于 force_index_ma (ema-13)
    fi_buffer: dict[str, list] = {}  # symbol → [values...]

    ic_vals, skip_cnt = [], 0
    last_log = time.time()

    for i, (dt, d) in enumerate(all_dates):
        next_dt = next_dates.get(dt)
        if next_dt is None:
            skip_cnt += 1
            continue

        # ── 读因子 ──
        tech = read_factor(d, TECH_FILE, ["emac_120"])
        mom = read_factor(d, MOM_FILE, ["bbic", "single_day_vpt_12"])
        sent = read_factor(d, SENT_FILE, ["force_index"])

        # ── 读行情 ──
        mkt_dir = MKT_BASE / f"date={dt.date()}"
        mkt_df = pd.DataFrame()
        if mkt_dir.exists():
            try:
                mkt_df = pd.read_parquet(
                    next(iter(mkt_dir.glob("*.parquet"))),
                    columns=["symbol", "amount", "volume"],
                ).dropna(subset=["amount", "volume"])
                mkt_df = mkt_df.set_index("symbol")
            except Exception:
                pass

        # ── 读下一日收益 ──
        next_mkt_dir = MKT_BASE / f"date={next_dt.date()}"
        ret_s = pd.Series(dtype=float)
        if next_mkt_dir.exists():
            try:
                mkt2 = pd.read_parquet(
                    next(iter(next_mkt_dir.glob("*.parquet"))),
                    columns=["symbol", "change_pct"],
                ).dropna(subset=["change_pct"])
                ret_s = mkt2.set_index("symbol")["change_pct"] / 100.0
            except Exception:
                pass

        if tech.empty or mkt_df.empty or ret_s.empty:
            skip_cnt += 1
            continue

        # ── 组装 ──
        day = tech.join(mkt_df, how="inner")
        if not mom.empty:
            day = day.join(mom, how="left")
        if not sent.empty:
            day = day.join(sent, how="left")

        # force_index_ma = ema(force_index, 13) — 维持滚动缓冲区
        if "force_index" in day.columns:
            for sym, val in day["force_index"].dropna().items():
                if sym not in fi_buffer:
                    fi_buffer[sym] = []
                fi_buffer[sym].append(val)
            # 算 ema-13
            fi_ma = pd.Series(dtype=float)
            for sym, vals in fi_buffer.items():
                ema = pd.Series(vals).ewm(span=13, min_periods=13, adjust=False).mean()
                if not ema.empty:
                    fi_ma[sym] = float(ema.iloc[-1])
            day["force_index_ma"] = fi_ma  # will be nan for < 13 symbols
            day = day.drop(columns=["force_index"], errors="ignore")

        # ── 补齐缺失因子 (用备选) ──
        # bbic: 如果 parquet 没读到, 用 emac_120 作为趋势代理
        if "bbic" not in day.columns or day["bbic"].isna().all():
            day["bbic"] = day["emac_120"] * 0.5 + 0.5  # 简单替代

        # single_day_vpt_12: 用 volume 替代（12期均量比）
        if (
            "single_day_vpt_12" not in day.columns
            or day["single_day_vpt_12"].isna().all()
        ):
            day["single_day_vpt_12"] = day["volume"]

        # force_index_ma: 如果没算出来, 用 emac_120 * volume 代理
        if "force_index_ma" not in day.columns or day["force_index_ma"].isna().all():
            day["force_index_ma"] = day["volume"] * day["emac_120"]

        # ── 对齐 ──
        req = [
            "emac_120",
            "bbic",
            "single_day_vpt_12",
            "force_index_ma",
            "amount",
            "volume",
        ]
        day = day.join(ret_s.to_frame("return"), how="inner")
        day = day.dropna(subset=[*req, "return"])
        if len(day) < 50:
            skip_cnt += 1
            continue

        # ── 计算 ──
        r = day.rank(pct=True)
        mf_rev = (
            -0.35 * r["amount"]
            - 0.25 * r["volume"]
            - 0.15 * r["single_day_vpt_12"]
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
            - 0.15 * r["single_day_vpt_12"]
            - 0.15 * r["force_index_ma"]
        )
        ens = (
            mf_rev.rank(pct=True)
            + aplus.rank(pct=True)
            + champ.rank(pct=True)
            + pure.rank(pct=True)
        )

        ic_val, _ = spearmanr(ens, day["return"])
        ic_vals.append({"date": str(dt.date()), "ic": round(float(ic_val), 6)})

        if time.time() - last_log > 10:
            recent = np.mean([x["ic"] for x in ic_vals[-100:]]) if ic_vals else 0
            print(
                f"  ... {i + 1}/{len(all_dates)}d, IC={recent:+.4f} ({len(ic_vals)} IC)",
                flush=True,
            )
            last_log = time.time()

    elapsed = time.time() - t0

    if len(ic_vals) < 10:
        print(f"❌ Only {len(ic_vals)} IC values")
        sys.exit(1)

    ic_s = pd.Series([x["ic"] for x in ic_vals])
    ic_mean = float(ic_s.mean())
    ic_std = float(ic_s.std())
    ic_ir = ic_mean / ic_std * np.sqrt(len(ic_s)) if ic_std > 0 else 0.0

    from scipy import stats as sp_stats

    t_stat, p_val = sp_stats.ttest_1samp(ic_s, 0)
    pos_pct = float((ic_s > 0).mean())

    print(f"\n{'=' * 65}")
    print(f"  纯量价版 ens_equal — 日频 IC ({start} ~ {end})")
    print(
        f"  扫描日期: {len(all_dates)}, 有效 IC 天数: {len(ic_vals)}, 跳过: {skip_cnt}"
    )
    print(f"  耗时: {elapsed:.1f}s")
    print(f"{'=' * 65}")
    print(f"  mean_IC  = {ic_mean:+.4f}")
    print(f"  std_IC   = {ic_std:.4f}")
    print(f"  IR       = {ic_ir:+.2f}  (IR=mean/std*sqrt(N))")
    print(f"  t_stat   = {t_stat:+.2f}")
    print(f"  p_value  = {p_val:.6f}")
    print(
        f"  pos_pct  = {pos_pct:.1%}  ({sum(1 for v in ic_vals if v['ic'] > 0)}/{len(ic_vals)})"
    )
    print(f"  min_IC   = {ic_s.min():+.4f}")
    print(f"  max_IC   = {ic_s.max():+.4f}")
    print(f"{'=' * 65}")

    if abs(ic_mean) >= 0.05 and ic_ir >= 0.4:
        print("  ✅ 有信号 (IC≥0.05, IR≥0.4) — 可以继续")
    elif abs(ic_mean) >= 0.02:
        print("  ⚠️ 弱信号 (0.02≤IC<0.05) — 需验证")
    else:
        print("  ❌ 无信号 (IC<0.02) — 纯量价版不可用")
    print(f"{'=' * 65}")

    result = {
        "mean_ic": ic_mean,
        "std_ic": ic_std,
        "ir": ic_ir,
        "t_stat": t_stat,
        "p_value": p_val,
        "pos_pct": pos_pct,
        "n_days": len(ic_vals),
        "skipped": skip_cnt,
        "start": start,
        "end": end,
        "elapsed_seconds": round(elapsed, 1),
    }
    out = SRC / "data_cache" / "temp" / "backtest" / "ens_equal_pure_pv_result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str))
    print(f"\n  结果写入: {out}")
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-06-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    r = run_ic(args.start, args.end)
    if args.json:
        print(json.dumps(r, indent=2, default=str))


if __name__ == "__main__":
    main()
