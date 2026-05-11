#!/usr/bin/env python3
"""生成 AI-Gen 插件模拟 CSV 数据 — 支持完全随机化的股票/日期/参数。

用法:
    # 默认参数 (seed=42, 20 stocks, 5 days, 2024)
    python tests/generate_mock_ai_gen_data.py

    # 完全随机化
    python tests/generate_mock_ai_gen_data.py --seed 2026 --n-stocks 50 --n-dates 10

    # 输出到指定目录
    python tests/generate_mock_ai_gen_data.py --seed 99 --n-stocks 33 --n-dates 7 --output-dir /tmp/my_mock

输出:
    {output_dir}/
        YYYY-MM-DD/
            valuation.csv，regime_lab.csv，earnings_gap.csv，forensics.csv，flow_microstructure.csv
            meta.json
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="AI-Gen mock data generator")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--n-stocks", type=int, default=20, help="股票数量")
    p.add_argument("--n-dates", type=int, default=5, help="交易日数量")
    p.add_argument("--output-dir", type=str, default=None, help="输出目录")
    p.add_argument(
        "--earnings-ratio", type=float, default=0.3, help="有业绩事件的股票比例"
    )
    p.add_argument("--start-year", type=int, default=2024, help="起始年份 (默认2024)")
    p.add_argument(
        "--symbol-seed", type=int, default=None, help="符号生成种子 (默认同 --seed)"
    )
    return p.parse_args()


def make_symbols(n: int, rng: random.Random) -> list[str]:
    """生成 n 个随机 A 股代码"""
    seen = set()
    symbols = []
    exchanges = ["SZ", "SH"]
    prefixes = list(range(1000))
    rng.shuffle(prefixes)
    for p in prefixes:
        if len(symbols) >= n:
            break
        ex = rng.choice(exchanges)
        code = f"{p:06d}"
        sym = f"{code}.{ex}"
        if sym not in seen:
            seen.add(sym)
            symbols.append(sym)
    return symbols


def make_dates(n: int, rng: random.Random, start_year: int = 2024) -> list[str]:
    """生成 n 个随机交易日，覆盖整个 start_year (从1月到12月)"""
    all_bdays = pd.date_range(f"{start_year}-01-01", f"{start_year}-12-31", freq="B")
    if n >= len(all_bdays):
        return list(all_bdays.strftime("%Y-%m-%d"))
    chosen = sorted(rng.sample(list(all_bdays.strftime("%Y-%m-%d")), n))
    return chosen


def _clamp(v, lo=0, hi=100):
    return max(lo, min(hi, v))


def make_valuation(symbols, date_idx, seed):
    rng = np.random.RandomState(seed + date_idx * 10)
    n = len(symbols)
    upside = [round(rng.uniform(-15, 55), 4) for _ in range(n)]
    conf = [round(rng.uniform(0.2, 0.98), 4) for _ in range(n)]
    return pd.DataFrame(
        {"symbol": symbols, "upside_pct": upside, "valuation_confidence": conf}
    )


def make_regime_lab(symbols, date_idx, seed):
    rng = np.random.RandomState(seed + date_idx * 20)
    probs = np.abs(rng.randn(5)) + 0.05
    probs = probs / probs.sum()
    top = int(np.argmax(probs))
    rows = [
        {
            "symbol": s,
            "market_state_id": top,
            "state_confidence": round(float(probs[top]), 4),
            "liquidity_prob": round(float(probs[0]), 4),
            "earnings_prob": round(float(probs[1]), 4),
            "risk_off_prob": round(float(probs[2]), 4),
            "policy_prob": round(float(probs[3]), 4),
            "shock_prob": round(float(probs[4]), 4),
        }
        for s in symbols
    ]
    return pd.DataFrame(rows)


def make_earnings_gap(symbols, date_idx, seed, ratio=0.3):
    rng = np.random.RandomState(seed + date_idx * 30 + 7)
    n_events = max(1, int(len(symbols) * ratio))
    event_syms = rng.choice(symbols, size=n_events, replace=False).tolist()
    if not event_syms:
        return pd.DataFrame(
            columns=[
                "symbol",
                "surprise_fy0",
                "undertraded_score",
                "continuation_score",
                "continuation_grade_id",
            ]
        )
    rows = [
        {
            "symbol": s,
            "surprise_fy0": round(rng.uniform(0.02, 0.95), 4),
            "undertraded_score": round(rng.uniform(0.15, 0.98), 4),
            "continuation_score": round(rng.uniform(0.10, 0.92), 4),
            "continuation_grade_id": int(rng.choice([0, 1, 2], p=[0.25, 0.45, 0.3])),
        }
        for s in event_syms
    ]
    return pd.DataFrame(rows)


def make_forensics(symbols, date_idx, seed):
    rng = np.random.RandomState(seed + date_idx * 40 + 13)
    rows = []
    for s in symbols:
        f = _clamp(rng.exponential(scale=25) + date_idx * 2, 0, 100)
        rows.append(
            {
                "symbol": s,
                "fragility_score": int(round(f)),
                "fragility_band_id": 0
                if f < 20
                else (1 if f < 40 else (2 if f < 60 else (3 if f < 80 else 4))),
                "fq_score": _clamp(100 - f * 0.8 + rng.randint(-8, 9)),
                "gv_score": _clamp(100 - f * 0.6 + rng.randint(-8, 9)),
                "receivables_risk": _clamp(f * 0.5 + rng.randint(-12, 13)),
                "ocf_ni_risk": _clamp(f * 0.6 + rng.randint(-8, 9)),
                "goodwill_risk": _clamp(f * 0.4 + rng.randint(-10, 11)),
                "pledge_risk": _clamp(f * 0.7 + rng.randint(-12, 13)),
            }
        )
    return pd.DataFrame(rows)


def make_flow_microstructure(symbols, date_idx, seed):
    rng = np.random.RandomState(seed + date_idx * 50 + 19)
    rows = []
    for s in symbols:
        q = _clamp(rng.normal(loc=55, scale=20) - date_idx * 2, 0, 100)
        rows.append(
            {
                "symbol": s,
                "flow_quality_score": int(round(q)),
                "flow_regime_id": 0 if q >= 70 else (1 if q >= 45 else 2),
                "source_quality": _clamp(q + rng.randint(-15, 16)),
                "stability_score": _clamp(q * 0.9 + rng.randint(-8, 9)),
                "structure_health": _clamp(q * 0.85 + rng.randint(-10, 11)),
                "crowding_risk": _clamp(100 - q * 0.7 + rng.randint(-12, 13)),
                "fragility_risk": _clamp(100 - q * 0.6 + rng.randint(-8, 9)),
            }
        )
    return pd.DataFrame(rows)


PLUGIN_GENERATORS = {
    "valuation": make_valuation,
    "regime_lab": make_regime_lab,
    "earnings_gap": make_earnings_gap,
    "forensics": make_forensics,
    "flow_microstructure": make_flow_microstructure,
}


def generate_all(args):
    sym_seed = args.symbol_seed if args.symbol_seed is not None else args.seed
    base_rng = random.Random(sym_seed)
    py_rng = random.Random(args.seed + 999)

    symbols = make_symbols(args.n_stocks, base_rng)
    dates = make_dates(args.n_dates, py_rng, start_year=args.start_year)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(__file__).parent / "mock_ai_gen_output"
    )

    # 打印参数
    print(f"Seed:       {args.seed}")
    print(f"Stocks:     {args.n_stocks} (e.g. {symbols[0]}, {symbols[1]}, ...)")
    print(f"Dates:     {args.n_dates} ({dates[0]} ~ {dates[-1]})")
    print(f"Start Year: {args.start_year}")
    print(f"Output:     {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for di, ds in enumerate(dates):
        ddir = output_dir / ds
        ddir.mkdir(parents=True, exist_ok=True)
        meta = {
            "date": ds,
            "symbol_count": len(symbols),
            "seed": args.seed,
            "start_year": args.start_year,
            "plugins": {},
        }
        for name, fn in PLUGIN_GENERATORS.items():
            if name == "earnings_gap":
                df = fn(symbols, di, args.seed, ratio=args.earnings_ratio)
            else:
                df = fn(symbols, di, args.seed)
            csv_path = ddir / f"{name}.csv"
            df.to_csv(csv_path, index=False, float_format="%.6f")
            meta["plugins"][name] = {"status": "ok", "rows": len(df)}
            print(f"  \u2713 {ds}/{name}.csv ({len(df)} rows)")
        with open(ddir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"\n\u2705 Done: {output_dir}")
    return output_dir, symbols, dates


if __name__ == "__main__":
    generate_all(parse_args())
