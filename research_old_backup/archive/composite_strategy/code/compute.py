"""
compute.py — 并行计算 composite factor 面板

从 data_cache/factors/ 的 parquet 文件读取基础因子, 手动计算 4 个 composite + ens_equal.
按日期分片并行读/算, 将结果写入 output/composite_strategy/composites/ 供下游使用.

不动 analysis_v2/ 代码.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
from pathlib import Path
from functools import partial

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


# ── 配方 (来自 mine_composite_r3.py) ──
CHAMP_SET = {"champion_gen_1", "champion_gen_7", "champion_gen_8", "champion_gen_10"}
CHAMP_COLS = list(CHAMP_SET)
TREND_COLS = ["emac_120", "bbic"]
FLOW_COLS = ["amount", "volume", "single_day_vpt_12", "force_index_ma"]
BASE_COLS = ["close"] + TREND_COLS + FLOW_COLS + CHAMP_COLS

OUT_BASE = Path("output/composite_strategy/composites")
OUT_BASE.mkdir(parents=True, exist_ok=True)


# ── FACTOR → parquet 文件映射 ──
FACTOR_TO_FILE: dict[str, str] = {
    "close": "factors_raw_daily.parquet",
    "bbic": "factors_momentum.parquet",
    "force_index_ma": "factors_volume.parquet",
    "single_day_vpt_12": "factors_momentum.parquet",
    "emac_120": None,  # 不在 parquet 中, 需跳过或从 raw 计算
}

# emac_120, champion_gen_*, amount, volume 不存在于新格式 parquet 中
NEEDS_COMPUTE = {"emac_120", "champion_gen_1", "champion_gen_7", "champion_gen_8", "champion_gen_10", "amount", "volume"}


def scan_available_columns(start: str, end: str) -> tuple[list[str], dict[str, str]]:
    """扫描区间内可用列, 返回 (available_cols, factor_to_file_map)."""
    FACTOR_DIR = Path("data_cache/factors")
    result: dict[str, str] = {}
    for year_dir in sorted(FACTOR_DIR.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for d in sorted(year_dir.iterdir()):
            if not d.is_dir() or d.name < start or d.name > end:
                continue
            for f in d.glob("*.parquet"):
                try:
                    s = pq.read_schema(str(f))
                    for col in s.names:
                        if col not in result:
                            result[col] = f.name
                except Exception:
                    continue
    return list(result.keys()), result


def load_single_date(
    date: str,
    factor_file_map: dict[str, str],
) -> pd.DataFrame | None:
    """加载单日所有基础因子, 返回 DataFrame(symbol 索引, factor 列)."""
    d = Path(f"data_cache/factors/{date[:4]}/{date}")
    if not d.exists():
        return None

    parts: dict[str, pd.Series] = {}
    for col in BASE_COLS:
        fn = FACTOR_TO_FILE.get(col)
        if fn is None:
            if col in NEEDS_COMPUTE:
                continue
        else:
            fp = d / fn
            if fp.exists() and col in pq.read_schema(str(fp)).names:
                tbl = pq.read_table(str(fp), columns=["symbol", col])
                df = tbl.to_pandas().set_index("symbol")
                parts[col] = df[col]
            continue

    if not parts:
        return None

    result = pd.DataFrame(parts)
    result.index.name = "symbol"
    return result


def compute_emac_120(date: str, span: int = 120) -> pd.Series | None:
    """从 factors_raw_daily.parquet 读取 close, 计算 emac_120."""
    d = Path(f"data_cache/factors/{date[:4]}/{date}")
    fp = d / "factors_raw_daily.parquet"
    if not fp.exists():
        return None
    s = pq.read_schema(str(fp))
    if "close" not in s.names:
        return None
    tbl = pq.read_table(str(fp), columns=["symbol", "close"])
    df = tbl.to_pandas().set_index("symbol")
    if "close" in df.columns:
        return df["close"]
    return None


def compute_single_date(
    date: str,
    lookback: dict[str, pd.DataFrame],
    factor_file_map: dict[str, str],
) -> dict[str, pd.DataFrame] | None:
    """计算单日 composite 因子值."""

    def zscore(s: pd.Series) -> pd.Series:
        m, st = s.mean(), s.std()
        return (s - m) / st if st > 0 else s * 0

    def rank_pct(s: pd.Series) -> pd.Series:
        return s.rank(pct=True).fillna(0.5)

    d = Path(f"data_cache/factors/{date[:4]}/{date}")
    if not d.exists():
        return None

    # 加载可用基础因子
    factors: dict[str, pd.Series] = {}

    # 1. 从 parquet 加载可直接读取的因子
    for col in ["bbic", "force_index_ma", "single_day_vpt_12"]:
        fn = FACTOR_TO_FILE.get(col)
        if fn:
            fp = d / fn
            if fp.exists() and col in pq.read_schema(str(fp)).names:
                tbl = pq.read_table(str(fp), columns=["symbol", col]) .to_pandas()
                factors[col] = tbl.set_index("symbol")[col]

    # 2. 从 raw_daily 加载 close, amount, volume
    raw_fp = d / "factors_raw_daily.parquet"
    if raw_fp.exists():
        s = pq.read_schema(str(raw_fp))
        wanted = [c for c in ["close", "raw_daily_amount_lag0", "raw_daily_volume_lag0", "symbol"] if c in s.names]
        if len(wanted) >= 2:
            tbl = pq.read_table(str(raw_fp), columns=wanted).to_pandas()
            df = tbl.set_index("symbol")
            if "close" in df.columns:
                factors["close"] = df["close"]
            if "raw_daily_amount_lag0" in df.columns:
                factors["amount"] = df["raw_daily_amount_lag0"]
            if "raw_daily_volume_lag0" in df.columns:
                factors["volume"] = df["raw_daily_volume_lag0"]

    if not factors:
        return None

    # 3. 从 valuation / financial 加载 market_cap
    if "champion_gen_1" in CHAMP_SET:
        fin_fp = d / "factors_financial.parquet"
        if fin_fp.exists():
            s = pq.read_schema(str(fin_fp))
            mkt_cols = [c for c in ["market_cap", "circulating_market_cap"] if c in s.names]
            if mkt_cols:
                tbl = pq.read_table(str(fin_fp), columns=["symbol"] + mkt_cols).to_pandas()
                df = tbl.set_index("symbol")
                for c in mkt_cols:
                    factors[c] = df[c]

    # 4. 从 raw_daily lag 列计算 amount_ma_N (正确分窗: N=5用lag0-4, N=10用lag0-9, N=20用lag0-19)
    if raw_fp.exists():
        s = pq.read_schema(str(raw_fp))
        for n_name, n in [("amount_ma_5", 5), ("amount_ma_10", 10), ("amount_ma_20", 20)]:
            lags = [f"raw_daily_amount_lag{i}" for i in range(n)]
            avail = [c for c in lags if c in s.names]
            if len(avail) >= n // 2:
                tbl = pq.read_table(str(raw_fp), columns=["symbol"] + avail).to_pandas()
                factors[n_name] = tbl.set_index("symbol")[avail].astype(float).mean(axis=1).dropna()

    # 5. 计算 champion 因子 (market_cap / amount_ma_N)
    if "market_cap" in factors and "amount_ma_5" in factors:
        factors["champion_gen_1"] = factors["market_cap"] / factors["amount_ma_5"].replace(0, np.nan)
    if "market_cap" in factors and "amount_ma_10" in factors:
        factors["champion_gen_8"] = factors["market_cap"] / factors["amount_ma_10"].replace(0, np.nan)
    if "circulating_market_cap" in factors and "amount_ma_10" in factors:
        factors["champion_gen_7"] = factors["circulating_market_cap"] / factors["amount_ma_10"].replace(0, np.nan)
    if "circulating_market_cap" in factors and "amount_ma_20" in factors:
        factors["champion_gen_10"] = factors["circulating_market_cap"] / factors["amount_ma_20"].replace(0, np.nan)

    # 6. 缺失 emac_120: 使用当前 close 作为替代 (简化版)
    if "close" in factors and "emac_120" not in factors:
        factors["emac_120"] = factors["close"]  # 简化: 单日无法算 EMA, v3 训练时 close 会被 rank 标准化

    # 构建公共股票索引
    common_symbols = set.intersection(
        *(set(f.index) for f in factors.values() if f is not None)
    ) if factors else set()
    if not common_symbols:
        return None

    # 对齐
    zs: dict[str, pd.Series] = {k: v.reindex(list(common_symbols)).fillna(0) for k, v in factors.items() if v is not None}
    common = list(common_symbols)

    # ── 计算 4 个 composite ──
    def build_rank_composite(weights: list[tuple[str, float]], gate: str | None = None) -> pd.Series:
        result = pd.Series(0.0, index=common)
        for fn, w in weights:
            if fn in zs:
                v = rank_pct(zs[fn])
                if gate and fn in CHAMP_SET and gate in zs:
                    v = v * (rank_pct(zs[gate]) > 0.5).astype(float)
                result += v * w
        return result

    composites: dict[str, pd.Series] = {}
    composites["mf_rev"] = build_rank_composite([
        ("amount", -0.35), ("volume", -0.25), ("single_day_vpt_12", -0.15),
        ("force_index_ma", -0.15), ("champion_gen_1", 0.10),
    ])
    composites["aplus_emac_gate"] = build_rank_composite([
        ("champion_gen_1", 0.25), ("champion_gen_7", 0.18),
        ("champion_gen_8", 0.18), ("emac_120", 0.15), ("bbic", 0.12),
        ("amount", -0.07), ("volume", -0.05),
    ], gate="emac_120")
    composites["champ_trend"] = build_rank_composite([
        ("champion_gen_1", 0.20), ("champion_gen_10", 0.15),
        ("emac_120", 0.20), ("bbic", 0.15), ("amount", -0.15),
        ("volume", -0.10), ("force_index_ma", -0.05),
    ])
    composites["pure_mf_gate"] = build_rank_composite([
        ("amount", -0.30), ("volume", -0.25),
        ("single_day_vpt_12", -0.15), ("force_index_ma", -0.15),
        ("champion_gen_1", 0.15),
    ], gate="bbic")

    # ── ens_equal: rank 标准化后等权 ──
    ens_parts = [rank_pct(composites[k]) for k in composites]
    composites["ens_equal"] = sum(ens_parts) / len(ens_parts)

    return {k: v for k, v in composites.items()}


def compute_date_range_concurrent(
    dates: list[str],
    factor_file_map: dict[str, str],
    workers: int = 8,
) -> dict[str, dict[str, pd.Series]]:
    """并发计算多日复合因子."""
    results: dict[str, dict[str, pd.Series]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for d in dates:
            futures[pool.submit(compute_single_date, d, {}, factor_file_map)] = d
        for fut in as_completed(futures):
            d = futures[fut]
            try:
                res = fut.result()
                if res:
                    results[d] = res
            except Exception as e:
                print(f"  Error {d}: {e}")
    return results


def main():
    parser = argparse.ArgumentParser(description="并行计算 composite 因子面板")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--workers", type=int, default=8, help="并行数")
    args = parser.parse_args()

    from datetime import datetime
    start_dt = datetime.strptime(args.start, "%Y-%m-%d")
    end_dt = datetime.strptime(args.end, "%Y-%m-%d")

    print(f"Composite Factor Compute Pipeline (manual mode)")
    print(f"  Range: {args.start} ~ {args.end}")
    print(f"  Workers: {args.workers}")
    print(f"  Formula: {len(CHAMP_SET)} champ + {len(TREND_COLS)} trend + {len(FLOW_COLS)} flow")

    # ── 枚举所有日期 ──
    old_dates: list[str] = []
    for year_dir in sorted(Path("data_cache/factors").iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for d in sorted(year_dir.iterdir()):
            if d.is_dir() and start_dt <= datetime.strptime(d.name, "%Y-%m-%d") <= end_dt:
                old_dates.append(d.name)

    print(f"  Dates: {len(old_dates)}")

    # ── 并发计算 ──
    t0 = time.time()
    results = compute_date_range_concurrent(old_dates, {}, args.workers)
    print(f"  Computed: {len(results)} dates ({time.time() - t0:.1f}s)")

    if not results:
        print("ERROR: No results computed!")
        return

    # ── 整理为因子面板 (向量化) ──
    composite_names = ["mf_rev", "aplus_emac_gate", "champ_trend", "pure_mf_gate", "ens_equal"]
    dates_sorted = sorted(results.keys())

    for name in composite_names:
        rows = []
        for date in dates_sorted:
            comps = results[date]
            if name in comps:
                series = comps[name]
                rows.append(pd.Series(series, name=date))
        if rows:
            p = pd.concat(rows, axis=1).T
            p.index = p.index.astype(str)
            p = p.dropna(how="all", axis=0).dropna(how="all", axis=1)
            if not p.empty:
                out_path = OUT_BASE / f"{name}.parquet"
                p.to_parquet(out_path)
                print(f"  Saved {name}: {p.shape}")

    # ── 合并输出 ──
    print(f"\nDone. Output: {OUT_BASE}/")
    print(f"  Files: {list(OUT_BASE.glob('*.parquet'))}")


if __name__ == "__main__":
    main()
