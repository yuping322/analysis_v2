"""Commercial 数据读取器 (FactorCache 兼容子集).

目标:让 scripts/cond_ic 的现有脚本几乎无需改动
就能消费 data_cache/ml_data/factors_all/ 下的商业因子。

关键约束:
- 商业数据每天一个 parquet (factors_YYYYMMDD.parquet)
- **跨文件 schema 不稳定**:同一年里有 30+ 个不同列数版本
- 早期 (2024H1) 有 close/open/high/low/volume/amount; 后期只有 price_no_fq 等
- 价格类 fallback 链路: close -> price_no_fq
- 缺列文件静默跳过,不抛 ArrowInvalid

支持:
- get(name, start, end) -> DataFrame[date × symbol]
- get_many(names, start, end) -> dict
- with_returns(names, start, end) -> (dict, DataFrame)
- load_market_panel(start, end) -> dict[col, DataFrame]
- list_available(start, end) -> set[str]   (取 start 所在年第一个文件的列集)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data_cache/ml_data/factors_all"

_COL_DATE = "date"
_COL_SYM = "symbol"

# 市场基础列 (容错:缺则跳过该文件)
_MARKET_BASE = ["close", "open", "high", "low", "volume", "amount", "vwap"]
# 价格 fallback (close -> price_no_fq)
_PRICE_FALLBACKS: dict[str, str] = {
    "close": "price_no_fq",
    "open": "open",
    "high": "high",
    "low": "low",
}


def _list_all_files() -> dict[str, Path]:
    cache: dict[str, Path] = {}
    for year_dir in sorted(DATA.iterdir()):
        if not year_dir.is_dir():
            continue
        if ".bak" in year_dir.name or year_dir.name == "temp":
            continue
        for f in sorted(year_dir.glob("factors_*.parquet")):
            cache[f.stem.replace("factors_", "")] = f
    return cache


_FILE_INDEX: dict[str, Path] | None = None
_SCHEMA_CACHE: dict[str, list[str]] = {}


def _files() -> dict[str, Path]:
    global _FILE_INDEX
    if _FILE_INDEX is None:
        _FILE_INDEX = _list_all_files()
    return _FILE_INDEX


def _parse_date(s: str) -> str:
    if isinstance(s, pd.Timestamp):
        return s.strftime("%Y%m%d")
    return str(s).replace("-", "")[:8]


def _filter_files(start: str, end: str) -> list[tuple[str, Path]]:
    s = _parse_date(start)
    e = _parse_date(end)
    files = _files()
    return [(d, files[d]) for d in sorted(files) if s <= d <= e]


def _file_schema(path: Path) -> list[str]:
    if path.name in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[path.name]
    pf = pq.ParquetFile(path, memory_map=True)
    cols = list(pf.schema_arrow.names)
    _SCHEMA_CACHE[path.name] = cols
    return cols


# === Caches (full panel, 由调用方按日期再切片) ===
_FACTOR_PANELS: dict[str, pd.DataFrame] = {}


def _build_panel(name: str, start: str, end: str) -> pd.DataFrame | None:
    """读取列 name, 拼成 date × symbol 宽表. 跳过缺该列的文件."""
    cache_key = f"{name}"
    if cache_key in _FACTOR_PANELS:
        return _FACTOR_PANELS[cache_key]

    pairs = _filter_files(start, end)
    if not pairs:
        return None
    cols_needed = [_COL_DATE, _COL_SYM, name]
    parts = []
    skipped = 0
    for _d, p in pairs:
        try:
            schema = _file_schema(p)
        except Exception:
            continue
        if name not in schema:
            skipped += 1
            continue
        try:
            df = pd.read_parquet(p, columns=cols_needed, use_threads=False)
        except Exception:
            try:
                df = pd.read_parquet(p)
                if name not in df.columns:
                    continue
                df = df[cols_needed]
            except Exception:
                continue
        if df.empty:
            continue
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index(["date", "symbol"])[name]
        parts.append(df)
    if not parts:
        return None
    combined = pd.concat(parts)
    # 万一有重复 (理论上不应发生, 防御性), 取最后一条
    if not combined.index.is_unique:
        combined = combined[~combined.index.duplicated(keep="last")]
    panel = combined.unstack(level="symbol")
    panel = panel.sort_index()
    _FACTOR_PANELS[cache_key] = panel
    return panel


def get(name: str, start: str, end: str) -> pd.DataFrame | None:
    panel = _build_panel(name, start, end)
    if panel is None:
        return None
    # 用宽表的实际日期范围而不是请求范围 (因为 skip 缺列文件后可能晚于 start)
    return panel


def get_many(names, start: str, end: str) -> dict[str, pd.DataFrame]:
    out = {}
    for n in names:
        p = get(n, start, end)
        if p is not None and not p.empty:
            out[n] = p
    return out


def list_available(start: str = "2024-01-01", end: str = "2026-07-31") -> set[str]:
    """取 start 那天所在的年的第一个文件的 schema 作为代表."""
    s = _parse_date(start)
    rep_year = DATA / s[:4]
    if not rep_year.exists():
        return set()
    files = sorted(rep_year.glob("factors_*.parquet"))
    if not files:
        return set()
    try:
        cols = _file_schema(files[0])
    except Exception:
        return set()
    return {n for n in cols if n not in (_COL_DATE, _COL_SYM)}


def load_market_panel(start: str, end: str) -> dict[str, pd.DataFrame]:
    """读 OHLCV, 容错 (close 缺时尝试 price_no_fq)."""
    out = {}
    for col in _MARKET_BASE:
        panel = get(col, start, end)
        if panel is None and col in _PRICE_FALLBACKS:
            fb = _PRICE_FALLBACKS[col]
            panel = get(fb, start, end)
        if panel is not None:
            out[col] = panel
    return out


def with_returns(names, start: str, end: str, returns_col: str = "future_return_1d"):
    factors = get_many(names, start, end)
    rets = None
    if returns_col:
        rets = get(returns_col, start, end)
    if rets is None:
        close = get("close", start, end)
        if close is None:
            close = get("price_no_fq", start, end)
        if close is not None:
            rets = close.pct_change().shift(-1)
    return factors, rets


def load_meta_panel(table: str, start: str = "2024-01-01", end: str = "2026-07-31"):
    """meta 数据走本地 FactorCache (商业数据里没有 meta 表)."""
    from analysis_v2.core import FactorCache

    return FactorCache().load_meta_panel(table, start=start, end=end)


def info() -> dict:
    files = _files()
    by_year = {}
    for d in files:
        by_year[d[:4]] = by_year.get(d[:4], 0) + 1
    return {
        "n_files": len(files),
        "first_date": min(files) if files else None,
        "last_date": max(files) if files else None,
        "by_year": by_year,
    }


def clear_cache():
    _FACTOR_PANELS.clear()


if __name__ == "__main__":
    info_ = info()
    print(
        f"Files: {info_['n_files']}, Window: {info_['first_date']} ~ {info_['last_date']}"
    )
    print(f"Available (2024 rep): {len(list_available())} cols")
    print()
    print("Smoke: get(close, 2024-01-02 ~ 2026-07-21)")
    panel = get("close", "2024-01-02", "2026-07-21")
    if panel is not None:
        print(f"  shape={panel.shape}, date range={panel.index[0]} ~ {panel.index[-1]}")
        print(
            f"  first row non-na: {panel.iloc[0].notna().sum()}, mean: {panel.iloc[0].mean():.2f}"
        )
    else:
        print("  close 列未找到, 尝试 price_no_fq")
        fb = get("price_no_fq", "2024-01-02", "2026-07-21")
        if fb is not None:
            print(
                f"  price_no_fq shape={fb.shape}, range={fb.index[0]} ~ {fb.index[-1]}"
            )
    print()
    print("Smoke: get(future_return_1d, 2024-01-02 ~ 2024-12-31)")
    fr = get("future_return_1d", "2024-01-02", "2024-12-31")
    if fr is not None:
        print(f"  shape={fr.shape}, range={fr.index[0]} ~ {fr.index[-1]}")
