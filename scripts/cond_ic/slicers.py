"""S2: Slicers - 维度切片器，把市场按某个维度切成不同的子集.

设计：每个切片器输出 dict[slice_label] -> DataFrame(date × symbol bool mask)
表示每只股票在该切片中是否属于（mask=True）或（mask=False）

第一批 8 个核心维度：
1. 市值桶（market_cap 5 分位）
2. 行业（industry_l1）
3. 波动率桶（60d realized vol 5 分位）
4. 换手率桶（30d 平均换手率 5 分位）
5. 估值桩（pb_ratio 5 分位）
6. 价格区间（[0,5)/[5,10)/[10,30)/[30,100)/[100,∞)）
7. 上市时长（<2y / 2-5y / 5-10y / >10y）
8. 指数归属（HS300/ZZ500/ZZ1000/None）  -- 简化版用市值代理

所有切片器都从 FactorCache 取数据，可独立调用：

    from scripts.cond_ic.slicers import build_all_slicers
    slicers = build_all_slicers(start="2026-01-01", end="2026-07-31")
    cap_masks = slicers["market_cap_q5"].slice_panel()
    # -> {"Q1": DataFrame[date × symbol bool], "Q2": ..., ...}
"""
from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis_v2.core import FactorCache


# ---------------- Slicer ABC ----------------

class Slicer(ABC):
    name: str = ""
    description: str = ""

    @abstractmethod
    def slice_panel(self) -> dict[str, pd.DataFrame]:
        """返回 {slice_label: bool DataFrame(date × symbol)}"""


# ---------------- Quantile Slicer ----------------

class QuantileSlicer(Slicer):
    """通用分位切片器。"""

    def __init__(
        self,
        panel: pd.DataFrame,  # date × symbol 数值面板
        n_quantiles: int = 5,
        name: str = "",
        min_stocks_per_slice: int = 50,
        n_q: int = None,  # backward compat alias
    ):
        self.panel = panel
        self.n_q = n_q or n_quantiles
        self.name = name
        self.min_stocks = min_stocks_per_slice

    def slice_panel(self) -> dict[str, pd.DataFrame]:
        panel = self.panel
        n_q = self.n_q
        if panel.empty:
            return {f"Q{q+1}": pd.DataFrame() for q in range(n_q)}
        out: dict[str, pd.DataFrame] = {}
        # 每天 5 分位，先构建 mask DataFrame
        for q in range(n_q):
            out[f"Q{q+1}"] = pd.DataFrame(False, index=panel.index, columns=panel.columns)
        for dt in panel.index:
            row = panel.loc[dt]
            valid = row.notna()
            n_valid = int(valid.sum())
            if n_valid < self.min_stocks:
                continue
            try:
                ranks = row.rank(method="first")
                ranks_valid = ranks[valid]
                qs = pd.qcut(ranks_valid, n_q, labels=False, duplicates="drop")
                if qs is None or len(qs) == 0:
                    continue
                actual_n = qs.max() + 1
                for q in range(int(actual_n)):
                    syms_in_q = qs[qs == q].index
                    out[f"Q{q+1}"].loc[dt, syms_in_q] = True
            except Exception:
                continue
        return out


# ---------------- Threshold Slicer ----------------

class ThresholdSlicer(Slicer):
    """按阈值切片（如价格区间 [0,5), [5,10)...）。"""

    def __init__(
        self,
        panel: pd.DataFrame,
        bins: list[tuple[float, float, str]],  # [(low, high_exclusive, label), ...]
        name: str = "",
    ):
        self.panel = panel
        self.bins = bins
        self.name = name

    def slice_panel(self) -> dict[str, pd.DataFrame]:
        out = {}
        for low, high, label in self.bins:
            mask = (self.panel >= low) & (self.panel < high)
            out[label] = mask
        return out


# ---------------- Categorical Slicer ----------------

class CategoricalSlicer(Slicer):
    """按类别切片（如行业）。"""

    def __init__(
        self,
        symbol_map: pd.Series,  # symbol -> category label
        name: str = "",
        min_symbols_per_cat: int = 30,
    ):
        self.symbol_map = symbol_map
        self.name = name
        self.min_symbols = min_symbols_per_cat

    def slice_panel(self, reference_panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """reference_panel 提供日期 × 股票范围。"""
        cats = self.symbol_map.value_counts()
        valid_cats = cats[cats >= self.min_symbols].index
        out = {}
        for cat in valid_cats:
            symbols_in_cat = self.symbol_map[self.symbol_map == cat].index
            symbols_in_cat = symbols_in_cat.intersection(reference_panel.columns)
            if len(symbols_in_cat) < self.min_symbols:
                continue
            mask = pd.DataFrame(False, index=reference_panel.index,
                                columns=reference_panel.columns)
            mask[symbols_in_cat] = True
            out[str(cat)] = mask
        return out


# ---------------- Builders ----------------

def _safe_squeeze_load(cache: FactorCache, table: str, start: str, end: str) -> dict[str, pd.DataFrame] | pd.DataFrame:
    panel = cache.load_meta_panel(table, start=start, end=end)
    return panel


def build_market_cap_slicer(
    cache: FactorCache, start: str, end: str, n_q: int = 5,
) -> QuantileSlicer:
    """市值桶（流通市值）。"""
    val = cache.load_meta_panel("stock_valuation", start=start, end=end)
    if not val or not isinstance(val, dict):
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name="market_cap_q5")
    rows = []
    for dt_, sub in val.items():
        sub_dedup = sub.drop_duplicates(subset="symbol", keep="last")
        if "circulating_market_cap" in sub_dedup.columns:
            row = sub_dedup.set_index("symbol")["circulating_market_cap"]
            row.name = pd.to_datetime(dt_)
            rows.append(row)
        elif "market_cap" in sub_dedup.columns:
            row = sub_dedup.set_index("symbol")["market_cap"]
            row.name = pd.to_datetime(dt_)
            rows.append(row)
    if not rows:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name="market_cap_q5")
    df = pd.DataFrame(rows)
    if df.empty:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name="market_cap_q5")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = df.columns.str.lower()
    return QuantileSlicer(df, n_q=n_q, name="market_cap_q5")


def build_industry_slicer(
    cache: FactorCache, n_syms_min: int = 30,
) -> CategoricalSlicer | None:
    """直接从 meta/industry parquet 读取最新完整快照（cache 接口只读出 1 行）。"""
    base = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/meta/industry")
    if not base.exists():
        return None
    candidates = sorted(base.glob("fetch_date=*/data.parquet"),
                        key=lambda p: p.parent.name)
    # 取最近含 1000 行以上的快照
    for cand in reversed(candidates):
        try:
            df = pd.read_parquet(cand)
            if len(df) > 1000 and "industry_l1" in df.columns:
                df["symbol"] = df["symbol"].str.lower()
                df = df.drop_duplicates(subset="symbol")
                s = df.set_index("symbol")["industry_l1"]
                return CategoricalSlicer(s, name="industry_l1",
                                          min_symbols_per_cat=n_syms_min)
        except Exception:
            continue
    return None


def build_volatility_slicer(
    cache: FactorCache, start: str, end: str, window: int = 60, n_q: int = 5,
) -> QuantileSlicer:
    """60d realized vol。返回 date × symbol。"""
    ohlcv = cache.load_market_panel(start=start, end=end)
    close = ohlcv["close"]
    ret = np.log(close / close.shift(1))
    vol = ret.rolling(window).std() * np.sqrt(252)  # 年化
    return QuantileSlicer(vol, n_q=n_q, name=f"vol_{window}d_q{n_q}")


def build_turnover_slicer(
    cache: FactorCache, start: str, end: str, window: int = 30, n_q: int = 5,
) -> QuantileSlicer:
    """30d 平均换手率，从 stock_daily.turnover_rate 取。"""
    sd = cache.load_meta_panel("stock_daily", start=start, end=end)
    if not sd or not isinstance(sd, dict):
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"turn_{window}d_q{n_q}")
    rows = []
    for dt_, sub in sd.items():
        if "turnover_rate" in sub.columns:
            sub_dedup = sub.drop_duplicates(subset="symbol", keep="last")
            row = sub_dedup.set_index("symbol")["turnover_rate"]
            row.name = pd.to_datetime(dt_)
            rows.append(row)
    if not rows:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"turn_{window}d_q{n_q}")
    df = pd.DataFrame(rows)
    if df.empty:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"turn_{window}d_q{n_q}")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = df.columns.str.lower()
    turn_ma = df.rolling(window).mean()
    return QuantileSlicer(turn_ma, n_q=n_q, name=f"turn_{window}d_q{n_q}")


def build_pb_slicer(
    cache: FactorCache, start: str, end: str, n_q: int = 5,
) -> QuantileSlicer:
    """PB 5 分位（剔除负 PB）。"""
    return _build_valuation_quantile_slicer(
        cache, start, end, col="pb_ratio", n_q=n_q, name="pb_q5", drop_negative=True,
    )


def _build_valuation_quantile_slicer(
    cache: FactorCache, start: str, end: str,
    col: str, name: str, n_q: int = 5, drop_negative: bool = False,
) -> QuantileSlicer:
    """通用估值分位切片器，复用 stock_valuation 表。"""
    val = cache.load_meta_panel("stock_valuation", start=start, end=end)
    if not val or not isinstance(val, dict):
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=name)
    rows = []
    for dt_, sub in val.items():
        if col not in sub.columns:
            continue
        sub_dedup = sub.drop_duplicates(subset="symbol", keep="last")
        row = sub_dedup.set_index("symbol")[col]
        row.name = pd.to_datetime(dt_)
        rows.append(row)
    if not rows:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=name)
    df = pd.DataFrame(rows)
    if df.empty:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=name)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = df.columns.str.lower()
    if drop_negative:
        df = df.where(df > 0)
    return QuantileSlicer(df, n_q=n_q, name=name)


def build_pe_slicer(cache, start, end, n_q=5):
    return _build_valuation_quantile_slicer(cache, start, end, "pe_ratio", "pe_q5", n_q, drop_negative=True)


def build_ps_slicer(cache, start, end, n_q=5):
    return _build_valuation_quantile_slicer(cache, start, end, "ps_ratio", "ps_q5", n_q, drop_negative=True)


def build_pcf_slicer(cache, start, end, n_q=5):
    return _build_valuation_quantile_slicer(cache, start, end, "pcf_ratio", "pcf_q5", n_q, drop_negative=True)


def build_peg_slicer(cache, start, end, n_q=5):
    return _build_valuation_quantile_slicer(cache, start, end, "peg_ratio", "peg_q5", n_q)


def build_dv_ttm_slicer(cache, start, end, n_q=5):
    return _build_valuation_quantile_slicer(cache, start, end, "dv_ttm", "dv_ttm_q5", n_q)


def build_amount_slicer(
    cache: FactorCache, start: str, end: str, window: int = 30, n_q: int = 5,
) -> QuantileSlicer:
    """近 30 日成交额均值分位。"""
    sd = cache.load_meta_panel("stock_daily", start=start, end=end)
    if not sd or not isinstance(sd, dict):
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"amount_{window}d_q{n_q}")
    rows = []
    for dt_, sub in sd.items():
        if "amount" in sub.columns:
            sub_dedup = sub.drop_duplicates(subset="symbol", keep="last")
            row = sub_dedup.set_index("symbol")["amount"]
            row.name = pd.to_datetime(dt_)
            rows.append(row)
    if not rows:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"amount_{window}d_q{n_q}")
    df = pd.DataFrame(rows)
    if df.empty:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"amount_{window}d_q{n_q}")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = df.columns.str.lower()
    df = df.rolling(window).mean()
    return QuantileSlicer(df, n_q=n_q, name=f"amount_{window}d_q{n_q}")


def build_amplitude_slicer(
    cache: FactorCache, start: str, end: str, window: int = 20, n_q: int = 5,
) -> QuantileSlicer:
    """近 20 日振幅均值分位。"""
    sd = cache.load_meta_panel("stock_daily", start=start, end=end)
    if not sd or not isinstance(sd, dict):
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"amp_{window}d_q{n_q}")
    rows = []
    for dt_, sub in sd.items():
        if "amplitude" in sub.columns:
            sub_dedup = sub.drop_duplicates(subset="symbol", keep="last")
            row = sub_dedup.set_index("symbol")["amplitude"]
            row.name = pd.to_datetime(dt_)
            rows.append(row)
    if not rows:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"amp_{window}d_q{n_q}")
    df = pd.DataFrame(rows)
    if df.empty:
        return QuantileSlicer(pd.DataFrame(), n_q=n_q, name=f"amp_{window}d_q{n_q}")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = df.columns.str.lower()
    df = df.rolling(window).mean()
    return QuantileSlicer(df, n_q=n_q, name=f"amp_{window}d_q{n_q}")


def build_price_slicer(
    cache: FactorCache, start: str, end: str,
) -> ThresholdSlicer:
    """价格区间。"""
    ohlcv = cache.load_market_panel(start=start, end=end)
    close = ohlcv["close"]
    bins = [
        (0, 5, "p_<5"),
        (5, 10, "p_5_10"),
        (10, 30, "p_10_30"),
        (30, 100, "p_30_100"),
        (100, np.inf, "p_>100"),
    ]
    return ThresholdSlicer(close, bins=bins, name="price_band")


def build_index_membership_slicer(
    cache: FactorCache, start: str, end: str,
) -> QuantileSlicer:
    """指数归属（HS300/ZZ500/ZZ1000/None）代理：市值排序后切 4 段。"""
    val = cache.load_meta_panel("stock_valuation", start=start, end=end)
    if not val or not isinstance(val, dict):
        return QuantileSlicer(pd.DataFrame(), n_q=4, name="cap_q4")
    rows = []
    for dt_, sub in val.items():
        sub_dedup = sub.drop_duplicates(subset="symbol", keep="last")
        if "circulating_market_cap" in sub_dedup.columns:
            row = sub_dedup.set_index("symbol")["circulating_market_cap"]
            row.name = pd.to_datetime(dt_)
            rows.append(row)
        elif "market_cap" in sub_dedup.columns:
            row = sub_dedup.set_index("symbol")["market_cap"]
            row.name = pd.to_datetime(dt_)
            rows.append(row)
    if not rows:
        return QuantileSlicer(pd.DataFrame(), n_q=4, name="cap_q4")
    df = pd.DataFrame(rows)
    if df.empty:
        return QuantileSlicer(pd.DataFrame(), n_q=4, name="cap_q4")
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df.columns = df.columns.str.lower()
    return QuantileSlicer(df, n_q=4, name="cap_q4")


def build_listing_age_slicer(
    cache: FactorCache, start: str, end: str,
) -> ThresholdSlicer | None:
    """上市时长 4 桶，直接从 meta/stock_info parquet 读最新完整快照。"""
    base = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/meta/stock_info")
    if not base.exists():
        return None
    candidates = sorted(base.glob("fetch_date=*/data.parquet"),
                        key=lambda p: p.parent.name)
    info_df = None
    for cand in reversed(candidates):
        try:
            df = pd.read_parquet(cand)
            if len(df) > 1000 and "list_date" in df.columns:
                info_df = df
                break
        except Exception:
            continue
    if info_df is None:
        return None
    info_df = info_df.drop_duplicates(subset="symbol").copy()
    info_df["symbol"] = info_df["symbol"].str.lower()
    # stock_info 里的 symbol 是 '000001' 不带 '.sz'，需要根据规则补 suffix
    def _add_suffix(sym: str) -> str:
        if sym.startswith("6"):
            return sym + ".sh"
        if sym.startswith(("0", "3")):
            return sym + ".sz"
        if sym.startswith(("8", "4")):
            return sym + ".bj"
        return sym
    # 已带 .xx 后缀的不动
    needs_fix = ~info_df["symbol"].str.contains(r"\.", regex=True)
    if needs_fix.any():
        info_df.loc[needs_fix, "symbol"] = info_df.loc[needs_fix, "symbol"].apply(_add_suffix)
    info_df["list_date"] = pd.to_datetime(info_df["list_date"])
    ref_date = pd.to_datetime(end)
    info_df["years"] = (ref_date - info_df["list_date"]).dt.days / 365.25
    
    ohlcv = cache.load_market_panel(start=start, end=end)
    close = ohlcv["close"]
    ymap = info_df.set_index("symbol")["years"]
    final_masks: dict[str, pd.DataFrame] = {}
    for label, lo, hi in [("<2y", 0, 2), ("2-5y", 2, 5), ("5-10y", 5, 10), (">10y", 10, np.inf)]:
        syms = ymap[(ymap >= lo) & (ymap < hi)].index
        syms = syms.intersection(close.columns)
        mask = pd.DataFrame(False, index=close.index, columns=close.columns)
        mask.loc[:, syms] = True
        final_masks[label] = mask

    class _ListingAgeSlicer(Slicer):
        name = "listing_age"
        def __init__(self_, _masks):
            self_._masks = _masks
        def slice_panel(self_):
            return self_._masks

    return _ListingAgeSlicer(_masks=final_masks)


def build_all_slicers(start: str, end: str, n_q: int = 5) -> dict[str, Any]:
    """一键构造所有切片器（第一批 8 个维度）。"""
    cache = FactorCache()
    slicers: dict[str, Any] = {}
    
    print(f"building slicers for {start} ~ {end}...")
    
    # 1. 市值桶
    print("  - market_cap_q5")
    slicers["market_cap_q5"] = build_market_cap_slicer(cache, start, end, n_q=n_q)
    
    # 2. 行业（需要 reference panel，延迟评估）
    print("  - industry_l1")
    slicers["industry_l1"] = build_industry_slicer(cache)
    
    # 3. 波动率桶
    print("  - vol_60d_q5")
    slicers["vol_60d_q5"] = build_volatility_slicer(cache, start, end, window=60, n_q=n_q)
    
    # 4. 换手率桶
    print("  - turn_30d_q5")
    slicers["turn_30d_q5"] = build_turnover_slicer(cache, start, end, window=30, n_q=n_q)
    
    # 5. 估值桩
    print("  - pb_q5")
    slicers["pb_q5"] = build_pb_slicer(cache, start, end, n_q=n_q)

    # 5b-5f. 估值扩展维度
    print("  - pe_q5 / ps_q5 / pcf_q5 / peg_q5 / dv_ttm_q5")
    slicers["pe_q5"] = build_pe_slicer(cache, start, end, n_q=n_q)
    slicers["ps_q5"] = build_ps_slicer(cache, start, end, n_q=n_q)
    slicers["pcf_q5"] = build_pcf_slicer(cache, start, end, n_q=n_q)
    slicers["peg_q5"] = build_peg_slicer(cache, start, end, n_q=n_q)
    slicers["dv_ttm_q5"] = build_dv_ttm_slicer(cache, start, end, n_q=n_q)

    # 5g. 量价扩展
    print("  - amount_30d_q5 / amp_20d_q5")
    slicers["amount_30d_q5"] = build_amount_slicer(cache, start, end, window=30, n_q=n_q)
    slicers["amp_20d_q5"] = build_amplitude_slicer(cache, start, end, window=20, n_q=n_q)

    # 6. 价格区间
    print("  - price_band")
    slicers["price_band"] = build_price_slicer(cache, start, end)
    
    # 7. 上市时长
    print("  - listing_age")
    slicers["listing_age"] = build_listing_age_slicer(cache, start, end)
    
    # 8. 指数代理（用市值 4 分位）
    print("  - cap_q4 (index proxy)")
    slicers["cap_q4"] = build_index_membership_slicer(cache, start, end)
    
    print(f"built {len(slicers)} slicers")
    return slicers


# ---------------- Self-test ----------------

def main():
    start, end = "2026-01-01", "2026-07-31"
    slicers = build_all_slicers(start, end)
    
    print("\n=== Self-test ===")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(start=start, end=end)
    close = ohlcv["close"]
    
    for name, s in slicers.items():
        if s is None:
            print(f"  {name}: None")
            continue
        try:
            if isinstance(s, CategoricalSlicer):
                masks = s.slice_panel(reference_panel=close)
            else:
                masks = s.slice_panel()
            if not masks:
                print(f"  {name}: empty masks")
                continue
            print(f"  {name}: slices = {len(masks)}")
            # 看第一个切片的统计
            k = list(masks.keys())[0]
            mask = masks[k]
            n_stocks = int(mask.sum(axis=1).mean()) if hasattr(mask, 'sum') else 0
            n_dates = mask.shape[0] if hasattr(mask, 'shape') else 0
            print(f"    '{k}' → shape={getattr(mask,'shape',None)}  stocks/day={n_stocks}")
        except Exception as e:
            print(f"  {name} ERR: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
