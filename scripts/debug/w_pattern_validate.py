#!/usr/bin/env python3
"""W底反转事件研究 — 横盘后波动率扩张 + 两浪反转 + 突破 入场信号验证

策略定义（5 个组件）：
    ① 横盘很久          range_pct(60d) < range_pct
    ② 波动率放大        volatility(5d) / volatility(60d) > vol_ratio
    ③ 一浪反弹          wave1_high / wave1_low - 1 >= wave1_rebound_min
    ④ 二浪不破前低      wave2_low >= wave1_low * (1 - wave2_low_tolerance)
    ⑤ 入场触发          close > wave1_high * (1 + entry_buffer)

子命令:
    run           跑一组配置,输出 trades / metrics / report
    ab-entry      入场模式 A/B/C (breakout / wave2_confirm / pullback)
    ab-exit       出场模式 A/B/C (fixed / atr_stop / wave2_stop)
    sweep         阈值网格扫描 (~150 组)
    debug-symbol  单股票逐信号输出 (用于目测检测逻辑)

输出 (按 AGENTS.md 写到临时层):
    data_cache/temp/reports/w_pattern/<run_id>/
        trades.parquet
        metrics.json
        per_year.csv
        per_industry.csv
        report.md
        config.json

数据源说明:
    * baostock 不支持 000906 (CSI800), 用 HS300+CSI500 并集替代
    * baostock 不支持 get_daily_basic, 所以不做市值分桶 (仅年/行业)
    * 行业分类用 get_industry_classification(..., "sw_l1")
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def _data_api() -> dict[str, Any]:
    """默认走本地 StorageDataSource (纯 parquet 读, 无网络依赖)。

    设环境变量 W_PATTERN_REMOTE=1 切换到默认 lazy DS (按 core.config 的
    DEFAULT_DATA_SOURCE 走, 通常需要网络/凭证)。

    注意: 必须在注入 StorageDataSource 之后再取方法, 否则 import 时
    __getattr__ 会拿到默认 DS 的方法 (绑死到旧实例), 后续 set_data_source
    不会影响已取的 bound method.
    """
    import os

    from analysis_v2.core.config import TEMP_REPORTS_DIR
    from analysis_v2.data import DataSourceContext

    if not os.environ.get("W_PATTERN_REMOTE"):
        from analysis_v2.data.storage import StorageDataSource

        DataSourceContext.set_data_source(StorageDataSource())

    ds = DataSourceContext.get_data_source()
    return {
        "stock": ds.get_stock_daily,
        "index": ds.get_index_daily,
        "components": ds.get_index_components,
        "industry": ds.get_industry_classification,
        "reports_dir": TEMP_REPORTS_DIR,
    }


# ============================================================================
# 1. 参数
# ============================================================================

@dataclass
class WPatternParams:
    """W底检测全部阈值。"""

    consolidation_window: int = 60
    range_pct: float = 0.15
    vol_short: int = 5
    vol_long: int = 60
    vol_ratio: float = 1.5
    swing_lookback: int = 10
    wave1_rebound_min: float = 0.05
    wave2_low_tolerance: float = 0.005
    wave2_to_entry_max: int = 30
    entry_mode: str = "breakout"  # breakout | wave2_confirm | pullback
    entry_buffer: float = 0.0
    exit_mode: str = "fixed"  # fixed | atr_stop | wave2_stop | ath_trail
    hold_days: list[int] = field(default_factory=lambda: [5, 10, 20, 60])
    atr_mult: float = 2.0
    wave2_stop_tol: float = 0.01
    max_hold: int = 60
    # 多浪模式
    max_waves: int = 2          # N浪: 2=标准W, 3=三浪, 4/5=多浪
    # 横盘突破模式 (不依赖 vol_expand)
    no_vol_expand: bool = False  # True = 纯横盘+1浪+突破, 不需要波动率扩张
    # 辅助过滤器
    min_efficiency_ratio: float = 0.0  # >0 时要求 efficiency_ratio(20d) >= 此值
    min_entry_volume_ratio: float = 0.0  # >0 时 入场日vol/ma_vol >= 此值
    max_distance_to_high_60: float = 1.0  # <1.0 时 距60d高点不超过此比例
    # ATH追踪出场
    ath_retreat_atr: float = 0.0  # >0 时启用 ATH回落ATR追踪止损
    # 动态vol阈值 (按个股历史百分位数)
    dynamic_vol_quantile: float = 0.0  # >0 时替代 vol_ratio, 取个股历史分位数
    # ===== v2 filters =====
    min_listing_days: int = 0
    skip_limit_up: bool = False
    index_code: str = ""
    index_days: int = 10
    index_ret_min: float = -0.10
    show_industry: bool = False


    def short_label(self) -> str:
        prefix = "n" if self.no_vol_expand else "w"
        dv = f"dv{self.dynamic_vol_quantile:.1f}" if self.dynamic_vol_quantile > 0 else f"v{self.vol_ratio:.1f}"
        return (
            f"cw{self.consolidation_window}-r{self.range_pct:.2f}-"
            f"{dv}-rb{self.wave1_rebound_min:.2f}-"
            f"lt{self.wave2_low_tolerance:.3f}-"
            f"m{self.max_waves}-"
            f"e{self.entry_mode}-x{self.exit_mode}"
            + (f"-ld{self.min_listing_days}" if self.min_listing_days else "")
            + ("-nl" if self.skip_limit_up else "")
            + (f"-ix{self.index_ret_min:.0f}" if self.index_code else "")
        )


DEFAULT_PARAMS = WPatternParams()


# ============================================================================
# 2. 池 & 数据
# ============================================================================

POOL_MAP = {
    "hs300": "000300.SH",
    "csi500": "000905.SH",
    "zz500": "000905.SH",
    "zz800": "000906.SH",  # 不被 baostock 支持,下方 fallback
    "csi800": "000906.SH",
    "sz50": "000016.SH",
}


def resolve_pool(pool: str, date: str) -> list[str]:
    """根据池名取成分股。CSI800 = HS300 ∪ CSI500 (baostock 无 000906)。"""
    api = _data_api()
    p = pool.lower()
    if p in ("zz800", "csi800") or p == "000906.sh":
        a = set(api["components"]("000300.SH", date))
        b = set(api["components"]("000905.SH", date))
        return sorted(a | b)
    if p in ("hs300", "000300.sh"):
        return api["components"]("000300.SH", date)
    if p in ("csi500", "zz500", "000905.sh"):
        return api["components"]("000905.SH", date)
    if p in ("sz50", "000016.sh"):
        return api["components"]("000016.SH", date)
    return [pool.upper()]


def fetch_one(sym: str, start: str, end: str, adjust: str = "qfq") -> pd.DataFrame:
    # 本地缓存复权副本不一致: 一些股只有 adjust=none 副本, 一些只有 qfq
    # 尝试所有副本, 取行数最多的 (覆盖时间区间最完整)
    api = _data_api()
    best = pd.DataFrame()
    for adj in (adjust, "none", "qfq", "hfq"):
        if not adj:
            continue
        df = api["stock"](sym, start_date=start, end_date=end, adjust=adj)
        if len(df) > len(best):
            best = df
    return best


def fetch_industry(symbols: list[str]) -> dict[str, str]:
    """申万一级行业。失败/缺失时返回空 dict。"""
    try:
        api = _data_api()
        df = api["industry"](symbols, level="sw_l1")
    except Exception as e:  # noqa: BLE001
        print(f"  ! industry fetch failed: {e}", file=sys.stderr)
        return {}
    if df is None or df.empty:
        return {}
    code_col = "code" if "code" in df.columns else df.columns[0]
    name_col = None
    for cand in ("industry_l1", "industryName", "industry_name", "industry"):
        if cand in df.columns:
            name_col = cand
            break
    if name_col is None:
        return {}
    out: dict[str, str] = {}
    for _, row in df.iterrows():
        code = str(row[code_col])
        if "." not in code and len(code) == 6:
            code = code + ".SZ" if code.startswith(("0", "3")) else code + ".SH"
        out[code] = str(row[name_col])
    return out


# ============================================================================
# 3. W底检测 (单只股票)
# ============================================================================

def detect_w_pattern(df: pd.DataFrame, p: WPatternParams) -> pd.DataFrame:
    """通用 N 浪底部反转检测。

    支持:
        N浪      — max_waves=2: 标准 W底, =3: 三浪, =4/5: 多浪
        横盘突破 — no_vol_expand=True: 仅横盘+1浪+突破, 不依赖 vol 扩张
        静态阈值 — vol_ratio
        动态阈值 — dynamic_vol_quantile >0 时取代 vol_ratio

    返回列: date, close, wave_low_i, wave_high_i, wave_n_rebound,
            days_since_last_low, vol_ratio, range_pct
    """
    required = {"open", "high", "low", "close"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()
    df = df.sort_index()
    high, low, close = df["high"], df["low"], df["close"]
    volume = df.get("volume")
    n = len(df)
    min_bars = p.consolidation_window + 30
    if p.vol_long and not p.no_vol_expand:
        min_bars += p.vol_long
    if p.min_listing_days > 0:
        min_bars = max(min_bars, p.min_listing_days)
    if n < min_bars:
        return pd.DataFrame()
    pct_chg = close.pct_change(fill_method=None) * 100
    st_symbols: set = df.attrs.get("st_symbols", set())
    sym = df.attrs.get("symbol", "")
    first_date = df.index[0]

    # ① 横盘: consolidation_window 的 (high-low)/close_median
    win = p.consolidation_window
    high_n = high.rolling(win).max()
    low_n = low.rolling(win).min()
    close_med = close.rolling(win).median()
    range_pct_s = (high_n - low_n) / close_med.replace(0, np.nan)
    consolidation = range_pct_s < p.range_pct

    # ② 波动率扩张 (除非 no_vol_expand)
    if p.no_vol_expand:
        vol_expand = pd.Series(True, index=df.index)
        vol_ratio_s = pd.Series(1.0, index=df.index)
    else:
        ret = close.pct_change(fill_method=None)
        if p.dynamic_vol_quantile > 0:
            # 动态阈值: 取个股历史 vol_ratio 的百分位数
            vol_s = ret.rolling(p.vol_short).std()
            vol_l = ret.rolling(p.vol_long).std()
            vol_ratio_s = vol_s / vol_l.replace(0, np.nan)
            hist = vol_ratio_s.dropna()
            thr = float(hist.quantile(p.dynamic_vol_quantile)) if len(hist) > 20 else p.vol_ratio
            vol_expand = vol_ratio_s > thr
        else:
            vol_s = ret.rolling(p.vol_short).std()
            vol_l = ret.rolling(p.vol_long).std()
            vol_ratio_s = vol_s / vol_l.replace(0, np.nan)
            vol_expand = vol_ratio_s > p.vol_ratio

    # 辅助过滤器
    er_series: pd.Series | None = None
    if p.min_efficiency_ratio > 0:
        er_series = _data_api_er(close, 20)
    vol_ma: pd.Series | None = None
    if p.min_entry_volume_ratio > 0 and volume is not None:
        vol_ma = volume.rolling(20).mean()

    # 摆动局部高/低
    lb = p.swing_lookback
    is_loc_min = (low == low.rolling(2 * lb + 1, center=True).min()).fillna(False)
    is_loc_max = (high == high.rolling(2 * lb + 1, center=True).max()).fillna(False)

    out: list[dict[str, Any]] = []
    last_emitted_high_dt: pd.Timestamp | None = None
    lookback_window = p.wave2_to_entry_max + lb * 2 + 5
    start_i = win + (0 if p.no_vol_expand else p.vol_long)

    for i in range(start_i, n):
        if not consolidation.iat[i]:
            continue
        if not vol_expand.iat[i]:
            continue
        c_now = close.iat[i]
        if pd.isna(c_now):
            continue

        lo0 = max(0, i - lookback_window)
        lo_mask = is_loc_min.iloc[lo0:i]
        hi_mask = is_loc_max.iloc[lo0:i]
        lows_recent = low.iloc[lo0:i][lo_mask]
        highs_recent = high.iloc[lo0:i][hi_mask]

        # 需要至少 max_waves 个低点 + (max_waves-1) 个高点
        n_waves = p.max_waves
        if len(lows_recent) < n_waves or len(highs_recent) < n_waves - 1:
            continue

        # 取最近 n_waves 个低点 (从远到近: wave1_low = 第一个, waveN = 最近)
        lows_idx = lows_recent.index.tolist()
        wave_low_dts = lows_idx[-n_waves:]
        wave_low_vals = [float(lows_recent.loc[dt]) for dt in wave_low_dts]
        wave1_low_val = wave_low_vals[0]
        wave1_low_dt = wave_low_dts[0]

        # 检查每个低点之间的高点
        wave_high_vals: list[float] = []
        wave_high_dts: list[pd.Timestamp] = []
        ok = True
        for j in range(n_waves - 1):
            low_a = wave_low_dts[j]
            low_b = wave_low_dts[j + 1]
            between = highs_recent[
                (highs_recent.index > low_a) & (highs_recent.index < low_b)
            ]
            if between.empty:
                ok = False
                break
            wave_high_vals.append(float(between.max()))
            wave_high_dts.append(between.idxmax())
        if not ok:
            continue

        # 最后一个低点 (最近)
        wave_n_low_val = wave_low_vals[-1]
        wave_n_low_dt = wave_low_dts[-1]
        # 最后一个高点 (最近一次反弹的顶点)
        if wave_high_dts:
            last_high_val = wave_high_vals[-1]
            last_high_dt = wave_high_dts[-1]
        else:
            continue

        # 每个低点都不能比 wave1 深太多
        all_low_ok = all(
            wave_low_vals[k] >= wave1_low_val * (1 - p.wave2_low_tolerance)
            for k in range(n_waves)
        )
        if not all_low_ok:
            continue

        # 每个反弹幅度都 >= wave1_rebound_min
        rebound_ok = True
        for j in range(n_waves - 1):
            rb = wave_high_vals[j] / wave_low_vals[j] - 1
            if rb < p.wave1_rebound_min:
                rebound_ok = False
                break
        if not rebound_ok:
            continue

        # 最后一个低点距今不太远
        days_since_low = (df.index[i] - wave_n_low_dt).days
        if days_since_low > p.wave2_to_entry_max:
            continue

        # N 浪反弹: 从最早 low 到最后一个 high 的总涨幅
        # (如果是 N>2, 可能总涨幅很大了, 但仍需检查入场条件)
        total_rebound = last_high_val / wave1_low_val - 1

        # ⑤ 入场触发 (突破最后一个高点)
        if p.entry_mode == "breakout":
            trigger = c_now > last_high_val * (1 + p.entry_buffer)
        elif p.entry_mode == "wave2_confirm":
            trigger = c_now > wave_n_low_val * (1 + p.entry_buffer)
        elif p.entry_mode == "pullback":
            trigger = (c_now > last_high_val * (1 - 0.01)) and (
                c_now > wave_n_low_val * (1 + p.entry_buffer)
            )
        else:
            trigger = False
        if not trigger:
            continue

        # ==== v2 filters (listing-age / limit-up / ST) ====
        if p.min_listing_days > 0:
            if (df.index[i] - first_date).days < p.min_listing_days * 0.7:
                continue
        if p.skip_limit_up:
            pc = pct_chg.iat[i]
            if pd.notna(pc) and pc > 9.0:
                o, h, c = float(df["open"].iat[i]), float(df["high"].iat[i]), float(df["close"].iat[i])
                if h > 0 and c > 0 and abs(c - h) / h < 0.005:
                    continue
        if st_symbols and sym in st_symbols:
            continue

        # 去重: 同一波突破只发一次
        if last_emitted_high_dt is not None and last_high_dt <= last_emitted_high_dt:
            continue

        # 辅助过滤器: efficiency_ratio
        if er_series is not None:
            if pd.isna(er_series.iat[i]) or er_series.iat[i] < p.min_efficiency_ratio:
                continue

        # 辅助过滤器: 入场日放量
        if p.min_entry_volume_ratio > 0 and volume is not None and vol_ma is not None:
            vr = volume.iat[i] / max(vol_ma.iat[i], 1)
            if pd.isna(vr) or vr < p.min_entry_volume_ratio:
                continue

        # 辅助过滤器: 距60日高点距离
        if p.max_distance_to_high_60 < 1.0:
            hh_60 = high.rolling(60).max().iat[i]
            if pd.notna(hh_60) and hh_60 > 0:
                dist = (hh_60 - c_now) / hh_60
                if dist > p.max_distance_to_high_60:
                    continue

        out.append(
            {
                "date": df.index[i],
                "close": c_now,
                "wave_n_low": wave_n_low_val,
                "wave_n_high": last_high_val,
                "wave1_low": wave1_low_val,
                "wave_n_rebound": total_rebound,
                "days_since_last_low": days_since_low,
                "vol_ratio": float(vol_ratio_s.iat[i]) if not isinstance(vol_ratio_s.iat[i], (int, float)) else float(vol_ratio_s.iat[i]),
                "range_pct": float(range_pct_s.iat[i]),
                "n_waves": n_waves,
            }
        )
        last_emitted_high_dt = last_high_dt

    return pd.DataFrame(out)


def _data_api_er(close: pd.Series, window: int) -> pd.Series:
    """efficiency_ratio, 从 indicators 复用。"""
    from analysis_v2.indicators.indicators import efficiency_ratio  # noqa: WPS433

    return efficiency_ratio(close, window)


# ============================================================================
# 4. 事件研究: 每笔交易的前向收益 / MFE / MAE
# ============================================================================

def _atr_at_entry(df: pd.DataFrame, i_entry_open: int, window: int = 14) -> float:
    """T+1 开盘那根 K 线之前的 ATR(window)。"""
    if i_entry_open < window + 1:
        return float("nan")
    sub = df.iloc[i_entry_open - window : i_entry_open]
    h = sub["high"].to_numpy(dtype=float)
    lo = sub["low"].to_numpy(dtype=float)
    c_prev = sub["close"].shift(1).to_numpy(dtype=float)
    tr = np.maximum.reduce(
        [
            h - lo,
            np.abs(h - np.concatenate(([c_prev[0]], c_prev[1:]))),
            np.abs(lo - np.concatenate(([c_prev[0]], c_prev[1:]))),
        ]
    )
    return float(np.nanmean(tr))


def compute_trade(
    df: pd.DataFrame, sig: pd.Series, p: WPatternParams
) -> dict[str, Any] | None:
    """对单个信号在 max_hold 窗口内计算 forward / mfe / mae / 出场收益。"""
    sig_date = sig["date"]
    try:
        i_signal = df.index.get_loc(sig_date)
    except KeyError:
        return None
    i_open = i_signal + 1  # T+1 开盘
    if i_open >= len(df):
        return None
    entry_price = float(df["open"].iat[i_open])
    if entry_price <= 0 or pd.isna(entry_price):
        return None

    end = min(i_open + p.max_hold, len(df))
    if end - i_open < max(p.hold_days):
        return None

    fwd: dict[str, float] = {}
    for h in p.hold_days:
        idx = i_open + h
        if idx < len(df):
            fwd[f"fwd_{h}"] = float(df["close"].iat[idx]) / entry_price - 1
        else:
            fwd[f"fwd_{h}"] = float("nan")

    highs = df["high"].iloc[i_open:end]
    lows = df["low"].iloc[i_open:end]
    if len(highs) == 0:
        return None
    mfe = float(highs.max()) / entry_price - 1
    mae = float(lows.min()) / entry_price - 1
    mfe_days = int((highs.idxmax() - df.index[i_signal]).days)
    mae_days = int((lows.idxmin() - df.index[i_signal]).days)

    # 出场收益 (按 exit_mode)
    mid = p.hold_days[len(p.hold_days) // 2]
    exit_ret = fwd[f"fwd_{mid}"]
    exit_label = f"fixed_{mid}d"
    if p.exit_mode == "atr_stop":
        atr = _atr_at_entry(df, i_open)
        if not np.isnan(atr) and atr > 0:
            stop = entry_price - p.atr_mult * atr
            sub = df.iloc[i_open:end]
            hit = sub[sub["low"] <= stop]
            if not hit.empty:
                exit_ret = float(stop) / entry_price - 1
                exit_label = f"atr_stop_{p.atr_mult}x"
    elif p.exit_mode == "wave2_stop":
        stop_col = "wave2_low" if "wave2_low" in sig else "wave_n_low"
        stop = float(sig[stop_col]) * (1 - p.wave2_stop_tol)
        sub = df.iloc[i_open:end]
        hit = sub[sub["low"] <= stop]
        if not hit.empty:
            exit_ret = float(stop) / entry_price - 1
            exit_label = f"wave2_stop_{p.wave2_stop_tol:.2f}"
    elif p.exit_mode == "ath_trail" and p.ath_retreat_atr > 0:
        # ATH回落ATR追踪止损
        atr = _atr_at_entry(df, i_open)
        if not np.isnan(atr) and atr > 0:
            trail_high = entry_price
            sub = df.iloc[i_open:end]
            for idx in range(len(sub)):
                row = sub.iloc[idx]
                trail_high = max(trail_high, float(row["high"]))
                stop = trail_high - p.ath_retreat_atr * atr
                if float(row["low"]) <= stop:
                    # 实际出场价 = stop, 在这个 bar 的最后成交
                    exit_ret = float(stop) / entry_price - 1
                    exit_label = f"ath_trail_{p.ath_retreat_atr}xatr"
                    break
            else:
                exit_ret = float(sub["close"].iloc[-1]) / entry_price - 1
                exit_label = f"ath_trail_end"

    base = {
        "entry_date": df.index[i_open],
        "entry_price": entry_price,
        "exit_label": exit_label,
        "exit_ret": exit_ret,
        "mfe": mfe,
        "mae": mae,
        "mfe_days": mfe_days,
        "mae_days": mae_days,
    }
    base.update(fwd)
    return base


# ============================================================================
# 5. 在全市场/股票池上跑
# ============================================================================

def run_universe(
    symbols: list[str],
    start: str,
    end: str,
    p: WPatternParams,
    progress: bool = True,
    max_symbols: int | None = None,
) -> pd.DataFrame:
    """批量拉数据 -> 逐只 detect + compute_trade。"""
    rows: list[dict[str, Any]] = []
    if max_symbols:
        symbols = symbols[:max_symbols]
    t0 = time.time()
    n_sym = len(symbols)

    # ST set
    st_symbols: set[str] = set()
    try:
        from analysis_v2.data import DataSourceContext
        st_raw = DataSourceContext.get_data_source().get_st_stocks()
        for sc in st_raw:
            st_symbols.add(sc + ".SH")
            st_symbols.add(sc + ".SZ")
    except Exception:
        pass

    # index ret map
    index_ret_map: dict[str, float] = {}
    if p.index_code:
        try:
            idx_df = fetch_one(p.index_code, start, end, adjust="none")
            if not idx_df.empty:
                idx_df = idx_df.sort_index()
                idx_ret = idx_df["close"].pct_change(p.index_days, fill_method=None)
                for dt, ret in idx_ret.items():
                    index_ret_map[str(dt.date())] = float(ret) if pd.notna(ret) else 0.0
        except Exception as e:
            if progress:
                print(f"  ! index fetch failed: {e}", file=sys.stderr)

    # batch fetch
    api = _data_api()
    df_dict = api["stock"](symbols, start_date=start, end_date=end)
    if not isinstance(df_dict, dict):
        df_dict = {}

    skipped = 0
    for k, sym in enumerate(symbols, 1):
        try:
            df = df_dict.get(sym, pd.DataFrame())
        except Exception as e:  # noqa: BLE001
            if progress:
                print(f"  ! {sym} fetch failed: {e}", file=sys.stderr)
            continue
        if df.empty or len(df) < p.consolidation_window + p.vol_long + 60:
            skipped += 1
            continue
        df2 = df.copy()
        df2.attrs["symbol"] = sym
        df2.attrs["st_symbols"] = st_symbols
        if p.index_code:
            sigs_raw = detect_w_pattern(df2, p)
            if sigs_raw.empty:
                continue
            sig_ok = []
            for _, sr in sigs_raw.iterrows():
                sd = sr["date"]
                sd_str = str(sd.date()) if hasattr(sd, "date") else str(sd)[:10]
                ire = index_ret_map.get(sd_str, 0.0)
                sig_ok.append(ire >= p.index_ret_min)
            sigs = sigs_raw[pd.Series(sig_ok, index=sigs_raw.index)]
            if sigs.empty:
                continue
        else:
            sigs = detect_w_pattern(df2, p)
            if sigs.empty:
                continue
        for _, sig in sigs.iterrows():
            trade = compute_trade(df2, sig, p)
            if trade is None:
                continue
            trade["symbol"] = sym
            trade["signal_date"] = sig["date"]
            rows.append(trade)
        if progress and k % 20 == 0:
            dt = time.time() - t0
            print(
                f"  .. {k}/{n_sym} symbols ({skipped} skipped), {len(rows)} trades, {dt:.0f}s",
                file=sys.stderr,
            )
    if progress:
        print(
            f"  done: {n_sym} symbols ({skipped} skipped), {len(rows)} trades, "
            f"{time.time() - t0:.0f}s",
            file=sys.stderr,
        )
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out = out.sort_values(["entry_date", "symbol"]).reset_index(drop=True)
    return out


# ============================================================================
# 6. 汇总 / 切片 / 截面 IC
# ============================================================================

METRIC_COLS = ["fwd_5", "fwd_10", "fwd_20", "fwd_60"]


def summarize(trades: pd.DataFrame, value_col: str = "fwd_20") -> dict[str, Any]:
    if trades.empty or value_col not in trades.columns:
        return {"n_trades": 0}
    s = trades[value_col].dropna()
    if s.empty:
        return {"n_trades": int(len(trades))}
    win = int((s > 0).sum())
    loss = int((s < 0).sum())
    gross_win = float(s[s > 0].sum())
    gross_loss = float(-s[s < 0].sum())
    pf = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")
    return {
        "n_trades": int(len(trades)),
        "value_col": value_col,
        "mean": float(s.mean()),
        "median": float(s.median()),
        "std": float(s.std()),
        "win_rate": float(win / len(s)),
        "profit_factor": pf,
        "p25": float(s.quantile(0.25)),
        "p75": float(s.quantile(0.75)),
        "mfe_mean": float(trades["mfe"].mean()),
        "mae_mean": float(trades["mae"].mean()),
    }


def cross_sectional_ic(
    trades: pd.DataFrame, value_col: str = "fwd_20"
) -> dict[str, float]:
    """每日截面 Pearson IC 的均值 + IR。"""
    if trades.empty or value_col not in trades.columns:
        return {"ic_mean": float("nan"), "icir": float("nan"), "n_days": 0}
    rows: list[float] = []
    for _, sub in trades.dropna(subset=[value_col]).groupby("entry_date"):
        if len(sub) < 5:
            continue
        x = np.arange(len(sub))
        y = sub[value_col].to_numpy(dtype=float)
        if np.std(y) == 0:
            continue
        c = np.corrcoef(x, y)[0, 1]
        if not np.isnan(c):
            rows.append(float(c))
    if not rows:
        return {"ic_mean": float("nan"), "icir": float("nan"), "n_days": 0}
    arr = np.array(rows)
    return {
        "ic_mean": float(arr.mean()),
        "ic_std": float(arr.std()),
        "icir": float(arr.mean() / arr.std()) if arr.std() > 0 else float("nan"),
        "n_days": int(len(arr)),
    }


def breakdown_year(trades: pd.DataFrame, value_col: str = "fwd_20") -> pd.DataFrame:
    if trades.empty or value_col not in trades.columns:
        return pd.DataFrame()
    df = trades.copy()
    df["year"] = pd.to_datetime(df["entry_date"]).dt.year
    rows: list[dict[str, Any]] = []
    for yr, sub in df.groupby("year"):
        m = summarize(sub, value_col)
        m["year"] = int(yr)
        m["n"] = m.pop("n_trades")
        rows.append(m)
    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def breakdown_industry(
    trades: pd.DataFrame, ind_map: dict[str, str], value_col: str = "fwd_20"
) -> pd.DataFrame:
    if trades.empty or not ind_map or value_col not in trades.columns:
        return pd.DataFrame()
    df = trades.copy()
    df["industry"] = df["symbol"].map(ind_map).fillna("未分类")
    rows: list[dict[str, Any]] = []
    for ind, sub in df.groupby("industry"):
        m = summarize(sub, value_col)
        m["industry"] = ind
        m["n"] = m.pop("n_trades")
        rows.append(m)
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


# ============================================================================
# 7. 报告
# ============================================================================

def format_report(
    trades: pd.DataFrame,
    params: WPatternParams,
    pool: str,
    start: str,
    end: str,
    n_symbols: int,
    ind_map: dict[str, str] | None = None,
    value_col: str = "fwd_20",
    extra: dict[str, Any] | None = None,
) -> str:
    """生成中文 Markdown 报告。"""
    lines: list[str] = []
    lines.append("# W底反转 验证报告")
    lines.append("")
    lines.append(f"- **配置标签**: `{params.short_label()}`")
    lines.append(f"- **股票池**: {pool} ({n_symbols} 只)")
    lines.append(f"- **时间区间**: {start} ~ {end}")
    lines.append(f"- **入场模式**: `{params.entry_mode}`")
    lines.append(f"- **N浪数**: {params.max_waves}")
    lines.append(f"- **出场模式**: `{params.exit_mode}`")
    if params.no_vol_expand:
        lines.append("- **模式**: 横盘突破 (无vol扩张)")
    elif params.dynamic_vol_quantile > 0:
        lines.append(f"- **动态vol**: {params.dynamic_vol_quantile:.0%}分位")
    else:
        lines.append(f"- **vol阈值**: {params.vol_ratio:.2f}")
    if params.exit_mode == "fixed":
        mid = params.hold_days[len(params.hold_days) // 2]
        lines.append(f"- **持仓期**: {params.hold_days} 日 (按中位档 {mid} 日统计)")
    elif params.exit_mode == "atr_stop":
        lines.append(f"- **ATR 止损倍数**: {params.atr_mult}x")
    elif params.exit_mode == "wave2_stop":
        lines.append(f"- **二浪止损容差**: {params.wave2_stop_tol:.2%}")
    elif params.exit_mode == "ath_trail":
        lines.append(f"- **ATH回落止损**: {params.ath_retreat_atr}x ATR")
    lines.append("")
    lines.append("## 汇总")
    lines.append("")
    m = summarize(trades, value_col)
    if m.get("n_trades", 0) == 0:
        lines.append(
            "**无交易** (阈值过严或样本过少, 建议放宽 `vol_ratio` / `wave1_rebound_min`)"
        )
        return "\n".join(lines)
    ic = cross_sectional_ic(trades, value_col)
    lines.append(f"- 交易数: **{m['n_trades']}**")
    lines.append(f"- 指标列: `{value_col}`")
    lines.append(
        f"- 均值: **{m['mean']:+.2%}**  中位数: {m['median']:+.2%}  "
        f"标准差: {m['std']:.2%}"
    )
    lines.append(
        f"- 胜率: **{m['win_rate']:.1%}**  盈亏比: {m['profit_factor']:.2f}"
    )
    lines.append(
        f"- MFE 均值: {m['mfe_mean']:+.2%}  MAE 均值: {m['mae_mean']:+.2%}"
    )
    lines.append(
        f"- 截面 IC: **{ic['ic_mean']:+.4f}**  ICIR: {ic['icir']:+.2f}  "
        f"IC 样本日: {ic['n_days']}"
    )
    lines.append("")
    lines.append("## 各持仓期收益")
    lines.append("")
    lines.append("| 持仓期 | 均值 | 中位数 | 胜率 | 样本数 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for h in params.hold_days:
        col = f"fwd_{h}"
        if col in trades.columns:
            s = trades[col].dropna()
            if len(s) == 0:
                continue
            wr = float((s > 0).mean())
            lines.append(
                f"| {h}d | {s.mean():+.2%} | {s.median():+.2%} | {wr:.1%} | {len(s)} |"
            )
    lines.append("")
    lines.append("## 按年")
    lines.append("")
    by_yr = breakdown_year(trades, value_col)
    if not by_yr.empty:
        lines.append("| 年份 | 交易数 | 均值 | 中位数 | 胜率 | 盈亏比 |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for _, r in by_yr.iterrows():
            lines.append(
                f"| {int(r['year'])} | {int(r['n'])} | {r['mean']:+.2%} | "
                f"{r['median']:+.2%} | {r['win_rate']:.1%} | {r['profit_factor']:.2f} |"
            )
        lines.append("")
    if ind_map is not None and len(ind_map) > 0:
        lines.append("## 按申万一级行业")
        lines.append("")
        by_ind = breakdown_industry(trades, ind_map, value_col)
        if not by_ind.empty:
            lines.append("| 行业 | 交易数 | 均值 | 中位数 | 胜率 | 盈亏比 |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for _, r in by_ind.iterrows():
                lines.append(
                    f"| {r['industry']} | {int(r['n'])} | {r['mean']:+.2%} | "
                    f"{r['median']:+.2%} | {r['win_rate']:.1%} | {r['profit_factor']:.2f} |"
                )
            lines.append("")
    if extra:
        lines.append("## 附加")
        lines.append("")
        lines.append("```json")
        lines.append(
            json.dumps(extra, ensure_ascii=False, indent=2, default=str)
        )
        lines.append("```")
    return "\n".join(lines)


# ============================================================================
# 8. 落盘
# ============================================================================

def new_run_id(label: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)
    return f"{ts}_{safe}"


def save_run(
    out_dir: Path,
    trades: pd.DataFrame,
    params: WPatternParams,
    pool: str,
    start: str,
    end: str,
    n_symbols: int,
    ind_map: dict[str, str] | None = None,
    value_col: str = "fwd_20",
    extra: dict[str, Any] | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not trades.empty:
        trades.to_parquet(out_dir / "trades.parquet", index=False)
    cfg = asdict(params)
    cfg.update(
        {
            "pool": pool,
            "start": start,
            "end": end,
            "n_symbols": n_symbols,
            "value_col": value_col,
        }
    )
    (out_dir / "config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2, default=str)
    )
    metrics = summarize(trades, value_col)
    metrics.update(cross_sectional_ic(trades, value_col))
    metrics.update({"pool": pool, "start": start, "end": end, "n_symbols": n_symbols})
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=str)
    )
    by_yr = breakdown_year(trades, value_col)
    if not by_yr.empty:
        by_yr.to_csv(out_dir / "per_year.csv", index=False)
    if ind_map is not None and len(ind_map) > 0:
        by_ind = breakdown_industry(trades, ind_map, value_col)
        if not by_ind.empty:
            by_ind.to_csv(out_dir / "per_industry.csv", index=False)
    if extra:
        (out_dir / "extra.json").write_text(
            json.dumps(extra, ensure_ascii=False, indent=2, default=str)
        )
    report = format_report(
        trades, params, pool, start, end, n_symbols, ind_map, value_col, extra
    )
    (out_dir / "report.md").write_text(report)


# ============================================================================
# 9. CLI
# ============================================================================

def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pool", default="zz800", help="hs300 / csi500 / zz800 / sz50 / 单symbol")
    p.add_argument("--start", default="2018-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--max-symbols", type=int, default=None, help="限制股票数 (debug 用)")
    p.add_argument("--no-industry", action="store_true", help="跳过行业分类 (加速)")
    p.add_argument("--value-col", default="fwd_20", choices=METRIC_COLS)
    p.add_argument(
        "--output-root",
        default=None,
        help="输出根目录 (默认 data_cache/temp/reports/w_pattern)",
    )


def _add_threshold_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--consolidation-window", type=int, default=None)
    p.add_argument("--range-pct", type=float, default=None)
    p.add_argument("--vol-short", type=int, default=None)
    p.add_argument("--vol-long", type=int, default=None)
    p.add_argument("--vol-ratio", type=float, default=None)
    p.add_argument("--swing-lookback", type=int, default=None)
    p.add_argument("--wave1-rebound-min", type=float, default=None)
    p.add_argument("--wave2-low-tolerance", type=float, default=None)
    p.add_argument("--wave2-to-entry-max", type=int, default=None)
    p.add_argument("--entry-buffer", type=float, default=None)
    p.add_argument("--atr-mult", type=float, default=None)
    p.add_argument("--wave2-stop-tol", type=float, default=None)
    p.add_argument("--max-hold", type=int, default=None)
    p.add_argument("--hold", default=None, help="逗号分隔, 例如 5,10,20,60")
    p.add_argument("--max-waves", type=int, default=None, choices=[2,3,4,5])
    p.add_argument("--no-vol-expand", action="store_true", help="纯横盘+1浪+突破, 不需要 vol 扩张")
    p.add_argument("--dynamic-vol-quantile", type=float, default=None, help="个股vol_ratio历史百分位阈值, 0.6~0.9")
    p.add_argument("--min-efficiency-ratio", type=float, default=None, help="最小入场ER(效率比), 0.2~0.5")
    p.add_argument("--min-entry-volume-ratio", type=float, default=None, help="最小入场量比, 1.0~2.0")
    p.add_argument("--max-distance-to-high-60", type=float, default=None, help="距60日高点最大距离比例, 0.05~0.20")
    p.add_argument("--ath-retreat-atr", type=float, default=None, help="ATH回落ATR追踪止损倍数, 1.0~3.0")
    p.add_argument("--min-listing-days", type=int, default=None, help="上市至少 N 个交易日 (252=1年)")
    p.add_argument("--skip-limit-up", action="store_true", help="跳过封涨停突破信号")
    p.add_argument("--index-code", default=None, help="大盘过滤器指数代码, 如 000905.SH")
    p.add_argument("--index-days", type=int, default=None, help="大盘回看天数")
    p.add_argument("--index-ret-min", type=float, default=None, help="大盘 N 日最小涨幅")
    p.add_argument("--show-industry", action="store_true", help="报告中输出行业分片")


def _params_from_args(args: argparse.Namespace) -> WPatternParams:
    p = WPatternParams()
    for k in (
        "consolidation_window",
        "range_pct",
        "vol_short",
        "vol_long",
        "vol_ratio",
        "swing_lookback",
        "wave1_rebound_min",
        "wave2_low_tolerance",
        "wave2_to_entry_max",
        "entry_mode",
        "entry_buffer",
        "exit_mode",
        "atr_mult",
        "wave2_stop_tol",
        "max_hold",
        "max_waves",
        "min_efficiency_ratio",
        "min_entry_volume_ratio",
        "max_distance_to_high_60",
        "dynamic_vol_quantile",
        "ath_retreat_atr",
        "min_listing_days",
        "index_code",
        "index_days",
        "index_ret_min",
    ):
        v = getattr(args, k, None)
        if v is not None:
            setattr(p, k, v)
    if getattr(args, "no_vol_expand", False):
        p.no_vol_expand = True
    if getattr(args, "skip_limit_up", False):
        p.skip_limit_up = True
    if getattr(args, "show_industry", False):
        p.show_industry = True
    if getattr(args, "hold", None):
        p.hold_days = [int(x) for x in str(args.hold).split(",") if x.strip()]
    return p


def _output_root(args: argparse.Namespace) -> Path:
    if args.output_root:
        return Path(args.output_root)
    api = _data_api()
    return api["reports_dir"] / "w_pattern"


def cmd_run(args: argparse.Namespace) -> int:
    params = _params_from_args(args)
    pool = args.pool
    start, end = args.start, args.end
    components_date = end
    symbols = resolve_pool(pool, components_date)
    print(
        f"[*] run | pool={pool} | {len(symbols)} symbols | "
        f"{start}~{end} | cfg={params.short_label()}",
        file=sys.stderr,
    )
    trades = run_universe(symbols, start, end, params, max_symbols=args.max_symbols)
    ind_map: dict[str, str] = {}
    if (not args.no_industry or params.show_industry) and not trades.empty:
        uniq_syms = sorted(trades["symbol"].unique().tolist())
        ind_map = fetch_industry(uniq_syms)
    rid = new_run_id(f"run_{params.short_label()}")
    out_dir = _output_root(args) / rid
    save_run(
        out_dir, trades, params, pool, start, end, len(symbols), ind_map, args.value_col
    )
    print(f"[+] saved to {out_dir}")
    print(f"    trades: {len(trades)}")
    return 0


def _ab_grid(varied: str, fixed: WPatternParams) -> list[tuple[str, WPatternParams]]:
    configs: list[tuple[str, WPatternParams]] = []
    if varied == "entry":
        for mode in ("breakout", "wave2_confirm", "pullback"):
            q = WPatternParams(**asdict(fixed))
            q.entry_mode = mode
            configs.append((mode, q))
    elif varied == "exit":
        for mode, hold in [
            ("fixed", [5, 10, 20, 60]),
            ("atr_stop", [20]),
            ("wave2_stop", [20]),
        ]:
            q = WPatternParams(**asdict(fixed))
            q.exit_mode = mode
            q.hold_days = hold
            configs.append((mode, q))
    return configs


def cmd_ab(args: argparse.Namespace) -> int:
    base = _params_from_args(args)
    grid = _ab_grid(args.vary, base)
    pool = args.pool
    symbols = resolve_pool(pool, args.end)
    if args.max_symbols:
        symbols = symbols[: args.max_symbols]
    print(
        f"[*] ab-{args.vary} | pool={pool} | {len(symbols)} symbols | "
        f"{args.start}~{args.end} | {len(grid)} configs",
        file=sys.stderr,
    )
    summary_rows: list[dict[str, Any]] = []
    all_trades: list[pd.DataFrame] = []
    out_root = _output_root(args)
    for label, q in grid:
        print(f"  -> config: {label}", file=sys.stderr)
        trades = run_universe(symbols, args.start, args.end, q, progress=False)
        m = summarize(trades, args.value_col)
        ic = cross_sectional_ic(trades, args.value_col)
        m["config"] = label
        m.update(ic)
        summary_rows.append(m)
        rid = new_run_id(f"ab_{args.vary}_{label}")
        ind_map: dict[str, str] = {}
        if not args.no_industry and not trades.empty:
            ind_map = fetch_industry(sorted(trades["symbol"].unique().tolist()))
        save_run(
            out_root / rid, trades, q, pool, args.start, args.end,
            len(symbols), ind_map, args.value_col,
        )
        all_trades.append(trades.assign(_config=label))
    if summary_rows:
        cols = [
            "config", "n_trades", "mean", "median", "win_rate",
            "profit_factor", "ic_mean", "icir",
        ]
        df_sum = pd.DataFrame(summary_rows).reindex(columns=cols)
        rid = new_run_id(f"ab_{args.vary}_summary")
        out_dir = out_root / rid
        out_dir.mkdir(parents=True, exist_ok=True)
        df_sum.to_csv(out_dir / "summary.csv", index=False)
        if all_trades:
            pd.concat(all_trades, ignore_index=True).to_parquet(
                out_dir / "all_trades.parquet", index=False
            )
        print(f"[+] ab summary saved to {out_dir}")
        print(df_sum.to_string(index=False))
    return 0


def _sweep_grid() -> list[WPatternParams]:
    """第 1 轮扫描网格 (~150 组)。"""
    grid: list[WPatternParams] = []
    for vr in (1.3, 1.5, 2.0):
        for rb in (0.03, 0.05, 0.08):
            for lt in (0.0, 0.005, 0.01):
                for em in ("breakout", "wave2_confirm", "pullback"):
                    for xm in ("fixed", "atr_stop", "wave2_stop"):
                        q = WPatternParams()
                        q.vol_ratio = vr
                        q.wave1_rebound_min = rb
                        q.wave2_low_tolerance = lt
                        q.entry_mode = em
                        q.exit_mode = xm
                        q.hold_days = [20]
                        grid.append(q)
    return grid


def cmd_sweep(args: argparse.Namespace) -> int:
    grid = _sweep_grid()
    pool = args.pool
    symbols = resolve_pool(pool, args.end)
    if args.max_symbols:
        symbols = symbols[: args.max_symbols]
    print(
        f"[*] sweep | pool={pool} | {len(symbols)} symbols | "
        f"{args.start}~{args.end} | {len(grid)} configs",
        file=sys.stderr,
    )
    rows: list[dict[str, Any]] = []
    for k, q in enumerate(grid, 1):
        if k % 10 == 0 or k == 1:
            print(f"  .. {k}/{len(grid)} cfg={q.short_label()}", file=sys.stderr)
        trades = run_universe(symbols, args.start, args.end, q, progress=False)
        m = summarize(trades, args.value_col)
        ic = cross_sectional_ic(trades, args.value_col)
        rows.append(
            {
                "vol_ratio": q.vol_ratio,
                "wave1_rebound_min": q.wave1_rebound_min,
                "wave2_low_tolerance": q.wave2_low_tolerance,
                "entry_mode": q.entry_mode,
                "exit_mode": q.exit_mode,
                "n_trades": m.get("n_trades", 0),
                "mean": m.get("mean", float("nan")),
                "median": m.get("median", float("nan")),
                "win_rate": m.get("win_rate", float("nan")),
                "profit_factor": m.get("profit_factor", float("nan")),
                "ic_mean": ic.get("ic_mean", float("nan")),
                "icir": ic.get("icir", float("nan")),
            }
        )
    sweep_cols = [
        "vol_ratio", "wave1_rebound_min", "wave2_low_tolerance",
        "entry_mode", "exit_mode", "n_trades", "mean", "median",
        "win_rate", "profit_factor", "ic_mean", "icir",
    ]
    df_sum = (
        pd.DataFrame(rows).reindex(columns=sweep_cols)
        .sort_values("mean", ascending=False)
        .reset_index(drop=True)
    )
    rid = new_run_id("sweep")
    out_dir = _output_root(args) / rid
    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_dir / "summary.csv", index=False)
    df_sum.to_parquet(out_dir / "summary.parquet", index=False)
    print(f"[+] sweep saved to {out_dir}")
    print(df_sum.head(20).to_string(index=False))
    return 0


def cmd_debug_symbol(args: argparse.Namespace) -> int:
    p = _params_from_args(args)
    df = fetch_one(args.symbol, args.start, args.end)
    if df.empty:
        print(f"! no data for {args.symbol}", file=sys.stderr)
        return 1
    sigs = detect_w_pattern(df, p)
    print(f"[*] {args.symbol} | {len(df)} bars | {len(sigs)} signals")
    if sigs.empty:
        print("  no W底 detected. Try relaxing vol_ratio or wave1_rebound_min.")
        return 0
    cols = [
        "date", "close", "wave1_low", "wave_n_high", "wave_n_low",
        "wave_n_rebound", "days_since_last_low", "vol_ratio", "range_pct", "n_waves",
    ]
    print(sigs[cols].to_string(index=False))
    for _, sig in sigs.iterrows():
        tr = compute_trade(df, sig, p)
        if tr is None:
            continue
        print(
            f"  entry={tr['entry_date'].date()} px={tr['entry_price']:.2f} | "
            f"fwd5={tr['fwd_5']:+.2%} fwd10={tr['fwd_10']:+.2%} "
            f"fwd20={tr['fwd_20']:+.2%} fwd60={tr['fwd_60']:+.2%} | "
            f"mfe={tr['mfe']:+.2%}({tr['mfe_days']}d) "
            f"mae={tr['mae']:+.2%}({tr['mae_days']}d)"
        )
    return 0



# ============================================================================
# Factor combo analysis
# ============================================================================

def cmd_factor_run(args: argparse.Namespace) -> int:
    """Linear factor combination: score = w1*consolidation + w2*vol_expand + w3*rebound + w4*efficiency"""
    params = _params_from_args(args)
    pool = args.pool
    start, end = args.start, args.end
    symbols = resolve_pool(pool, end)
    pct = args.factor_top_pct
    out_dir = _output_root(args) / new_run_id(f"factor_combo")

    print(
        f"[*] factor-combo | pool={pool} | {len(symbols)} symbols | "
        f"{start}~{end} | top={pct:.0%} | hold=20d",
        file=sys.stderr,
    )

    # Batch fetch data
    api = _data_api()
    df_dict = api["stock"](symbols, start_date=start, end_date=end)
    if not isinstance(df_dict, dict):
        df_dict = {}

    # Get ST list
    st_symbols: set = set()
    try:
        from analysis_v2.data import DataSourceContext
        st_raw = DataSourceContext.get_data_source().get_st_stocks()
        for sc in st_raw:
            st_symbols.add(sc + ".SH")
            st_symbols.add(sc + ".SZ")
    except Exception:
        pass

    from analysis_v2.indicators.indicators import efficiency_ratio

    rows: list[dict] = []
    t0 = time.time()
    for k, (sym, df) in enumerate(df_dict.items(), 1):
        if df.empty or len(df) < 180:
            continue
        if sym in st_symbols:
            continue
        df = df.sort_index().copy()
        close = df["close"]
        high, low = df["high"], df["low"]
        n = len(df)

        # Compute factors on the last bar
        i = n - 1

        # 1) Consolidation factor: (high_low_range)/close_median over 60d
        win = params.consolidation_window
        hh = high.iloc[i - win + 1:i + 1].max() if i >= win else high.iloc[:i + 1].max()
        ll = low.iloc[i - win + 1:i + 1].min() if i >= win else low.iloc[:i + 1].min()
        med = close.iloc[i - win + 1:i + 1].median() if i >= win else close.iloc[:i + 1].median()
        range_factor = 1.0 - min((hh - ll) / med, 1.0) if med > 0 else 0.0  # 0-1, higher=more consolidated

        # 2) Volatility expansion factor
        ret = close.pct_change(fill_method=None)
        vol_s = ret.iloc[i - params.vol_short + 1:i + 1].std() if i >= params.vol_short else ret.iloc[:i + 1].std()
        vol_l = ret.iloc[i - params.vol_long + 1:i + 1].std() if i >= params.vol_long else ret.iloc[:i + 1].std()
        vol_ratio = vol_s / vol_l if vol_l > 0 else 1.0
        vol_factor = min(vol_ratio / 2.0, 1.0)  # cap at 2x, normalize to 0-1

        # 3) Efficiency ratio
        er = float(efficiency_ratio(close, 20).iloc[-1]) if len(close) >= 20 else 0.0
        er = max(0.0, min(er, 1.0))

        # 4) Recent return: positive momentum over 10d
        ret_10d = float(ret.iloc[i - 10:i + 1].sum()) if i >= 10 else 0.0
        momentum = max(0.0, min(ret_10d / 0.15, 1.0))  # normalize, 15% = max

        # Composite score
        score = (
            args.w_consolidation * range_factor
            + args.w_vol * vol_factor
            + args.w_er * er
            + args.w_momentum * momentum
        )

        rows.append({
            "symbol": sym,
            "score": score,
            "range_factor": range_factor,
            "vol_factor": vol_factor,
            "efficiency_ratio": er,
            "momentum": momentum,
            "date": df.index[-1],
            "close": float(close.iloc[-1]),
        })

        if k % 100 == 0:
            print(f"  .. {k}/{len(df_dict)} symbols", file=sys.stderr)

    if not rows:
        print("! No factors computed", file=sys.stderr)
        return 1

    result = pd.DataFrame(rows)
    result = result.sort_values("score", ascending=False).reset_index(drop=True)
    result["rank"] = range(1, len(result) + 1)
    result["top_pct"] = result["rank"] / len(result)

    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out_dir / "factor_scores.parquet", index=False)

    # Summary stats
    n_top = max(1, int(len(result) * pct))
    top_scores = result.head(n_top)

    print(f"  Top {pct:.0%} mean score: {top_scores['score'].mean():.4f}", file=sys.stderr)
    print(f"  Top factor drivers (mean):", file=sys.stderr)
    for col in ["range_factor", "vol_factor", "efficiency_ratio", "momentum"]:
        print(f"    {col}: {top_scores[col].mean():.4f}", file=sys.stderr)

    print(f"[+] factor scores saved to {out_dir}")
    print(f"    symbols: {len(result)}, top {pct:.0%}: {n_top}")
    return 0



# ============================================================================
# Factor filter: rolling walk-forward + signal quality ranking + top K
# ============================================================================

def cmd_factor_filter(args: argparse.Namespace) -> int:
    """滚动窗口 + 信号评分 + Top K (walk-forward).

    对每个测试窗口:
    1) 用此前全部历史数据检测 W 底信号
    2) 对每个信号计算因子评分 (横盘+vol+er+动量+量比)
    3) 只取评分最高的 top_k 个信号做交易
    4) 评估前向收益
    """
    params = _params_from_args(args)
    pool = args.pool
    start, end = args.start, args.end
    train_months = args.train_months
    step_months = args.step_months
    top_k = args.top_k
    
    symbols = resolve_pool(pool, end)
    t0 = time.time()

    from analysis_v2.indicators.indicators import efficiency_ratio

    # 构建滚动窗口: 从最早月起, 每 step_months 个月一个测试窗口
    # 训练 = start ~ test_start-1; 测试 = test_start ~ test_start+step_months-1
    all_months = list(pd.period_range(start=start, end=end, freq="M"))
    min_bars = train_months * 21  # 约 N 个月交易日
    
    windows = []
    for i in range(train_months, len(all_months), step_months):
        test_start_m = all_months[i]
        test_end_m = all_months[min(i + step_months - 1, len(all_months) - 1)]
        windows.append({
            "idx": len(windows),
            "test_start": str(test_start_m.start_time.date()),
            "test_end": str(test_end_m.end_time.date()),
            "train_end": str((test_start_m - 1).end_time.date()),
        })

    print(f"[*] factor-filter | pool={pool} | {len(windows)} windows | "
          f"train={train_months}m step={step_months}m top_k={top_k} | "
          f"{start}~{end}", file=sys.stderr)

    # 批量拉数据
    print(f"  fetching data for {len(symbols)} symbols...", file=sys.stderr)
    api = _data_api()
    df_dict = api["stock"](symbols, start_date=start, end_date=end)

    # ST list
    st_symbols: set = set()
    try:
        from analysis_v2.data import DataSourceContext
        st_raw = DataSourceContext.get_data_source().get_st_stocks()
        for sc in st_raw:
            st_symbols.add(sc + ".SH")
            st_symbols.add(sc + ".SZ")
    except Exception:
        pass

    all_window_trades: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    for w in windows:
        print(f"  [{w['idx']+1}/{len(windows)}] test={w['test_start']}~{w['test_end']} "
              f"train_end={w['train_end']} ({time.time()-t0:.0f}s)", file=sys.stderr)

        all_scores: list[dict] = []

        # Phase 1: Score all signals in training + test period
        for sym in symbols:
            try:
                df = df_dict.get(sym, pd.DataFrame())
            except Exception:
                continue
            if df.empty or len(df) < min_bars:
                continue
            if sym in st_symbols:
                continue

            df = df.sort_index()
            # Clip to just the needed range
            df_clip = df.loc[start:w["test_end"]].copy()
            if df_clip.empty or len(df_clip) < min_bars:
                continue

            df_clip.attrs["symbol"] = sym
            df_clip.attrs["st_symbols"] = st_symbols
            sigs = detect_w_pattern(df_clip, params)
            if sigs.empty:
                continue

            close = df_clip["close"]
            high = df_clip["high"]
            low = df_clip["low"]
            volume = df_clip.get("volume")

            for _, sig in sigs.iterrows():
                i = df_clip.index.get_loc(sig["date"])
                if isinstance(i, slice):
                    i = i.stop - 1

                # Factor scoring
                win = params.consolidation_window
                if i >= win:
                    range_factor = 1.0 - min((high.iloc[i-win+1:i+1].max() - low.iloc[i-win+1:i+1].min()) / max(close.iloc[i-win+1:i+1].median(), 1e-10), 1.0)
                else:
                    range_factor = 0.5

                ret = close.pct_change(fill_method=None)
                vs = ret.iloc[i-4:i+1].std() if i >= 4 else 0.01
                vl = ret.iloc[i-59:i+1].std() if i >= 59 else 0.01
                vratio = vs / max(vl, 1e-10)
                vol_factor = min(vratio / 2.0, 1.0)

                er = float(efficiency_ratio(close, 20).iloc[i]) if i >= 20 else 0.5
                er = max(0.0, min(er, 1.0))

                ret_10 = float(ret.iloc[i-9:i+1].sum()) if i >= 9 else 0.0
                momentum = max(0.0, min(ret_10 / 0.15, 1.0))

                vol_conf = 1.0
                if volume is not None and i >= 20:
                    vol_ma = volume.iloc[i-19:i+1].mean()
                    vr = volume.iloc[i] / max(vol_ma, 1)
                    vol_conf = min(vr / 2.0, 1.0)

                score = (0.25 * range_factor + 0.20 * vol_factor + 0.15 * er + 0.20 * momentum + 0.20 * vol_conf)

                sig_date_str = str(sig["date"].date()) if hasattr(sig["date"], "date") else str(sig["date"])[:10]
                all_scores.append({
                    "symbol": sym,
                    "signal_date": sig["date"],
                    "signal_date_str": sig_date_str,
                    "score": score,
                    "is_test": w["test_start"] <= sig_date_str <= w["test_end"],
                })

        if not all_scores:
            summary_rows.append({"window": w["idx"], "test_range": f"{w['test_start']}~{w['test_end']}", "trades": 0, "mean_fwd20": 0, "win_rate": 0})
            continue

        # Phase 2: Find score threshold from training+test period, applied to test signals
        scores_df = pd.DataFrame(all_scores)
        test_scores = scores_df[scores_df["is_test"]]
        if test_scores.empty:
            summary_rows.append({"window": w["idx"], "test_range": f"{w['test_start']}~{w['test_end']}", "trades": 0, "mean_fwd20": 0, "win_rate": 0})
            continue

        # Use quantile: find threshold that gives us top_k signals
        test_sorted = test_scores.sort_values("score", ascending=False).reset_index(drop=True)
        top_signals = test_sorted.head(min(top_k, len(test_sorted)))

        # Phase 3: Compute trade returns for top signals
        window_trades = []
        for _, row in top_signals.iterrows():
            sym = row["symbol"]
            try:
                df = df_dict.get(sym, pd.DataFrame())
            except Exception:
                continue
            if df.empty:
                continue
            df = df.sort_index()

            # Re-run detection on full df to get the signal row
            df2 = df.loc[:w["test_end"]].copy()
            df2.attrs["symbol"] = sym
            df2.attrs["st_symbols"] = st_symbols
            sigs = detect_w_pattern(df2, params)
            if sigs.empty:
                continue
            # Find matching signal
            target = row["signal_date"]
            match = sigs[sigs["date"] == target]
            if match.empty:
                continue
            
            trade = compute_trade(df2, match.iloc[0], params)
            if trade is None:
                continue
            trade["symbol"] = sym
            trade["signal_date"] = target
            trade["score"] = float(row["score"])
            window_trades.append(trade)

        if not window_trades:
            summary_rows.append({"window": w["idx"], "test_range": f"{w['test_start']}~{w['test_end']}", "trades": 0, "mean_fwd20": 0, "win_rate": 0})
            continue

        tw = pd.DataFrame(window_trades)
        m = float(tw["fwd_20"].mean())
        wr = float((tw["fwd_20"] > 0).mean())
        print(f"    {len(tw)} trades (from {len(top_signals)} sigs), fwd20={m:+.2%}, wr={wr:.1%}", file=sys.stderr)
        summary_rows.append({
            "window": w["idx"],
            "test_range": f"{w['test_start']}~{w['test_end']}",
            "trades": len(tw),
            "mean_fwd20": m,
            "win_rate": wr,
        })
        all_window_trades.append(tw)

    out_dir = _output_root(args) / new_run_id("factor_filter")
    out_dir.mkdir(parents=True, exist_ok=True)

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(out_dir / "window_summary.csv", index=False)
        print(summary.to_string(index=False))

    if all_window_trades:
        all_t = pd.concat(all_window_trades, ignore_index=True)
        all_t.to_parquet(out_dir / "trades.parquet", index=False)
        overall_m = all_t["fwd_20"].mean()
        overall_wr = (all_t["fwd_20"] > 0).mean()
        print(f"\n[+] OVERALL: {len(all_t)} trades, fwd20={overall_m:+.2%}, wr={overall_wr:.1%}", file=sys.stderr)
    else:
        print("\n[+] No trades across all windows", file=sys.stderr)

    print(f"[+] saved to {out_dir}", file=sys.stderr)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="W底反转事件研究脚本")
    sub = ap.add_subparsers(dest="action", required=True)

    # run
    pr = sub.add_parser("run", help="跑一组配置")
    _add_common(pr)
    _add_threshold_args(pr)
    pr.add_argument("--entry-mode", choices=["breakout", "wave2_confirm", "pullback"], default=None)
    pr.add_argument("--exit-mode", choices=["fixed", "atr_stop", "wave2_stop"], default=None)
    pr.set_defaults(handler=cmd_run)

    # ab-entry / ab-exit
    pab = argparse.ArgumentParser(add_help=False)
    _add_common(pab)
    _add_threshold_args(pab)
    pab.add_argument("--entry-mode", choices=["breakout", "wave2_confirm", "pullback"], default=None)
    pab.add_argument("--exit-mode", choices=["fixed", "atr_stop", "wave2_stop"], default=None)
    for vary in ("entry", "exit"):
        pa = sub.add_parser(f"ab-{vary}", parents=[pab], help=f"{vary} 模式 A/B/C")
        pa.add_argument("--vary", default=vary, choices=["entry", "exit"])
        pa.set_defaults(handler=cmd_ab)

    # sweep
    ps = sub.add_parser("sweep", help="阈值网格扫描 (Round 1 ~150 组)")
    _add_common(ps)
    ps.set_defaults(handler=cmd_sweep)

    # debug-symbol
    pd_ = sub.add_parser("debug-symbol", help="单股票逐信号输出")

    # factor-combo
    pf = sub.add_parser("factor-combo", help="线性因子组合 (consolidation+vol+er+momentum)")
    _add_common(pf)
    pf.add_argument("--factor-top-pct", type=float, default=0.10, help="筛选 N% 最佳股票, 默认 0.10")
    pf.add_argument("--w-consolidation", type=float, default=0.30, help="横盘因子权重")
    pf.add_argument("--w-vol", type=float, default=0.30, help="波动率因子权重")
    pf.add_argument("--w-er", type=float, default=0.20, help="效率比因子权重")
    pf.add_argument("--w-momentum", type=float, default=0.20, help="动量因子权重")
    pf.set_defaults(handler=cmd_factor_run)

    # factor-filter
    pff = sub.add_parser("factor-filter", help="滚动窗口 + 信号评分 + Top K (walk-forward)")
    _add_common(pff)
    _add_threshold_args(pff)
    pff.add_argument("--train-months", type=int, default=24, help="训练月数")
    pff.add_argument("--step-months", type=int, default=6, help="步进月数")
    pff.add_argument("--top-k", type=int, default=5, help="每窗口选 Top K 信号")
    pff.set_defaults(handler=cmd_factor_filter)

    pd_.add_argument("symbol", help="如 000001.SZ")
    pd_.add_argument("--start", default="2020-01-01")
    pd_.add_argument("--end", default="2024-12-31")
    pd_.add_argument("--consolidation-window", type=int, default=None)
    pd_.add_argument("--range-pct", type=float, default=None)
    pd_.add_argument("--vol-short", type=int, default=None)
    pd_.add_argument("--vol-long", type=int, default=None)
    pd_.add_argument("--vol-ratio", type=float, default=None)
    pd_.add_argument("--swing-lookback", type=int, default=None)
    pd_.add_argument("--wave1-rebound-min", type=float, default=None)
    pd_.add_argument("--wave2-low-tolerance", type=float, default=None)
    pd_.add_argument("--wave2-to-entry-max", type=int, default=None)
    pd_.add_argument("--entry-buffer", type=float, default=None)
    pd_.add_argument("--atr-mult", type=float, default=None)
    pd_.add_argument("--wave2-stop-tol", type=float, default=None)
    pd_.add_argument("--max-hold", type=int, default=None)
    pd_.add_argument("--hold", default=None)
    pd_.add_argument("--entry-mode", choices=["breakout", "wave2_confirm", "pullback"], default=None)
    pd_.add_argument("--exit-mode", choices=["fixed", "atr_stop", "wave2_stop", "ath_trail"], default=None)
    pd_.add_argument("--max-waves", type=int, default=None, choices=[2, 3, 4, 5])
    pd_.add_argument("--no-vol-expand", action="store_true")
    pd_.add_argument("--dynamic-vol-quantile", type=float, default=None)
    pd_.add_argument("--min-efficiency-ratio", type=float, default=None)
    pd_.add_argument("--min-entry-volume-ratio", type=float, default=None)
    pd_.add_argument("--max-distance-to-high-60", type=float, default=None)
    pd_.add_argument("--ath-retreat-atr", type=float, default=None)
    pd_.add_argument("--min-listing-days", type=int, default=None)
    pd_.add_argument("--skip-limit-up", action="store_true")
    pd_.add_argument("--index-code", default=None)
    pd_.add_argument("--index-days", type=int, default=None)
    pd_.add_argument("--index-ret-min", type=float, default=None)
    pd_.set_defaults(handler=cmd_debug_symbol)

    args = ap.parse_args()
    return int(args.handler(args) or 0)


if __name__ == "__main__":
    sys.exit(main())

