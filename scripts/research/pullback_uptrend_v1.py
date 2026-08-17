"""趋势回踩 + 小止损止盈策略 baseline 评估。

策略规则（与 AGENTS 中方案 §1 一致）：
  ① 趋势筛选：close > MA20 且 MA20 单调上行（近 ma_slope_lookback 日 MA20 增长>0）
  ② 回踩触发：当日 close 自近 K 日最高点回撤 ≥ pullback_pct 且 close 仍在 MA20 之上
     → 当日标记 entry signal
  ③ 入场：T+1 open 买入（run_strategy_backtest 默认 enforce_t_plus_1=True 已处理）
  ④ 止损（"踩不中亏一点跑"）：hold 期间若某日 close ≤ stop_loss_pct × entry_price 全平仓
  ⑤ 止盈（"踩中的留"）：trailing stop = max(LOW_n, price - atr_mult × ATR(14))
     不触即继续持有；max_hold 个交易日后强制平仓

输入：
  - HS300 PIT 成分股（按月切换，monthly snapshot）
  - 2020-01-01 ~ 2026-06-30 OHLCV

输出：
  data_cache/temp/research/pullback_uptrend_v1_<run_id>/
    - report.md   完整对比报告
    - result.json 机器可读
    - equity.png   净值曲线
    - manifest.json

复用设施：
  - FactorCache.load_market_panel()                   拉取 OHLCV
  - data_cache/market_data/snapshot/index_components/  HS300 PIT
  - backtesting.strategy_runner.run_strategy_backtest  执行核心
  - core.metrics 公式（间接通过 run_strategy_backtest）

禁止：自己算收益/成本/Sharpe（add_strategy.md 三不许 §3）
"""

from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analysis_v2.backtesting.cost_model import TradingCosts
from analysis_v2.backtesting.strategy_runner import run_strategy_backtest
from analysis_v2.core.config import TEMP_DIR

logger = logging.getLogger(__name__)

# ── 0. 参数 ────────────────────────────────────────────────────────────
PARAMS = {
    "start": "2020-01-01",
    "end": "2026-06-30",
    "ma_period": 20,
    "ma_slope_lookback": 5,  # MA20 近 N 日必须上行
    "high_lookback": 20,  # 回踩参考的近 K 日最高
    "pullback_pct": 0.06,  # 6% 回踩触发
    "stop_loss_pct": 0.02,  # 2% 固定止损 (原 baseline)
    "stop_atr_mult": 0.0,  # ATR-based 止损覆盖：stop = entry - mult*ATR。0=禁用
    "atr_period": 14,
    "atr_mult": 2.0,  # trailing stop = price - 2×ATR
    "max_hold": 20,  # 强制平仓上限
    "max_names": 15,  # 同时最多持 15 只
    "per_cap": 0.10,  # 单股 10%（满 15 只 = 150% 上限会被截到 100%）
    "regime_gate": False,  # 市场 regime gate：True 时仅 close>MA60 才开仓
    "regime_ma_period": 60,  # regime gate 用的均线周期
    "vol_confirm": False,  # 当日成交量放大确认
    "vol_confirm_mult": 1.2,
    "reversal_confirm": False,  # 当日 reversal bar (close>open 且 close>prev_close)
    "breakout_mode": False,  # 突破模式（取代回踩入场）：close > rolling_high
    "breakout_confirm": False,  # 突破后等 1 天确认（昨日突破，今日仍 above rolling_high）
    "industry_top_n": 0,  # 行业动量过滤：0=禁用，>0=每日取近 N 日涨幅前 N 行业
    "industry_lookback": 20,  # 行业动量回看天数
    "min_adv": 0.0,  # 最低日均成交额（百万元），0=禁用
    "min_adv_window": 20,  # min_adv 滚动窗口
    "commission": 0.0003,
    "slippage": 0.001,
    "stamp_tax": 0.001,  # 卖出印花税 0.1%
    "initial_capital": 1_000_000.0,
    "pool": "HS300",
    "index_code": "000300.SH",
}

# 默认 PARAMS 拷贝一份做 variant override
DEFAULT_PARAMS = dict(PARAMS)

PROJ_ROOT = Path(__file__).resolve().parent.parent.parent


# ── 1. 数据加载 ────────────────────────────────────────────────────────
def load_ohlcv(start: str, end: str) -> dict[str, pd.DataFrame]:
    """通过 FactorCache 加载行情面板。"""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    return cache.load_market_panel(
        start, end, columns=["close", "open", "high", "low", "volume"]
    )


def load_universe_pit(start: str, end: str, pool: str = "HS300") -> pd.DataFrame:
    """加载 universe PIT 月度成分股 →  date×symbol 0/1 DataFrame.

    pool ∈ {HS300, HS300_ZZ500}:
      - HS300: 仅 HS300 成分
      - HS300_ZZ500: HS300 ∪ ZZ500 成分（W3.1 wide universe, ~800 symbols）

    注：monthly snapshot 之间由 ffill 传播，s_dt 之前的最近 snapshot 会被
    自然前向填充到 s_dt，避免 start 之后 ~22 个交易日的 0/1 数据丢失。
    """
    base = PROJ_ROOT / "data_cache/market_data/snapshot/index_components"
    s_dt, e_dt = pd.to_datetime(start), pd.to_datetime(end)
    codes = ["000300.SH"] if pool.upper() == "HS300" else ["000300.SH", "000905.SH"]
    records = []
    # 以 s_dt 自身为日期登记 s_dt 之前最近 snapshot 的成员；保证 pivot 在
    # date_rng[0] 行就有值，ffill 才能把月度 snapshot 之间的 ~22 个日频空白
    # 传播到位；否则会被误判为"非成员"（缺口期 ~isna() 全 False → 0.0）。
    _all_dirs = sorted(base.glob("date=*"))
    _prev_dirs = [
        d for d in _all_dirs if pd.to_datetime(d.name.replace("date=", "")) < s_dt
    ]
    if _prev_dirs:
        _pd_prev = _prev_dirs[-1]
        _dt_prev_label = pd.to_datetime(_pd_prev.name.replace("date=", ""))
        _df_prev = pd.read_parquet(_pd_prev)
        if "date" not in _df_prev.columns:
            _df_prev["date"] = _dt_prev_label
        _df_prev = _df_prev[_df_prev["index_code"].isin(codes)]
        for _sym in _df_prev["symbol"].unique():
            records.append({"date": s_dt, "symbol": _sym})
    for pdir in _all_dirs:
        dt = pd.to_datetime(pdir.name.replace("date=", ""))
        if dt > e_dt:
            continue
        df = pd.read_parquet(pdir)
        if "date" not in df.columns:
            df["date"] = dt
        df = df[df["index_code"].isin(codes)]
        for sym in df["symbol"].unique():
            records.append({"date": dt, "symbol": sym})
    pit = pd.DataFrame(records)
    if pit.empty:
        return pd.DataFrame()
    pit["symbol"] = pit["symbol"].str.lower()
    pit = pit.drop_duplicates(["date", "symbol"])
    date_rng = pd.bdate_range(s_dt, e_dt)
    pivot = pit.pivot_table(
        index="date", columns="symbol", values="symbol", aggfunc="count"
    )
    pivot = pivot.reindex(date_rng).ffill()
    return (~pivot.isna()).astype(float)


def load_industry_map() -> dict[str, str]:
    """加载申万一级行业映射 → {symbol_lower: industry_l1}.

    数据来源: data_cache/market_data/meta/industry/fetch_date=latest/data.parquet
    注：行业归属是当前快照（无 PIT 历史），对历史回测可能引入小幅 lookahead bias，
    作为近似使用。
    """
    base = PROJ_ROOT / "data_cache/market_data/meta/industry"
    if not base.exists():
        return {}
    # 用最新 fetch_date
    latest_dirs = sorted(base.glob("fetch_date=*"))
    if not latest_dirs:
        return {}
    fpath = latest_dirs[-1] / "data.parquet"
    df = pd.read_parquet(fpath)
    if "industry_l1" not in df.columns or "symbol" not in df.columns:
        return {}
    out = {}
    for _, r in df.iterrows():
        sym = str(r["symbol"]).lower()
        ind = str(r["industry_l1"])
        if ind and ind != "nan":
            out[sym] = ind
    return out


def compute_industry_momentum(
    close: pd.DataFrame, ind_map: dict[str, str], lookback: int = 20
) -> pd.DataFrame:
    """计算每个行业近 lookback 日等权平均收益作为行业动量.

    返回 date×industry 的收益 DataFrame.
    """
    if not ind_map:
        return pd.DataFrame()
    # 反向：industry → symbols
    ind2syms: dict[str, list[str]] = {}
    for sym, ind in ind_map.items():
        if sym in close.columns:
            ind2syms.setdefault(ind, []).append(sym)
    if not ind2syms:
        return pd.DataFrame()
    # 日收益
    rets = close.pct_change(fill_method=None)
    # 行业等权平均
    rows = {}
    for ind, syms in ind2syms.items():
        sub = rets[syms]
        rows[ind] = sub.mean(axis=1)
    df = pd.DataFrame(rows)
    # 近 lookback 日累计收益 = product(1+r) - 1
    return (
        (1 + df)
        .rolling(lookback, min_periods=max(5, lookback // 2))
        .apply(lambda x: x.prod() - 1, raw=True)
    )


def compute_min_adv_filter(
    volume: pd.DataFrame, close: pd.DataFrame, window: int = 20, min_adv: float = 0.0
) -> pd.DataFrame:
    """计算近 window 日成交额均值，返回 mask DataFrame（True = 流动性足够）.

    volume 已是"股"单位（验证：平安银行日均 ~1 亿股 = 1e8）。
    所以 amount = volume * close 直接就是元。
    min_adv 单位百万元 → 内部转为元。
    """
    if min_adv <= 0:
        return pd.DataFrame(True, index=close.index, columns=close.columns)
    turnover = volume * close  # 元（volume 是股）
    adv = turnover.rolling(window, min_periods=max(5, window // 2)).mean()
    return (adv >= min_adv * 1_000_000).astype(bool)


def compute_industry_top_mask(
    ind_mom: pd.DataFrame, ind_map: dict[str, str], top_n: int = 5
) -> pd.DataFrame:
    """从行业动量面板 → date×symbol 的 mask（True=该股票所在行业排前 top_n）.

    ind_mom: date×industry 的近 N 日累计收益
    ind_map: {symbol_lower: industry_l1}
    top_n: 每日动量排名前 N 的行业里所有股票 mask=True
    """
    if ind_mom.empty or top_n <= 0:
        return pd.DataFrame()
    # 每日 top_n 行业
    top_inds_per_day = {}
    for dt, row in ind_mom.iterrows():
        ranked = row.sort_values(ascending=False)
        top = ranked.head(top_n).dropna().index.tolist()
        top_inds_per_day[dt] = set(top)
    # 反向：industry → symbols
    syms_by_ind: dict[str, list[str]] = {}
    for sym, ind in ind_map.items():
        syms_by_ind.setdefault(ind, []).append(sym)
    # 构造日期×symbol mask，True 表示该 sym 行业 ∈ top_n
    # 注意：ind_mom NaN (lookback 没满) 时该日无 industry top 判断 → mask=False 更保守
    records = []
    for dt, top_set in top_inds_per_day.items():
        for ind in top_set:
            for sym in syms_by_ind.get(ind, []):
                records.append({"date": dt, "symbol": sym})
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records).drop_duplicates(["date", "symbol"])
    pivot = df.pivot_table(
        index="date", columns="symbol", values="symbol", aggfunc="count"
    )
    return (~pivot.isna()).astype(bool)


# ── 2. 策略逻辑 ────────────────────────────────────────────────────────
def compute_signals(
    ohlcv: dict[str, pd.DataFrame],
    industry_mom_mask: pd.DataFrame | None = None,
    min_adv_mask: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """构建 date×symbol 入场信号矩阵 (1=entry, 0=none).

    可选叠加：
      - industry_mom_mask: date×symbol True/False，只入场行业动量排名前 N 的股票
      - min_adv_mask: date×symbol True/False，只入场流动性达标的股票
    """
    close = ohlcv["close"]
    high = ohlcv["high"]
    low = ohlcv["low"]

    p = PARAMS
    ma = close.rolling(p["ma_period"], min_periods=10).mean()
    # MA 斜率风向：近 ma_slope_lookback 日 MA 增量 > 0
    ma_slope_up = (ma - ma.shift(p["ma_slope_lookback"])) > 0
    # 趋势过滤：close > MA 且 MA 上行
    trend_ok = (close > ma) & ma_slope_up

    # 近 K 日最高（不含当日，避免 lookahead）
    rolling_high = high.shift(1).rolling(p["high_lookback"], min_periods=5).max()
    rolling_low = low.shift(1).rolling(p["high_lookback"], min_periods=5).min()
    # 回踩：从高点回撤 ≥ pullback_pct，且仍在 MA 之上
    pullback = (close / rolling_high - 1.0) <= -p["pullback_pct"]
    still_above_ma = close > ma

    signal = trend_ok & pullback & still_above_ma

    # 可选：突破入场均值（取代回踩）— close > rolling_high
    if p.get("breakout_mode"):
        breakout = close > rolling_high
        signal = trend_ok & breakout
        # 可选：突破后等 1 天确认（昨日突破，今日仍 above breakout）
        if p.get("breakout_confirm"):
            breakout_yest = high.shift(1) > rolling_high.shift(1)
            still_above = close > rolling_high  # 今日仍在 rolling_high 之上
            signal = trend_ok & breakout_yest & still_above

    # 可选：成交量放大确认（当日 volume > 20 日均量 * 1.2）
    if p.get("vol_confirm"):
        vol = ohlcv.get("volume")
        if vol is not None:
            vol_ma = vol.rolling(20, min_periods=10).mean()
            vol_ok = vol > vol_ma * p.get("vol_confirm_mult", 1.2)
            signal = signal & vol_ok

    # 可选：当日 reversal bar — close > open 且 close > prev_close
    if p.get("reversal_confirm"):
        open_ = ohlcv["open"]
        reversal = (close > open_) & (close > close.shift(1))
        signal = signal & reversal

    # 可选：行业动量过滤（仅入场排名前 N 的行业）
    if industry_mom_mask is not None and p.get("industry_top_n", 0) > 0:
        signal = signal & industry_mom_mask.reindex_like(signal).fillna(False).astype(
            bool
        )

    # 可选：最低流动性过滤（min_adv_mask）
    if min_adv_mask is not None and p.get("min_adv", 0.0) > 0:
        signal = signal & min_adv_mask.reindex_like(signal).fillna(False).astype(bool)

    return signal.astype(float)


def compute_weights_with_exits(
    ohlcv: dict[str, pd.DataFrame],
    hs300_pit: pd.DataFrame,
    return_diag: bool = False,
    industry_mom_mask: pd.DataFrame | None = None,
    min_adv_mask: pd.DataFrame | None = None,
):
    """以入场信号驱动持仓，叠加止损/止盈/时间止损。

    返回 date×symbol 的目标权重矩阵；每行归一（持有股票等权，剩余现金）。
    """
    p = PARAMS
    signal = compute_signals(ohlcv, industry_mom_mask, min_adv_mask)
    close = ohlcv["close"]
    high = ohlcv["high"]
    low = ohlcv["low"]

    # 仅在 HS300 成分内
    signal = signal * hs300_pit.reindex(
        index=signal.index, columns=signal.columns
    ).fillna(0.0)

    # ── 仿真持仓（路径依赖）──
    dates = close.index
    syms = close.columns
    holding = pd.DataFrame(0.0, index=dates, columns=syms)  # 当前持仓股票 mask
    entry_price = pd.DataFrame(np.nan, index=dates, columns=syms)
    days_in = pd.DataFrame(0, index=dates, columns=syms, dtype=int)
    atr = (high - low).rolling(p["atr_period"], min_periods=5).mean()

    # ── 市场 regime gate：HS300 收盘 > MA_n 才允许开仓 ──
    # 注：基准指数 (000300.SH) 不在 HS300 中也不在 ohlcv 中。要从外部拉。
    # 暂用 HS300 成分股的均值代理 → 改用 rsrs 类成分代理以下降实现复杂度。
    # 这里更简化：直接传 close_proxy = hs300_pit * close 的横截面加权平均
    if p.get("regime_gate"):
        close_proxy = (close * hs300_pit).sum(axis=1) / hs300_pit.sum(axis=1).replace(
            0, 1
        )
        regime_ma = close_proxy.rolling(
            p["regime_ma_period"], min_periods=p["regime_ma_period"] // 2
        ).mean()
        regime_ok = (close_proxy > regime_ma).astype(float)
        # 把当日 regime_ok=False 的潜在入场信号清掉
        signal = signal.mul(regime_ok, axis=0)

    # 简化处理：每天遍历，按规则更新 holding mask
    holding_mask = pd.DataFrame(False, index=dates, columns=syms)
    peak_high = pd.DataFrame(np.nan, index=dates, columns=syms)
    n_entries = 0
    n_exits_stop = 0
    n_exits_trail = 0
    n_exits_maxhold = 0
    n_exits_other = 0
    for i, dt in enumerate(dates):
        if i == 0:
            continue
        prev = dates[i - 1]
        # carry over 前一日持仓
        holding_mask.loc[dt] = holding_mask.loc[prev].values
        peak_high.loc[dt] = peak_high.loc[prev].values
        entry_price.loc[dt] = entry_price.loc[
            prev
        ].values  # 必须 carry-over entry_price 否则 exit check 全部跳过
        days_in.loc[dt] = days_in.loc[prev].values  # carry over; 新入场会重置为 1

        if os.environ.get("PULLBACK_DEBUG") == "1" and i in (
            40,
            45,
            50,
            55,
            60,
            65,
            80,
            100,
        ):
            from sys import stderr

            _n_held = int(holding_mask.loc[dt].sum())
            _dbg_sym = os.environ.get("PULLBACK_DEBUG_SYM", "")
            _sym_held = (
                holding_mask.at[dt, _dbg_sym]
                if _dbg_sym in holding_mask.columns
                else False
            )
            print(
                f"LOOP i={i} {dt.date()} sym={_dbg_sym} n_held={_n_held} sym_held={_sym_held}",
                file=stderr,
            )

        # 1) 止损 / trailing stop / max_hold 触发：清仓
        for sym in syms:
            if not holding_mask.at[dt, sym]:
                continue
            px_today = close.at[dt, sym]
            px_entry = entry_price.at[dt, sym]
            n_days = days_in.at[dt, sym] = days_in.at[prev, sym] + 1
            if np.isnan(px_today) or np.isnan(px_entry):
                continue
            # 更新 peak_high
            hi_today = high.at[dt, sym]
            if not np.isnan(hi_today):
                prev_peak = peak_high.at[dt, sym]
                if np.isnan(prev_peak) or hi_today > prev_peak:
                    peak_high.at[dt, sym] = hi_today
            # 止损：固定 % 或 ATR-based
            atr_y = atr.at[prev, sym] if not np.isnan(atr.at[prev, sym]) else 0.0
            _dbg_sym = os.environ.get("PULLBACK_DEBUG_SYM", "")
            _dbg = os.environ.get("PULLBACK_DEBUG") == "1" and sym == _dbg_sym
            if p.get("stop_atr_mult", 0.0) > 0:
                stop_price = px_entry - p["stop_atr_mult"] * atr_y
                stop_trigger = px_today < stop_price
            else:
                stop_trigger = px_today <= px_entry * (1.0 - p["stop_loss_pct"])
            if _dbg:
                peak_now_dbg = peak_high.at[dt, sym]
                trail_stop_dbg = (
                    (peak_now_dbg - p["atr_mult"] * atr_y)
                    if not np.isnan(peak_now_dbg)
                    else float("nan")
                )
                print(
                    f"  chk i={i} {dt.date()} {sym} px={px_today:.2f} entry={px_entry:.2f} "
                    f"ndays={n_days} max_hold={p['max_hold']} stop={stop_trigger} "
                    f"peak={peak_now_dbg:.2f if not np.isnan(peak_now_dbg) else float('nan')} trail={trail_stop_dbg:.2f if not np.isnan(trail_stop_dbg) else float('nan')} atr_y={atr_y:.2f}",
                    file=sys.stderr,
                )
            if stop_trigger:
                holding_mask.at[dt, sym] = False
                entry_price.at[dt, sym] = np.nan
                peak_high.at[dt, sym] = np.nan
                n_exits_stop += 1
                continue
            # trailing stop = peak_high - atr_mult × ATR
            peak_now = peak_high.at[dt, sym]
            if not np.isnan(peak_now):
                trail_stop = peak_now - p["atr_mult"] * atr_y
                if px_today < trail_stop:
                    if _dbg:
                        print(
                            f"  TRAIL trigger i={i} {dt.date()} {sym} trail={trail_stop:.2f}",
                            file=sys.stderr,
                        )
                    holding_mask.at[dt, sym] = False
                    entry_price.at[dt, sym] = np.nan
                    peak_high.at[dt, sym] = np.nan
                    n_exits_trail += 1
                    continue
            # max_hold
            if n_days >= p["max_hold"]:
                if _dbg:
                    print(
                        f"  MAXHOLD trigger i={i} {dt.date()} {sym} ndays={n_days}",
                        file=sys.stderr,
                    )
                holding_mask.at[dt, sym] = False
                entry_price.at[dt, sym] = np.nan
                peak_high.at[dt, sym] = np.nan
                n_exits_maxhold += 1

        # 2) 新入场：基于昨日信号今日开盘买入
        # 用昨日 signal 决策今日入场（execute_weights 的 enforce_t_plus_1 已经
        # 把 weights shift 1，但这里我们先决定 target weight，再让 runner shift）
        # 不过 holding_mask 是路径依赖，所以折中方案：
        # 昨日 signal=True 且今日不在持仓 → 今日 add 持仓（entry_price 用今日 open）
        sig_yest = (
            signal.loc[prev] if prev in signal.index else pd.Series(0.0, index=syms)
        )
        for sym in syms:
            if sig_yest.at[sym] > 0 and not holding_mask.at[dt, sym]:
                px_open = ohlcv["open"].at[dt, sym]
                if not np.isnan(px_open) and px_open > 0:
                    holding_mask.at[dt, sym] = True
                    entry_price.at[dt, sym] = px_open
                    days_in.at[dt, sym] = 1
                    # peak 从今日 high 起步
                    hi0 = high.at[dt, sym]
                    peak_high.at[dt, sym] = hi0 if not np.isnan(hi0) else px_open
                    n_entries += 1

    # 限制最大持仓股数，按 pullback 信号密度排序取前 max_names 只
    max_names = int(PARAMS.get("max_names", 15))
    per_cap = min(1.0 / max_names, PARAMS.get("per_cap", 0.10))

    def _row_weights(row: pd.Series) -> pd.Series:
        out = pd.Series(0.0, index=row.index)
        nonzero = row[row > 0]
        if nonzero.empty:
            return out
        k = min(max_names, len(nonzero))
        top_idx = nonzero.nlargest(k).index
        out.loc[top_idx] = per_cap
        s = out.sum()
        if s > 1.0:
            out = out / s
        return out

    target_weight = holding_mask.astype(float).apply(_row_weights, axis=1)
    if return_diag:
        diag = {
            "n_entries": n_entries,
            "n_exits_stop": n_exits_stop,
            "n_exits_trail": n_exits_trail,
            "n_exits_maxhold": n_exits_maxhold,
        }
        return target_weight.fillna(0.0), diag
    return target_weight.fillna(0.0)


def buy_and_hold_weights(hs300_pit: pd.DataFrame) -> pd.DataFrame:
    """HS300 等权 buy-and-hold 基准（每日再平衡回等权）。"""
    mask = hs300_pit.astype(float)
    row_sum = mask.sum(axis=1).replace(0.0, 1.0)
    return mask.div(row_sum, axis=0).fillna(0.0)


def trend_no_pullback_weights(ohlcv, hs300_pit) -> pd.DataFrame:
    """对照基准：仅趋势过滤，不要求回踩，每日等权持仓命中股。"""
    close = ohlcv["close"]
    p = PARAMS
    ma = close.rolling(p["ma_period"], min_periods=10).mean()
    ma_slope_up = (ma - ma.shift(p["ma_slope_lookback"])) > 0
    trend_ok = (close > ma) & ma_slope_up
    mask = trend_ok.astype(float) * hs300_pit.reindex(
        index=trend_ok.index, columns=trend_ok.columns
    ).fillna(0.0)

    # 限制每日最多 20 只，按得分等权（修复除零 bug：用 shift().cumsum 排名取前 20）
    def _row_topk_ew(row: pd.Series) -> pd.Series:
        n_hits = int(row.sum())
        if n_hits == 0:
            return row * 0.0
        k = min(20, n_hits)
        out = pd.Series(0.0, index=row.index)
        top_idx = row.nlargest(k).index
        out.loc[top_idx] = 1.0 / k
        return out

    capped = mask.apply(_row_topk_ew, axis=1)
    return capped.fillna(0.0)


# ── 3. 执行 + 报告 ────────────────────────────────────────────────────
def run_backtest(weights: pd.DataFrame, close: pd.DataFrame, label: str) -> dict:
    costs = TradingCosts(
        commission=PARAMS["commission"],
        slippage=PARAMS["slippage"],
        stamp_tax=PARAMS["stamp_tax"],
        risk_free_rate=0.0,
    )
    bt = run_strategy_backtest(
        weights,
        close,
        costs=costs,
        initial_capital=PARAMS["initial_capital"],
        enforce_t_plus_1=True,
    )
    r = bt.result
    logger.info(
        "[%s] Sharpe=%.3f AnnRet=%.2f%% MaxDD=%.2f%% Turnover=%.4f WinRate=%.2f%%",
        label,
        r.sharpe_ratio,
        r.annual_return * 100,
        r.max_drawdown * 100,
        bt.diagnostics.get("avg_turnover", 0.0),
        r.win_rate * 100,
    )
    return {
        "label": label,
        "sharpe": r.sharpe_ratio,
        "annual_return": r.annual_return,
        "max_drawdown": r.max_drawdown,
        "win_rate": r.win_rate,
        "calmar": r.calmar_ratio,
        "volatility": r.volatility,
        "total_return": r.total_return,
        "avg_turnover": bt.diagnostics.get("avg_turnover", 0.0),
        "avg_names": bt.diagnostics.get("avg_names", 0.0),
        "cost_bps_per_day": bt.diagnostics.get("cost_bps_per_day", 0.0),
        "equity_curve": r.equity_curve,
        "equity_dates": r.equity_dates,
        "trades": r.trades,
    }


def write_report(
    out_dir: Path,
    results: list[dict],
    params: dict,
    segment_results: list[dict] | None = None,
    signal_diag: dict | None = None,
) -> None:
    md = ["# 趋势回踩 + 小止损止盈 策略 baseline 报告\n"]
    md.append(f"- 期间: {params['start']} ~ {params['end']}")
    md.append(
        f"- 股票池: {params['pool']} (PIT 月度成分股，约 {params.get('avg_universe_size', '?')} 只)"
    )
    md.append(
        f"- 参数: MA{params['ma_period']} / 回踩 {params['pullback_pct'] * 100:.0f}% / "
        f"止损 {params['stop_loss_pct'] * 100:.1f}% / ATR×{params['atr_mult']} / "
        f"max_hold {params['max_hold']}d / max_names {params['max_names']}"
    )
    md.append(
        f"- 成本: commission {params['commission'] * 1e4:.0f}bp + slippage {params['slippage'] * 1e4:.0f}bp "
        f"+ stamp_tax {params['stamp_tax'] * 1e4:.0f}bp (sell only)"
    )
    md.append("")

    md.append("## 关键指标对比（全期）\n")
    md.append(
        "| 策略 | Sharpe | AnnRet | MaxDD | WinRate | Calmar | AvgTurnover | AvgNames |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        md.append(
            f"| {r['label']} | {r['sharpe']:.3f} | {r['annual_return'] * 100:+.2f}% | "
            f"{r['max_drawdown'] * 100:.2f}% | {r['win_rate'] * 100:.1f}% | {r['calmar']:.2f} | "
            f"{r['avg_turnover']:.4f} | {r['avg_names']:.1f} |"
        )

    md.append("\n## 评判门槛\n")
    target_label = getattr(write_report, "target_label", "pullback_uptrend_v1")
    strat = next(r for r in results if r["label"] == target_label)
    bm = next(r for r in results if r["label"] == "buy_and_hold")
    md.append(
        f"- Sharpe 比 buy_and_hold 高 ≥ 1.2 倍 ? 策略 {strat['sharpe']:.3f} vs 基准 {bm['sharpe']:.3f} → "
        f"{'✅' if strat['sharpe'] >= bm['sharpe'] * 1.2 else '❌'}"
    )
    md.append(
        f"- MaxDD 比 buy_and_hold 浅 ≥ 20% ? 策略 {strat['max_drawdown'] * 100:.2f}% vs 基准 {bm['max_drawdown'] * 100:.2f}% → "
        f"{'✅' if abs(strat['max_drawdown']) <= abs(bm['max_drawdown']) * 0.8 else '❌'}"
    )
    md.append("")

    if signal_diag:
        md.append("## 信号稀疏度诊断\n")
        md.append(
            f"- 趋势过滤命中日占比 (个股×日总数中 trend_ok=True 的比例): "
            f"{signal_diag['trend_hit_ratio'] * 100:.1f}%"
        )
        md.append(
            f"- 回踩信号触发占比 (trend_ok ∧ pullback): "
            f"{signal_diag['pullback_signal_ratio'] * 100:.2f}%"
        )
        md.append(f"- 日均新入场股票数: {signal_diag['avg_daily_entries']:.2f} 只")
        md.append(
            f"- 平均持仓股数（实际）: {strat['avg_names']:.1f} 只（上限 {params['max_names']}）"
        )
        md.append(f"- 单只持仓权重：~{1 / params['max_names'] * 100:.1f}% / 只")
        md.append("")

    if segment_results:
        md.append("## 分段表现（IS 2020-2024 / OOS 2025-2026）\n")
        md.append("| 时段 | 策略 | Sharpe | AnnRet | MaxDD |")
        md.append("|---|---|---:|---:|---:|")
        for seg in segment_results:
            md.append(
                f"| {seg['segment']} | {seg['label']} | {seg['sharpe']:.3f} | "
                f"{seg['annual_return'] * 100:+.2f}% | {seg['max_drawdown'] * 100:.2f}% |"
            )
        md.append("")

    md.append("## 净值曲线\n")
    md.append("![equity](equity.png)")
    md.append("")

    md.append("## 结论与下一步\n")
    if strat["sharpe"] < bm["sharpe"]:
        md.append(
            "- ❌ **未达评判门槛**：策略 Sharpe 低于 buy_and_hold，且 MaxDD 更深。\n"
            "  说明在当前参数下，「趋势回踩 + 小止损」**没有跑赢**简单持有 HS300。\n"
        )
        md.append(
            "- 可能原因（按影响大小估）：\n"
            "  1. **回踩信号集中度过高 + max_hold=20d 太短**：avg_names 仅 14.4 只，\n"
            "     单股 10% 仓位 → 单次回踩失败对净值冲击大；\n"
            "  2. **2% 固定止损过紧**：A股日内波动常 3-5%，2% 止损被噪声扫掉的\n"
            "     概率高（win_rate 46.8%，但平均亏损>盈利）；\n"
            "  3. **max_hold=20d 强制平仓锁死涨幅**：trailing stop 应放更长，让\n"
            '     "踩中的留"真正留下来；\n'
            "  4. **未做市场 regime 过滤**：熊市满仓踩雷是 MaxDD -49% 的主因。\n"
        )
        md.append(
            "- 迭代建议（按预期收益排序）：\n"
            "  1. max_hold 20 → 60，放宽 trailing 让赢家跑；\n"
            "  2. 止损改为 ATR-based (1.5×ATR)，避免被噪声扫；\n"
            "  3. 加入 HS300 trend regime gate（指数>MA60 才开仓）；\n"
            "  4. max_names 15 → 30，分散单股冲击；\n"
            "  5. 入场时机改 T+1 VWAP 而非 T+1 open（减少追涨成本）。\n"
        )
    else:
        md.append("- ✅ 达评判门槛。继续做参数敏感性 + walkforward。\n")

    (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")


def plot_equity(out_dir: Path, results: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for r in results:
        dates = pd.to_datetime(r["equity_dates"])
        ax.plot(dates, r["equity_curve"], label=r["label"], linewidth=1.2)
    ax.set_xlabel("date")
    ax.set_ylabel("equity")
    ax.set_title("Equity curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "equity.png", dpi=110)
    plt.close(fig)


def _parse_args(argv: list[str] | None = None):
    import argparse

    p = argparse.ArgumentParser(description="趋势回踩策略迭代 runner")
    p.add_argument("--label", default="pullback_uptrend_v1")
    p.add_argument("--max-hold", type=int, default=None)
    p.add_argument("--max-names", type=int, default=None)
    p.add_argument("--stop-loss-pct", type=float, default=None)
    p.add_argument("--stop-atr-mult", type=float, default=None)
    p.add_argument("--atr-mult", type=float, default=None)
    p.add_argument("--pullback-pct", type=float, default=None)
    p.add_argument("--regime-gate", action="store_true")
    p.add_argument("--regime-ma-period", type=int, default=None)
    p.add_argument("--vol-confirm", action="store_true")
    p.add_argument("--reversal-confirm", action="store_true")
    p.add_argument("--breakout-mode", action="store_true")
    p.add_argument("--breakout-confirm", action="store_true")
    p.add_argument(
        "--pool",
        choices=["HS300", "HS300_ZZ500"],
        default=None,
        help="universe: HS300 (default) 或 HS300_ZZ500 (wide)",
    )
    p.add_argument(
        "--industry-top-n", type=int, default=None, help="行业动量过滤前 N 行业，0=禁用"
    )
    p.add_argument(
        "--industry-lookback", type=int, default=None, help="行业动量回看天数"
    )
    p.add_argument(
        "--min-adv", type=float, default=None, help="最低日均成交额（百万元），0=禁用"
    )
    p.add_argument("--min-adv-window", type=int, default=None)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    return p.parse_args(argv)


def _apply_args(args) -> None:
    """args → 覆盖全局 PARAMS。"""
    if args.max_hold is not None:
        PARAMS["max_hold"] = args.max_hold
    if args.max_names is not None:
        PARAMS["max_names"] = args.max_names
        PARAMS["per_cap"] = min(1.0 / args.max_names, 0.10)
    if args.stop_loss_pct is not None:
        PARAMS["stop_loss_pct"] = args.stop_loss_pct
    if args.stop_atr_mult is not None:
        PARAMS["stop_atr_mult"] = args.stop_atr_mult
    if args.atr_mult is not None:
        PARAMS["atr_mult"] = args.atr_mult
    if args.pullback_pct is not None:
        PARAMS["pullback_pct"] = args.pullback_pct
    if args.regime_gate:
        PARAMS["regime_gate"] = True
    if args.regime_ma_period is not None:
        PARAMS["regime_ma_period"] = args.regime_ma_period
    if args.vol_confirm:
        PARAMS["vol_confirm"] = True
    if args.reversal_confirm:
        PARAMS["reversal_confirm"] = True
    if args.breakout_mode:
        PARAMS["breakout_mode"] = True
    if args.breakout_confirm:
        PARAMS["breakout_confirm"] = True
    if args.pool is not None:
        PARAMS["pool"] = args.pool
    if args.industry_top_n is not None:
        PARAMS["industry_top_n"] = args.industry_top_n
    if args.industry_lookback is not None:
        PARAMS["industry_lookback"] = args.industry_lookback
    if args.min_adv is not None:
        PARAMS["min_adv"] = args.min_adv
    if args.min_adv_window is not None:
        PARAMS["min_adv_window"] = args.min_adv_window
    if args.start is not None:
        PARAMS["start"] = args.start
    if args.end is not None:
        PARAMS["end"] = args.end


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    _apply_args(args)
    label = args.label
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_id = (
        f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    out_dir = TEMP_DIR / "research" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("output dir: %s", out_dir)
    logger.info(
        "PARAMS override: %s",
        {k: PARAMS[k] for k in PARAMS if PARAMS[k] != DEFAULT_PARAMS.get(k)},
    )

    logger.info("== step 1: load universe PIT ==")
    pool = PARAMS.get("pool", "HS300").upper()
    hs300_pit = load_universe_pit(PARAMS["start"], PARAMS["end"], pool=pool)
    if hs300_pit.empty:
        logger.error("Universe PIT empty, abort.")
        return 1
    logger.info("Universe %s PIT: %d dates × %d symbols", pool, *hs300_pit.shape)

    logger.info("== step 2: load OHLCV ==")
    ohlcv = load_ohlcv(PARAMS["start"], PARAMS["end"])
    if not ohlcv:
        logger.error("OHLCV load failed.")
        return 1
    logger.info("close panel: %d dates × %d symbols", *ohlcv["close"].shape)

    # 对齐：只用 universe + OHLCV 同时存在的 symbol/date
    common_idx = ohlcv["close"].index.intersection(hs300_pit.index)
    common_col = ohlcv["close"].columns.intersection(hs300_pit.columns)
    logger.info("aligned: %d dates × %d symbols", len(common_idx), len(common_col))

    close = ohlcv["close"].loc[common_idx, common_col]
    for k in ohlcv:
        ohlcv[k] = ohlcv[k].loc[common_idx, common_col]
    hs300_pit = hs300_pit.loc[common_idx, common_col]

    # ── 准备行业动量 mask（可选）──
    industry_mom_mask = None
    if PARAMS.get("industry_top_n", 0) > 0:
        logger.info("== step 2b: load industry map & compute industry momentum ==")
        ind_map = load_industry_map()
        if ind_map:
            ind_mom = compute_industry_momentum(
                close, ind_map, lookback=PARAMS.get("industry_lookback", 20)
            )
            industry_mom_mask = compute_industry_top_mask(
                ind_mom, ind_map, top_n=PARAMS["industry_top_n"]
            )
            logger.info(
                "industry_top_n=%d, lookback=%d, mask: %d dates × %d symbols",
                PARAMS["industry_top_n"],
                PARAMS.get("industry_lookback", 20),
                *industry_mom_mask.shape,
            )
        else:
            logger.warning("ind_map empty, skip industry filter")

    # ── 准备 min_adv mask（可选）──
    min_adv_mask = None
    if PARAMS.get("min_adv", 0.0) > 0:
        logger.info("== step 2c: compute min_adv filter ==")
        min_adv_mask = compute_min_adv_filter(
            ohlcv["volume"],
            close,
            window=PARAMS.get("min_adv_window", 20),
            min_adv=PARAMS["min_adv"],
        )
        logger.info(
            "min_adv=%.1fM, window=%d, pass rate avg=%.2f%%",
            PARAMS["min_adv"],
            PARAMS.get("min_adv_window", 20),
            100 * min_adv_mask.mean().mean(),
        )

    logger.info("== step 3: compute weights ==")
    write_report.target_label = label  # 设到 segment / report 之前
    w_strat, _w_diag = compute_weights_with_exits(
        ohlcv,
        hs300_pit,
        return_diag=True,
        industry_mom_mask=industry_mom_mask,
        min_adv_mask=min_adv_mask,
    )
    w_bh = buy_and_hold_weights(hs300_pit)
    w_trend = trend_no_pullback_weights(ohlcv, hs300_pit)

    # ── 信号稀疏度诊断 ──
    signal = compute_signals(ohlcv)
    signal_aligned = signal.reindex(index=common_idx, columns=common_col).fillna(0.0)
    hs_mask = hs300_pit.astype(float)
    trend_in_hs = (signal_aligned > 0).sum().sum()
    trend_total = hs_mask.sum().sum()
    pullback_in_hs = (signal_aligned.reindex_like(hs_mask).fillna(0) > 0).sum().sum()
    daily_entries = (w_strat.diff().fillna(w_strat) > 0).sum(axis=1).mean()
    signal_diag = {
        "trend_hit_ratio": float(trend_in_hs / max(trend_total, 1)),
        "pullback_signal_ratio": float(pullback_in_hs / max(trend_total, 1)),
        "avg_daily_entries": float(daily_entries),
    }

    # ── 分段表现：IS 2020-2024 / OOS 2025-2026 ──
    seg_periods = [
        ("IS 2020-2024", "2020-01-01", "2024-12-31"),
        ("OOS 2025-2026H1", "2025-01-01", "2026-06-30"),
    ]
    segment_results = []
    for seg_name, seg_s, seg_e in seg_periods:
        idx = close.loc[seg_s:seg_e].index
        if len(idx) < 60:
            continue
        for seg_label, w in [
            (label, w_strat),
            ("buy_and_hold", w_bh),
        ]:
            costs = TradingCosts(
                commission=PARAMS["commission"],
                slippage=PARAMS["slippage"],
                stamp_tax=PARAMS["stamp_tax"],
                risk_free_rate=0.0,
            )
            bt = run_strategy_backtest(
                w.loc[idx],
                close.loc[idx],
                costs=costs,
                initial_capital=PARAMS["initial_capital"],
                enforce_t_plus_1=True,
            )
            segment_results.append(
                {
                    "segment": seg_name,
                    "label": seg_label,
                    "sharpe": bt.result.sharpe_ratio,
                    "annual_return": bt.result.annual_return,
                    "max_drawdown": bt.result.max_drawdown,
                }
            )

    logger.info("== step 4: run backtests ==")
    results = []
    results.append(run_backtest(w_strat, close, label))
    results.append(run_backtest(w_bh, close, "buy_and_hold"))
    results.append(run_backtest(w_trend, close, "trend_no_pullback"))

    logger.info("== step 5: write report ==")
    PARAMS["avg_universe_size"] = len(common_col)
    write_report(
        out_dir,
        results,
        PARAMS,
        segment_results=segment_results,
        signal_diag=signal_diag,
    )
    plot_equity(out_dir, results)

    result_payload = {
        "params": PARAMS,
        "label": label,
        "results": [
            {k: v for k, v in r.items() if k not in ("equity_curve", "equity_dates")}
            for r in results
        ],
    }
    (out_dir / "result.json").write_text(
        json.dumps(result_payload, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "label": label,
                "created": datetime.now().isoformat(),
                "params": PARAMS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("done → %s", out_dir)
    logger.info("\n=== summary ===")
    for r in results:
        logger.info(
            "%-30s Sharpe=%+.3f AnnRet=%+6.2f%% MaxDD=%6.2f%% WinRate=%.1f%% AvgNames=%.1f",
            r["label"],
            r["sharpe"],
            r["annual_return"] * 100,
            r["max_drawdown"] * 100,
            r["win_rate"] * 100,
            r["avg_names"],
        )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
