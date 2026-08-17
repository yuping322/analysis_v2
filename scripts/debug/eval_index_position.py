"""临时脚本：分析中证1000 / 国证2000 / 沪深300(近似A500) 现在的点位高低与可买性。

数据源（全部本地 parquet）：
- data_cache/market_data/daily/index_daily/date=YYYY-MM-DD/data.parquet
- data_cache/market_data/daily/index_valuation/date=YYYY-MM-DD/data.parquet

输出：
- data_cache/temp/research/index_position_<ts>/report.md
- data_cache/temp/research/index_position_<ts>/result.json
- data_cache/temp/research/index_position_<ts>/manifest.json
"""

from __future__ import annotations

import glob
import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

TARGET_INDICES = {
    "000852.SH": {"name": "中证1000", "alias": "1000", "as_a500": False},
    "399303.SZ": {"name": "国证2000", "alias": "2000", "as_a500": False},
    "000300.SH": {
        "name": "沪深300 (近似 A500)",
        "alias": "a500(≈300)",
        "as_a500": True,
    },
}

PRICE_HISTORY_START = "2018-01-01"
VALuation_WINDOW = "5y"  # 5 年估值窗口
WINDOW_5Y = "5y"
WINDOW_1Y = "1y"
WINDOW_60D = "60d"


@dataclass
class WindowStat:
    n: int
    current: float | None
    minimum: float | None
    maximum: float | None
    median: float | None
    percentile: float | None  # 当前值在窗口内的分位 (0-100)
    dist_to_min_pct: float | None  # (current-min)/(max-min)
    dist_to_max_pct: float | None


@dataclass
class IndexMetrics:
    code: str
    name: str
    alias: str
    latest_date: str
    latest_close: float | None
    price_history_days: int
    price_window_5y: WindowStat
    price_window_1y: WindowStat
    price_window_60d: WindowStat
    ma20: float | None
    ma60: float | None
    ma250: float | None
    rsi14: float | None
    roc20: float | None
    dist_ma250_pct: float | None
    above_ma20: bool | None
    above_ma60: bool | None
    above_ma250: bool | None
    bullish_alignment: bool | None  # price > MA20 > MA60 > MA250
    pe_current: float | None
    pe_date: str | None  # 估值数据来源日（可能不是行价日期）
    pb_current: float | None
    pb_date: str | None
    pe_window_5y: WindowStat
    pb_window_5y: WindowStat
    valuation_note: str  # 估值数据可用性说明
    recommendation: str
    recommendation_reason: str


def _read_all_index_daily(target_codes: set[str]) -> pd.DataFrame:
    """从 index_daily 全量分区读历史 close。"""
    files = sorted(
        glob.glob("data_cache/market_data/daily/index_daily/date=*/data.parquet")
    )
    rows: list[pd.DataFrame] = []
    for f in files:
        df = pd.read_parquet(f)
        code_col = (
            "index_code"
            if "index_code" in df.columns
            else "ts_code"
            if "ts_code" in df.columns
            else None
        )
        if code_col is None:
            continue
        df = df.rename(columns={code_col: "index_code"})
        df = df[df["index_code"].astype(str).isin(target_codes)]
        if len(df):
            d = os.path.basename(os.path.dirname(f)).replace("date=", "")
            df = df[["index_code", "close"]].copy()
            df["date"] = pd.Timestamp(d)
            rows.append(df)
    big = pd.concat(rows, ignore_index=True).dropna(subset=["close"])
    big = big[big["close"] > 0]
    return (
        big.sort_values(["index_code", "date"])
        .drop_duplicates(["index_code", "date"])
        .reset_index(drop=True)
    )


def _read_all_index_valuation(target_codes: set[str]) -> pd.DataFrame:
    """从 index_valuation 全量分区读历史 PE/PB。

    schema 不一致（早期 pe/pb/pe_ttm，后期 pe/pb/pe_ttm_*/pb_*），
    统一只取稳定的 pe / pb 整体字段（覆盖最全）。
    """
    files = sorted(
        glob.glob("data_cache/market_data/daily/index_valuation/date=*/data.parquet")
    )
    rows: list[pd.DataFrame] = []
    for f in files:
        df = pd.read_parquet(f)
        code_col = (
            "index_code"
            if "index_code" in df.columns
            else "ts_code"
            if "ts_code" in df.columns
            else None
        )
        if code_col is None:
            continue
        df = df.rename(columns={code_col: "index_code"})
        df = df[df["index_code"].astype(str).isin(target_codes)]
        if len(df):
            d = os.path.basename(os.path.dirname(f)).replace("date=", "")
            keep = ["index_code", "pe", "pb"]
            df = df[keep].copy()
            df["date"] = pd.Timestamp(d)
            rows.append(df)
    big = pd.concat(rows, ignore_index=True)
    return (
        big.sort_values(["index_code", "date"])
        .drop_duplicates(["index_code", "date"])
        .reset_index(drop=True)
    )


def _window_stat(series: pd.Series, current: float | None) -> WindowStat:
    if current is None or series.empty:
        return WindowStat(0, current, None, None, None, None, None, None)
    s = series.dropna()
    if s.empty:
        return WindowStat(0, current, None, None, None, None, None, None)
    mn, mx, md = float(s.min()), float(s.max()), float(s.median())
    if mx == mn:
        pct = 50.0
        dmin = 0.0
        dmax = 0.0
    else:
        pct = float((s <= current).sum() / len(s) * 100)
        dmin = (current - mn) / (mx - mn) * 100
        dmax = (mx - current) / (mx - mn) * 100
    return WindowStat(
        n=len(s),
        current=float(current),
        minimum=mn,
        maximum=mx,
        median=md,
        percentile=round(pct, 1),
        dist_to_min_pct=round(dmin, 1),
        dist_to_max_pct=round(dmax, 1),
    )


def _rsi(close: pd.Series, period: int = 14) -> float | None:
    if len(close) < period + 1:
        return None
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    val = rsi.iloc[-1]
    return float(val) if pd.notna(val) else None


def _percentile_rank(s: pd.Series, current: float | None) -> float | None:
    if current is None or s.empty:
        return None
    s = s.dropna()
    if s.empty:
        return None
    return round(float((s <= current).sum() / len(s) * 100), 1)


def _score_recommendation(
    price_prc_5y: float | None,
    pe_prc_5y: float | None,
    pb_prc_5y: float | None,
    above_ma250: bool | None,
    bullish_alignment: bool | None,
    rsi14: float | None,
) -> tuple[str, str]:
    """综合判断买入建议。

    标准：
    - 价格分位 + 估值分位 综合
      - 均低于 30 → 低位可买
      - 偏低（30-50）→ 中性偏低，可分批
      - 中性（50-70）→ 中性
      - 偏高（70-85）→ 偏高，谨慎
      - 极高（>85）→ 警惕
    - 多头排列加成
    - RSI 超卖加成 / 超买压制
    """
    parts: list[str] = []
    score = 0  # 越负面越大

    if price_prc_5y is not None and pe_prc_5y is not None and pb_prc_5y is not None:
        avg = (price_prc_5y + pe_prc_5y + pb_prc_5y) / 3
        parts.append(f"三维分位均值={avg:.0f}%")
    else:
        avail = [x for x in [price_prc_5y, pe_prc_5y, pb_prc_5y] if x is not None]
        avg = sum(avail) / len(avail) if avail else None
        if avg is None:
            return "数据不足", "无法计算估值/价格分位"
        parts.append(f"二维分位均值={avg:.0f}%")

    if avg < 20:
        score -= 2
        parts.append("极低位")
    elif avg < 35:
        score -= 1
        parts.append("低位")
    elif avg < 50:
        parts.append("中低位")
    elif avg < 70:
        score += 0
        parts.append("中性")
    elif avg < 85:
        score += 1
        parts.append("偏高")
    else:
        score += 2
        parts.append("高位")

    if bullish_alignment is True and above_ma250 is True:
        score -= 1
        parts.append("多头排列")
    elif bullish_alignment is False:
        score += 1
        parts.append("非多头排列")

    if rsi14 is not None:
        if rsi14 < 30:
            score -= 1
            parts.append(f"RSI={rsi14:.0f} 超卖")
        elif rsi14 > 70:
            score += 1
            parts.append(f"RSI={rsi14:.0f} 超买")
        else:
            parts.append(f"RSI={rsi14:.0f}")

    if score <= -2:
        return "🟢 低位可买", "；".join(parts)
    if score <= -1:
        return "🟡 偏低 可考虑定投", "；".join(parts)
    if score <= 0:
        return "⚪ 中性", "；".join(parts)
    if score <= 1:
        return "🟠 偏高 谨慎", "；".join(parts)
    return "🔴 高位 规避", "；".join(parts)


def _normalize_relative_strength(
    df_price: pd.DataFrame, anchor_date: pd.Timestamp | None = None
) -> pd.DataFrame:
    """三指数归一化（指定锚日=100）；若不指定则取所有指数均有数据的最后一天"""
    pivot = df_price.pivot_table(
        index="date", columns="index_code", values="close"
    ).sort_index()
    pivot = pivot.dropna(how="all")
    if anchor_date is None:
        # 找到三指数都有数据的最新日
        complete_rows = pivot.dropna()
        anchor_date = complete_rows.index[-1] if len(complete_rows) else pivot.index[-1]
    norm = pivot / pivot.loc[anchor_date] * 100
    return norm, anchor_date


def analyze_index(
    code: str,
    meta: dict,
    df_price: pd.DataFrame,
    df_val: pd.DataFrame,
) -> IndexMetrics:
    sub = (
        df_price[df_price["index_code"] == code]
        .sort_values("date")
        .reset_index(drop=True)
    )
    if sub.empty:
        raise ValueError(f"no price data for {code}")

    sub = sub.set_index("date")
    latest_date = sub.index[-1]
    latest_close = float(sub["close"].iloc[-1])

    window_5y_start = latest_date - pd.DateOffset(years=5)
    window_1y_start = latest_date - pd.DateOffset(years=1)
    window_60d_start = latest_date - pd.DateOffset(days=60)

    price_5y = sub.loc[window_5y_start:, "close"]
    price_1y = sub.loc[window_1y_start:, "close"]
    price_60d = sub.loc[window_60d_start:, "close"]

    p_5y = _window_stat(price_5y, latest_close)
    p_1y = _window_stat(price_1y, latest_close)
    p_60d = _window_stat(price_60d, latest_close)

    # 技术指标
    ma20 = float(sub["close"].rolling(20).mean().iloc[-1]) if len(sub) >= 20 else None
    ma60 = float(sub["close"].rolling(60).mean().iloc[-1]) if len(sub) >= 60 else None
    ma250 = (
        float(sub["close"].rolling(250).mean().iloc[-1]) if len(sub) >= 250 else None
    )
    rsi14 = _rsi(sub["close"], 14)
    roc20 = (
        float((sub["close"].iloc[-1] / sub["close"].iloc[-20] - 1) * 100)
        if len(sub) >= 20
        else None
    )
    dist_ma250 = float((latest_close / ma250 - 1) * 100) if ma250 else None

    above_ma20 = (latest_close > ma20) if ma20 else None
    above_ma60 = (latest_close > ma60) if ma60 else None
    above_ma250 = (latest_close > ma250) if ma250 else None
    if ma20 and ma60 and ma250:
        bullish_alignment = bool(latest_close > ma20 > ma60 > ma250)
    else:
        bullish_alignment = None

    # 估值
    sub_val = (
        df_val[df_val["index_code"] == code].sort_values("date").reset_index(drop=True)
    )
    if sub_val.empty:
        pe_current = None
        pe_date = None
        pb_current = None
        pb_date = None
        pe_5y = _window_stat(pd.Series([], dtype=float), None)
        pb_5y = _window_stat(pd.Series([], dtype=float), None)
        valuation_note = "本地无该指数 PE/PB 数据"
    else:
        sub_val = sub_val.set_index("date")
        # 当前 PE/PB：从最近分区开始倒查，找第一个非 NaN
        pe_current = None
        pe_date = None
        pb_current = None
        pb_date = None
        for d, pe_val, pb_val in zip(
            sub_val.index[::-1], sub_val["pe"][::-1], sub_val["pb"][::-1], strict=False
        ):
            if pe_current is None and pd.notna(pe_val):
                pe_current = float(pe_val)
                pe_date = pd.Timestamp(d).strftime("%Y-%m-%d")
            if pb_current is None and pd.notna(pb_val):
                pb_current = float(pb_val)
                pb_date = pd.Timestamp(d).strftime("%Y-%m-%d")
            if pe_current is not None and pb_current is not None:
                break

        pe_series_5y = sub_val.loc[window_5y_start:, "pe"]
        pb_series_5y = sub_val.loc[window_5y_start:, "pb"]
        pe_5y = _window_stat(pe_series_5y, pe_current)
        pb_5y = _window_stat(pb_series_5y, pb_current)

        notes = []
        if pe_date and pd.Timestamp(pe_date) < pd.Timestamp(latest_date):
            notes.append(f"PE 取 {pe_date}（最近交易日 NaN 回填）")
        if pb_date and pd.Timestamp(pb_date) < pd.Timestamp(latest_date):
            notes.append(f"PB 取 {pb_date}（最近交易日 NaN 回填）")
        if not notes:
            notes.append("PE/PB 均为最新交易日数据")
        valuation_note = "；".join(notes)

    rec, rec_reason = _score_recommendation(
        price_prc_5y=p_5y.percentile,
        pe_prc_5y=pe_5y.percentile,
        pb_prc_5y=pb_5y.percentile,
        above_ma250=above_ma250,
        bullish_alignment=bullish_alignment,
        rsi14=rsi14,
    )

    return IndexMetrics(
        code=code,
        name=meta["name"],
        alias=meta["alias"],
        latest_date=pd.Timestamp(latest_date).strftime("%Y-%m-%d"),
        latest_close=latest_close,
        price_history_days=len(sub),
        price_window_5y=p_5y,
        price_window_1y=p_1y,
        price_window_60d=p_60d,
        ma20=ma20,
        ma60=ma60,
        ma250=ma250,
        rsi14=rsi14,
        roc20=roc20,
        dist_ma250_pct=dist_ma250,
        above_ma20=above_ma20,
        above_ma60=above_ma60,
        above_ma250=above_ma250,
        bullish_alignment=bullish_alignment,
        pe_current=pe_current,
        pe_date=pe_date,
        pb_current=pb_current,
        pb_date=pb_date,
        pe_window_5y=pe_5y,
        pb_window_5y=pb_5y,
        valuation_note=valuation_note,
        recommendation=rec,
        recommendation_reason=rec_reason,
    )


def _fmt(v: Any, suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    if isinstance(v, float):
        return f"{v:.2f}{suffix}"
    return f"{v}{suffix}"


def _fmt_pct(p: float | None, suffix: str = "%") -> str:
    if p is None or (isinstance(p, float) and pd.isna(p)):
        return "—"
    return f"{p:.1f}{suffix}"


def build_report_md(
    metrics: list[IndexMetrics],
    relative_df: pd.DataFrame,
    anchor_date: pd.Timestamp | None,
    latest_date: str,
) -> str:
    lines: list[str] = []
    lines.append(f"# 指数位置感报告 — {latest_date}")
    lines.append("")
    lines.append("> 数据源：本地 parquet 缓存 (`data_cache/market_data/daily/`)")
    lines.append("> 三个目标指数：中证1000 / 国证2000 / 沪深300(近似 A500)")
    lines.append("> 估值窗口：5 年（近 1250 个交易日）")
    lines.append("")
    lines.append("## 总览对比")
    lines.append("")

    # 总览表
    lines.append(
        "| 指数 | 代码 | 现价 | 5年价格分位 | 5年PE分位 | 5年PB分位 | 20日ROC | RSI14 | 距年线 | 多头排列 | 结论 |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---|")
    for m in metrics:
        lines.append(
            f"| {m.name} | {m.code} | {_fmt(m.latest_close)} | "
            f"{_fmt_pct(m.price_window_5y.percentile)} | "
            f"{_fmt_pct(m.pe_window_5y.percentile)} | "
            f"{_fmt_pct(m.pb_window_5y.percentile)} | "
            f"{_fmt(m.roc20, '%')} | "
            f"{_fmt(m.rsi14)} | "
            f"{_fmt(m.dist_ma250_pct, '%')} | "
            f"{'✓' if m.bullish_alignment else '✗' if m.bullish_alignment is False else '—'} | "
            f"{m.recommendation} |"
        )
    lines.append("")

    # 各指数详情
    for m in metrics:
        lines.append(f"## {m.name} ({m.code})")
        lines.append("")
        lines.append(f"**最新交易日**：{m.latest_date}  ")
        lines.append(f"**收盘价**：{_fmt(m.latest_close)}  ")
        lines.append(f"**价格历史长度**：{m.price_history_days} 个交易日  ")
        lines.append("")

        # 价格分位详情
        lines.append("### 价格分位（5 年 / 1 年 / 60 日）")
        lines.append("")
        lines.append(
            "| 窗口 | 样本 | 当前 | 最低 | 最高 | 中位 | 当前分位 | 距低% | 距高% |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for label, ws in [
            ("近5年", m.price_window_5y),
            ("近1年", m.price_window_1y),
            ("近60日", m.price_window_60d),
        ]:
            lines.append(
                f"| {label} | {ws.n} | {_fmt(ws.current)} | {_fmt(ws.minimum)} | "
                f"{_fmt(ws.maximum)} | {_fmt(ws.median)} | "
                f"{_fmt_pct(ws.percentile)} | {_fmt(ws.dist_to_min_pct, '%')} | "
                f"{_fmt(ws.dist_to_max_pct, '%')} |"
            )
        lines.append("")

        # 技术指标
        lines.append("### 技术指标")
        lines.append("")
        lines.append(
            f"- MA20 = {_fmt(m.ma20)}  | 现价 vs MA20: {_fmt_pct((m.latest_close / m.ma20 - 1) * 100) if m.ma20 else '—'}"
        )
        lines.append(
            f"- MA60 = {_fmt(m.ma60)}  | 现价 vs MA60: {_fmt_pct((m.latest_close / m.ma60 - 1) * 100) if m.ma60 else '—'}"
        )
        lines.append(
            f"- MA250 = {_fmt(m.ma250)}  | 距年线: {_fmt(m.dist_ma250_pct, '%')}"
        )
        lines.append(
            f"- 14 日 RSI = {_fmt(m.rsi14)}  | 20 日 ROC = {_fmt(m.roc20, '%')}"
        )
        lines.append("")
        lines.append(
            f"- 现价 > MA20: {'✓' if m.above_ma20 else '✗' if m.above_ma20 is False else '—'}"
        )
        lines.append(
            f"- 现价 > MA60: {'✓' if m.above_ma60 else '✗' if m.above_ma60 is False else '—'}"
        )
        lines.append(
            f"- 现价 > MA250: {'✓' if m.above_ma250 else '✗' if m.above_ma250 is False else '—'}"
        )
        lines.append(
            f"- 多头排列（price > MA20 > MA60 > MA250）: {'✓' if m.bullish_alignment else '✗' if m.bullish_alignment is False else '—'}"
        )
        lines.append("")

        # 估值
        lines.append("### 估值分位（5 年窗口）")
        lines.append("")
        if m.pe_current is None and m.pb_current is None:
            lines.append("> ⚠️ 本地无该指数 PE/PB 数据")
            lines.append("")
            lines.append(f"**估值说明**：{m.valuation_note}")
            lines.append("")
        else:
            lines.append(
                "| 指标 | 当前 | 数据日 | 5年最低 | 5年中位 | 5年最高 | 5年分位 | 备注 |"
            )
            lines.append("|---|---:|:---:|---:|---:|---:|---:|---|")
            lines.append(
                f"| PE | {_fmt(m.pe_current)} | {m.pe_date or '—'} | "
                f"{_fmt(m.pe_window_5y.minimum)} | {_fmt(m.pe_window_5y.median)} | "
                f"{_fmt(m.pe_window_5y.maximum)} | {_fmt_pct(m.pe_window_5y.percentile)} | "
                f"整体 PE (.{m.code.split('.')[1].lower()}) |"
            )
            lines.append(
                f"| PB | {_fmt(m.pb_current)} | {m.pb_date or '—'} | "
                f"{_fmt(m.pb_window_5y.minimum)} | {_fmt(m.pb_window_5y.median)} | "
                f"{_fmt(m.pb_window_5y.maximum)} | {_fmt_pct(m.pb_window_5y.percentile)} | "
                f"整体 PB |"
            )
            lines.append("")
            lines.append(f"**估值数据可用性**：{m.valuation_note}")
            lines.append("")

        # 综合结论
        lines.append("### 综合结论")
        lines.append("")
        lines.append(f"**评级**：{m.recommendation}")
        lines.append(f"**理由**：{m.recommendation_reason}")
        lines.append("")

        # 5y 分位矩阵
        lines.append("#### 价格/估值分位矩阵")
        lines.append("")
        pp = m.price_window_5y.percentile
        ep = m.pe_window_5y.percentile
        bp = m.pb_window_5y.percentile
        lines.append("| 维度 | 当前 | 5年分位 | 区间判断 |")
        lines.append("|---|---:|---:|:---|")
        if pp is not None:
            lines.append(
                f"| 价格 | {_fmt(m.latest_close)} | {_fmt_pct(pp)} | {'偏低' if pp < 30 else '中位' if pp < 70 else '偏高'} |"
            )
        else:
            lines.append(f"| 价格 | {_fmt(m.latest_close)} | — | — |")
        if ep is not None:
            lines.append(
                f"| PE | {_fmt(m.pe_current)} | {_fmt_pct(ep)} | {'偏低' if ep < 30 else '中位' if ep < 70 else '偏高'} |"
            )
        if bp is not None:
            lines.append(
                f"| PB | {_fmt(m.pb_current)} | {_fmt_pct(bp)} | {'偏低' if bp < 30 else '中位' if bp < 70 else '偏高'} |"
            )
        lines.append("")

    # 横向对比
    lines.append("## 横向对比 — 三指数归一化走势")
    lines.append("")
    if not relative_df.empty:
        anchor_str = (
            pd.Timestamp(anchor_date).strftime("%Y-%m-%d")
            if anchor_date is not None
            else "—"
        )
        last_row = relative_df.iloc[-1]
        first_row = relative_df.iloc[0]
        lines.append(
            f"> 以三指数都有数据的最近交易日 {anchor_str} 收盘价 = 100 为基准归一化"
        )
        lines.append("")
        lines.append("| 日期 | 000852.SH (1000) | 399303.SZ (2000) | 000300.SH (300) |")
        lines.append("|---|---:|---:|---:|")
        n = len(relative_df)
        for i in [0, n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5, n - 1]:
            if i < n:
                row = relative_df.iloc[i]
                cells = []
                for c in ["000852.SH", "399303.SZ", "000300.SH"]:
                    v = row.get(c, np.nan)
                    if pd.notna(v):
                        cells.append(f"{v:.2f}")
                    else:
                        cells.append("—")
                lines.append(
                    f"| {pd.Timestamp(relative_df.index[i]).strftime('%Y-%m-%d')} | "
                    + " | ".join(cells)
                    + " |"
                )
        lines.append("")
        # 区间走势对比
        lines.append("### 区间涨跌幅对比")
        lines.append("")
        lines.append("| 区间 | 1000 (000852.SH) | 2000 (399303.SZ) | 300 (000300.SH) |")
        lines.append("|---|---:|---:|---:|")
        for label, n_back in [
            ("近 5 年", 1250),
            ("近 1 年", 250),
            ("近 6 月", 125),
            ("近 3 月", 65),
            ("近 1 月", 22),
            ("近 5 日", 5),
        ]:
            if n > n_back:
                start_row = relative_df.iloc[-n_back]
                cur_row = relative_df.iloc[-1]
                cells = []
                for c in ["000852.SH", "399303.SZ", "000300.SH"]:
                    if (
                        c in start_row
                        and c in cur_row
                        and pd.notna(start_row[c])
                        and pd.notna(cur_row[c])
                    ):
                        ret = (cur_row[c] / start_row[c] - 1) * 100
                        cells.append(f"{ret:+.2f}%")
                    else:
                        cells.append("—")
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
        # 相关性
        if n > 30:
            lines.append("### 三指数相关性（5年日收益 Pearson）")
            lines.append("")
            ret_df = relative_df.pct_change().dropna()
            if len(ret_df) > 30:
                corr = ret_df.corr()
                alias_map = {
                    "000852.SH": "1000",
                    "399303.SZ": "2000",
                    "000300.SH": "300",
                }
                lines.append("| | 1000 | 2000 | 300 |")
                lines.append("|---|---:|---:|---:|")
                for c in ["000852.SH", "399303.SZ", "000300.SH"]:
                    row_cells = [alias_map[c]]
                    for cc in ["000852.SH", "399303.SZ", "000300.SH"]:
                        v = corr.loc[c, cc]
                        row_cells.append(f"{v:.3f}")
                    lines.append("| " + " | ".join(row_cells) + " |")
                lines.append("")

    # 数据缺口与说明
    lines.append("## 数据缺口与说明")
    lines.append("")
    lines.append(
        "- **A500 (中证A500, 932000.CSI)** 本仓库无任何历史数据，由 `data sync daily` 未纳入 sync plan，本地没法分析。"
    )
    lines.append(
        "- **沪深300 (000300.SH) 作为 A500 近似**：A500 是 2024-09 推出的新指数，覆盖各行业 500 只龙头，与沪深300 重叠度高，故用 300 近似；二者非等同，结论仅供参考。"
    )
    lines.append(
        "- **国证2000 (399303.SZ)** 在 `index_valuation` 表里覆盖到 2026-07-07，之后 NaN，报告用回填最近非 NaN 值。"
    )
    lines.append(
        "- **1000 (000852.SH)** 的 PB 字段最近分区 (7/23 和 7/24) NaN，回填到最近 PB 非 NaN 数据点。"
    )
    lines.append(
        "- 所有估值口径仅含整体 PE / PB（`pe` / `pb` 字段），等权 / 中位数版本仅最近 2 个分区非空，无法形成有效序列。"
    )
    lines.append(
        "- 5 年价格窗口：从最新交易日往前推 5 年，三个指数均有完整数据（1000: 2018-01 起, 2000: 2019-05 起, 300: 2018-01 起）。"
    )
    lines.append("")
    lines.append("## 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("uv run python3 scripts/debug/eval_index_position.py")
    lines.append("```")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    print("[1/4] 读取 index_daily...", flush=True)
    df_price = _read_all_index_daily(set(TARGET_INDICES.keys()))
    print(
        f"  rows: {len(df_price)}, indices: {sorted(df_price['index_code'].unique())}",
        flush=True,
    )

    print("[2/4] 读取 index_valuation...", flush=True)
    df_val = _read_all_index_valuation(set(TARGET_INDICES.keys()))
    print(
        f"  rows: {len(df_val)}, indices: {sorted(df_val['index_code'].unique())}",
        flush=True,
    )

    print("[3/4] 计算各指数指标...", flush=True)
    metrics: list[IndexMetrics] = []
    for code, meta in TARGET_INDICES.items():
        print(f"  -> {code} ({meta['name']})", flush=True)
        m = analyze_index(code, meta, df_price, df_val)
        metrics.append(m)

    # 横向对比 - 取三指数均有数据的最后日期为锚日
    relative_df, anchor = _normalize_relative_strength(df_price)
    latest_dates = [m.latest_date for m in metrics]
    latest_date = max(latest_dates)

    print("[4/4] 生成报告与 result.json...", flush=True)
    report_md = build_report_md(metrics, relative_df, anchor, latest_date)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = f"data_cache/temp/research/index_position_{ts}"
    os.makedirs(out_dir, exist_ok=True)

    with open(f"{out_dir}/report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    # result.json (机器读)
    result_dict = {
        "latest_date": latest_date,
        "indices": [
            {
                **{k: v for k, v in asdict(m).items()},
            }
            for m in metrics
        ],
    }

    # dataclass 转 json 需要 WindowStat 嵌套
    def _to_jsonable(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: _to_jsonable(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_to_jsonable(v) for v in o]
        if isinstance(o, bool) or o is None:
            return o
        if isinstance(o, (int, float)):
            if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
                return None
            return o
        if isinstance(o, str):
            return o
        if hasattr(o, "__dataclass_fields__"):
            return _to_jsonable(asdict(o))
        return str(o)

    with open(f"{out_dir}/result.json", "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(result_dict), f, ensure_ascii=False, indent=2)

    # manifest
    manifest = {
        "command": "scripts/debug/eval_index_position.py",
        "params": {
            "targets": list(TARGET_INDICES.keys()),
            "valuation_window": "5y",
            "price_history_start": PRICE_HISTORY_START,
        },
        "exit_code": 0,
        "started_at": datetime.fromtimestamp(t0).isoformat(),
        "duration_sec": round(time.time() - t0, 2),
        "output_files": [f"{out_dir}/report.md", f"{out_dir}/result.json"],
    }
    try:
        import subprocess

        manifest["git_sha"] = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"])
            .decode()
            .strip()
        )
    except Exception:
        pass
    with open(f"{out_dir}/manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n✓ 报告已生成: {out_dir}/report.md")
    print(f"✓ 结果 JSON: {out_dir}/result.json")
    print(f"✓ manifest: {out_dir}/manifest.json")
    print(f"总耗时: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
