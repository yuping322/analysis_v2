#!/usr/bin/env python3
"""港股 ETF 综合分析 (V2) — 因子归因 + 趋势检测 + 多维度评分 + 投资建议

全部使用现有工具，无重复开发：
  data/etf_pool.py           — OHLCV 面板加载
  indicators/indicators.py   — 69 个技术指标
  evaluation/statistics/facade.py — FactorEval
  scoring/etf/*              — 分类/标签/过滤/评分
  factors/etf_alpha_layer.py — R2动量/Alpha分数
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.data.etf_pool import load_etf_close_panel, load_etf_ohlcv_panel
from analysis_v2.evaluation.statistics.facade import FactorEval
from analysis_v2.factors.etf_alpha_layer import _etf_alpha_score, _etf_r2_momentum
from analysis_v2.indicators.indicators import (
    boll,
    boll_width,
    cci,
    close_location_value,
    efficiency_ratio,
    kdj,
    macd,
    momentum_acceleration,
    parkinson_volatility,
    price_momentum_strength,
    roc,
    rsi,
    volatility,
    wr,
)
from analysis_v2.scoring.etf.categories import classify_etf, get_weights
from analysis_v2.scoring.etf.dimensions import (
    compute_liquidity_metrics,
    compute_risk_metrics_from_daily,
    liquidity_grade,
    score_cost,
    score_liquidity,
    score_return_from_hist,
    score_risk,
)

# ── 参数 ──
START = "2018-01-01"
EVAL_START = "2025-01-01"  # 因子评估期（较长）
RECENT_START = "2026-01-01"  # 近期分析期
TREND_START = "2026-04-01"  # 趋势检测期
END = "2026-07-17"
MIN_DATA_EVAL = 200  # 因子评估最少交易日（1年）
MIN_DATA_TREND = 60  # 趋势检测最少交易日
MIN_DATA_SCORE = 20  # 评分最少交易日

RUN_ID = f"etf_hk_comp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUT = REPO / f"data_cache/temp/data/etf_hk_comp/{RUN_ID}"

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

global_t0 = time.time()


# ── 工具函数 ──


def _rd(x, d=4):
    if x is None or (isinstance(x, float) and (np.isnan(x) or not np.isfinite(x))):
        return None
    return round(float(x), d)


def _ensure_no_inf(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def _make_panel(close: pd.DataFrame, fn, fn_kwargs: dict | None = None) -> pd.DataFrame:
    """对每列 close 应用 fn, 返回 date×symbol panel."""
    fn_kwargs = fn_kwargs or {}
    cols = {}
    for col in close.columns:
        try:
            vals = close[col].dropna()
            if len(vals) < 5:
                cols[col] = pd.Series(dtype=float)
                continue
            cols[col] = fn(vals, **fn_kwargs)
        except Exception as e:
            cols[col] = pd.Series(dtype=float)
    result = pd.DataFrame(cols)
    result = result.reindex(close.index)
    return _ensure_no_inf(result)


def _make_panel_2d(
    close: pd.DataFrame, ohlcv: dict, fn_name: str, extra_func, n_args: int = 3
) -> pd.DataFrame:
    """对需要 high/low/close 多列的指标构建面板。"""
    cols = {}
    for col in close.columns:
        try:
            c = close[col].dropna()
            h = ohlcv.get("high", pd.DataFrame()).get(col, c)
            l = ohlcv.get("low", pd.DataFrame()).get(col, c)
            common = c.index.intersection(h.index).intersection(l.index)
            c, h, l = c.loc[common], h.loc[common], l.loc[common]
            if len(c) < 5:
                cols[col] = pd.Series(dtype=float)
                continue
            if n_args == 3:
                cols[col] = extra_func(h, l, c)
            elif n_args == 2:
                cols[col] = extra_func(h, l)
        except Exception:
            cols[col] = pd.Series(dtype=float)
    result = pd.DataFrame(cols)
    result = result.reindex(close.index)
    return _ensure_no_inf(result)


def _forward_returns(close: pd.DataFrame, period: int) -> pd.DataFrame:
    fr = close.pct_change(period).shift(-period)
    return _ensure_no_inf(fr)


def _align_factors(
    factors: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
    start: str,
    end: str,
    min_stocks: int = 30,
):
    """对齐因子和收益率面板。"""
    aligned = {}
    for name, panel in factors.items():
        p = panel.loc[(panel.index >= start) & (panel.index <= end)].dropna(
            how="all", axis=1
        )
        common = p.index.intersection(returns.index)
        if len(common) < 5:
            continue
        p = p.loc[common].dropna(how="all", axis=1)
        r = returns.loc[common]
        if p.shape[1] >= min_stocks and len(p) >= 5:
            aligned[name] = (p, r)
    return aligned


# ════════════════════════════════════════════════════════════════
#  0. 数据完整性检查
# ════════════════════════════════════════════════════════════════


def phase0_data_check() -> tuple[pd.DataFrame, dict]:
    log.info("=" * 64)
    log.info("  阶段 0: 数据完整性检查")
    log.info("=" * 64)

    snapshot = max(
        (MARKET_DATA_DIR / "meta/etf_list").glob("fetch_date=*/"),
        key=lambda p: p.name,
    )
    meta = pd.read_parquet(snapshot / "data.parquet")
    hk = meta[meta["is_hk_etf"] == True].copy()
    log.info(f"  ETF 注册总数: {len(hk)}")
    log.info(f"  注册表快照: {snapshot.name}")

    # 检查各时间段覆盖
    checks = {
        "1年 (2025-07-20~2026-07-17)": ("2025-07-20", END),
        "6月 (2026-01-17~2026-07-17)": ("2026-01-17", END),
        "3月 (2026-04-17~2026-07-17)": ("2026-04-17", END),
        "1月 (2026-06-17~2026-07-17)": ("2026-06-17", END),
    }
    coverage = {}
    for label, (cs, ce) in checks.items():
        cp = load_etf_close_panel(symbols=list(hk["etf_code"]), start=cs, end=ce)
        n_have = (~cp.isna().all()).sum()
        coverage[label] = {"n_etfs": int(n_have), "n_trading_days": len(cp)}

    log.info("  覆盖检查:")
    for label, info in coverage.items():
        log.info(
            f"    {label}: {info['n_etfs']}/{len(hk)} ({info['n_etfs'] / len(hk) * 100:.0f}%), "
            f"{info['n_trading_days']} 交易日"
        )

    return hk, coverage


# ════════════════════════════════════════════════════════════════
#  1. 数据加载
# ════════════════════════════════════════════════════════════════


def phase1_load_data(hk: pd.DataFrame) -> dict:
    log.info("\n" + "=" * 64)
    log.info("  阶段 1: 数据加载")
    log.info("=" * 64)

    codes = list(hk["etf_code"])
    code_info = hk.set_index("etf_code").to_dict("index")

    close = load_etf_close_panel(symbols=codes, start=START, end=END)
    ohlcv = load_etf_ohlcv_panel(symbols=codes, start=START, end=END)

    log.info(f"  有价格的 ETF: {close.shape[1]}")
    log.info(f"  日期范围: {close.index[0].date()} ~ {close.index[-1].date()}")
    log.info(f"  交易日数: {close.shape[0]}")

    # 按数据完整度分组
    n_days = close.notna().sum()
    groups = {
        "充足(>=252天)": list(n_days[n_days >= 252].index),
        "足够(>=60天)": list(n_days[(n_days >= 60) & (n_days < 252)].index),
        "不足(<60天)": list(n_days[(n_days >= 20) & (n_days < 60)].index),
        "极少(<20天)": list(n_days[n_days < 20].index),
        "无数据": [c for c in codes if c not in close.columns],
    }
    for label, grp in groups.items():
        log.info(f"  {label}: {len(grp)}")

    # 1年数据 + 近期数据
    close_1y = load_etf_close_panel(symbols=codes, start="2025-07-20", end=END)
    valid_1y = list(close_1y.columns[close_1y.notna().sum() >= MIN_DATA_EVAL])
    close_recent = load_etf_close_panel(symbols=codes, start=RECENT_START, end=END)
    valid_recent = list(
        close_recent.columns[close_recent.notna().sum() >= MIN_DATA_TREND]
    )
    log.info(f"  可用于因子评估(>=252天): {len(valid_1y)}")
    log.info(f"  可用于趋势分析(>=60天): {len(valid_recent)}")

    return {
        "hk": hk,
        "close": close,
        "ohlcv": ohlcv,
        "code_info": code_info,
        "valid_1y": valid_1y,
        "valid_recent": valid_recent,
        "data_groups": groups,
    }


# ════════════════════════════════════════════════════════════════
#  2. 因子面板计算
# ════════════════════════════════════════════════════════════════


def phase2_compute_factors(data: dict) -> dict[str, pd.DataFrame]:
    log.info("\n" + "=" * 64)
    log.info("  阶段 2: 因子面板计算")
    log.info("=" * 64)

    close = data["close"]
    ohlcv = data["ohlcv"]
    t0 = time.time()

    all_factors: dict[str, pd.DataFrame] = {}

    # ── 动量类 (用 _make_panel, 只需要 close) ──
    momentum_defs = {
        "mom_5d": (lambda s: price_momentum_strength(s, 5), {}),
        "mom_10d": (lambda s: price_momentum_strength(s, 10), {}),
        "mom_20d": (lambda s: price_momentum_strength(s, 20), {}),
        "mom_60d": (lambda s: price_momentum_strength(s, 60), {}),
        "mom_accel": (lambda s: momentum_acceleration(s), {}),
        "roc_20d": (lambda s: roc(s, 20), {}),
        "r2_momentum": (lambda s: _etf_r2_momentum(s, window=20), {}),
        "alpha_score": (lambda s: _etf_alpha_score(s, window=20), {}),
        "efficiency_ratio": (lambda s: efficiency_ratio(s, 20), {}),
    }
    for fname, (fn, kwargs) in momentum_defs.items():
        panel = _make_panel(close, fn, kwargs)
        if panel.notna().sum().sum() > 0:
            all_factors[fname] = panel
            log.info(
                f"  + {fname:20s}  {panel.shape[1]:4d} ETFs, {panel.notna().sum().sum():8d} obs"
            )

    # ── 均值回复类 (需要 high/low/close, 用 _make_panel_2d) ──
    mr_defs = {
        "rsi_14": (lambda h, l, c: rsi(c, 14), 3),
        "rsi_7": (lambda h, l, c: rsi(c, 7), 3),
        "wr_14": (lambda h, l, c: wr(c, h, l, 14), 3),
        "cci_20": (lambda h, l, c: cci(c, h, l, 20), 3),
        "kdj_j": (lambda h, l, c: kdj(h, l, c)[2], 3),
    }
    mr_factors = [
        ("bollinger_pctb", True),  # computed separately
        ("close_location", True),  # computed separately
    ]
    for fname, (fn, nargs) in mr_defs.items():
        panel = _make_panel_2d(close, ohlcv, fname, fn, nargs)
        if panel.notna().sum().sum() > 0:
            all_factors[fname] = panel
            log.info(
                f"  + {fname:20s}  {panel.shape[1]:4d} ETFs, {panel.notna().sum().sum():8d} obs"
            )

    # Bollinger %B
    for col in close.columns:
        try:
            s = close[col].dropna()
            if len(s) < 20:
                continue
            _mid, upper, lower = boll(s, 20)
            pctb = (s - lower) / (upper - lower + 1e-10)
            all_factors.setdefault("bollinger_pctb", {})[col] = pctb
        except Exception:
            continue
    if "bollinger_pctb" in all_factors:
        fp = pd.DataFrame(all_factors["bollinger_pctb"]).reindex(close.index)
        all_factors["bollinger_pctb"] = _ensure_no_inf(fp)
        log.info(f"  + bollinger_pctb      {fp.shape[1]:4d} ETFs")

    # Close location
    for col in close.columns:
        try:
            s = close[col].dropna()
            h = ohlcv.get("high", pd.DataFrame()).get(col, s).reindex(s.index)
            l = ohlcv.get("low", pd.DataFrame()).get(col, s).reindex(s.index)
            all_factors.setdefault("close_location", {})[col] = close_location_value(
                h, l, s
            )
        except Exception:
            continue
    if "close_location" in all_factors:
        fp = pd.DataFrame(all_factors["close_location"]).reindex(close.index)
        all_factors["close_location"] = _ensure_no_inf(fp)
        log.info(f"  + close_location      {fp.shape[1]:4d} ETFs")

    # ── 波动率类 ──
    vol_defs = {
        "vol_20d": (lambda s: volatility(s, 20) / 100, {}),
        "vol_60d": (lambda s: volatility(s, 60) / 100, {}),
        "boll_width": (lambda s: boll_width(s, 20), {}),
    }
    for fname, (fn, kwargs) in vol_defs.items():
        panel = _make_panel(close, fn, kwargs)
        if panel.notna().sum().sum() > 0:
            all_factors[fname] = panel
            log.info(
                f"  + {fname:20s}  {panel.shape[1]:4d} ETFs, {panel.notna().sum().sum():8d} obs"
            )

    # Parkinson volatility (needs high/low)
    for col in close.columns:
        try:
            s = close[col].dropna()
            h = ohlcv.get("high", pd.DataFrame()).get(col, s)
            l = ohlcv.get("low", pd.DataFrame()).get(col, s)
            all_factors.setdefault("parkinson_vol", {})[col] = parkinson_volatility(
                h, l, 20
            )
        except Exception:
            continue
    if "parkinson_vol" in all_factors:
        fp = pd.DataFrame(all_factors["parkinson_vol"]).reindex(close.index)
        all_factors["parkinson_vol"] = _ensure_no_inf(fp)
        log.info(f"  + parkinson_vol       {fp.shape[1]:4d} ETFs")

    # ── 量价类 ──
    volume = ohlcv.get("volume", pd.DataFrame())
    amount = ohlcv.get("amount", pd.DataFrame())
    if not volume.empty:
        vr = volume / volume.rolling(20).mean().replace(0, np.nan)
        all_factors["volume_ratio_20"] = _ensure_no_inf(vr.reindex(close.index))
        log.info(
            f"  + volume_ratio_20     {all_factors['volume_ratio_20'].shape[1]:4d} ETFs"
        )
    if not amount.empty:
        ar = amount / amount.rolling(20).mean().replace(0, np.nan)
        all_factors["amt_ratio_20"] = _ensure_no_inf(ar.reindex(close.index))
        log.info(
            f"  + amt_ratio_20        {all_factors['amt_ratio_20'].shape[1]:4d} ETFs"
        )

    log.info(f"  总因子数: {len(all_factors)}, 耗时: {time.time() - t0:.1f}s")
    return all_factors


# ════════════════════════════════════════════════════════════════
#  3. 因子深度评估
# ════════════════════════════════════════════════════════════════


def phase3_evaluate_factors(all_factors: dict[str, pd.DataFrame], data: dict) -> dict:
    log.info("\n" + "=" * 64)
    log.info("  阶段 3: 因子深度评估")
    log.info("=" * 64)

    close_eval = data["close"].loc[data["close"].index >= EVAL_START]
    t0 = time.time()
    ev = FactorEval()

    ret_5d = _forward_returns(close_eval, 5)
    ret_20d = _forward_returns(close_eval, 20)
    aligned = _align_factors(all_factors, ret_5d, EVAL_START, END, 30)
    aligned_20 = _align_factors(all_factors, ret_20d, EVAL_START, END, 30)

    results, ic_series_dict, group_returns_dict = [], {}, {}

    for fname, (panel, ret) in sorted(aligned.items()):
        try:
            ic5 = ev.ic(panel, ret, method="rank", min_stocks=30)
            s5 = ev.ic_summary(ic5)
            panel20, ret20 = aligned_20.get(fname, (None, None))
            s20 = (
                ev.ic_summary(ev.ic(panel20, ret20, method="rank", min_stocks=30))
                if panel20 is not None
                else {}
            )

            decay = ev.ic_decay(panel, close_eval, max_lag=10, min_stocks=30)
            grp = ev.group_returns(panel, ret, n_groups=5)
            spread = float(grp["mean"].iloc[-1] - grp["mean"].iloc[0])
            ls = ev.long_short(panel, ret, n_groups=5)
            ls_mean = float(ls.mean()) if ls is not None and len(ls) > 0 else None

            ic_series_dict[fname] = ic5
            group_returns_dict[fname] = grp

            results.append(
                {
                    "name": fname,
                    "ic_5d_mean": s5.get("mean_ic"),
                    "ic_5d_std": s5.get("std_ic"),
                    "ic_5d_ir": s5.get("ir"),
                    "ic_5d_p": s5.get("p_value"),
                    "ic_5d_pos_pct": s5.get("pos_pct"),
                    "ic_5d_n": s5.get("n_days", 0),
                    "ic_20d_mean": s20.get("mean_ic"),
                    "ic_20d_ir": s20.get("ir"),
                    "ic_20d_p": s20.get("p_value"),
                    "grp_spread": _rd(spread, 4),
                    "grp_spread_ann": _rd(spread * 252, 4),
                    "ls_mean": _rd(ls_mean, 6),
                    "ic_decay_lag1": _rd(
                        decay.iloc[0].mean() if len(decay) > 0 else None, 4
                    ),
                    "ic_decay_lag5": _rd(
                        decay.iloc[4].mean() if len(decay) > 4 else None, 4
                    ),
                }
            )
        except Exception as e:
            import traceback

            log.warning(f"  Factor {fname} failed: {e}\n{traceback.format_exc()[:200]}")
            results.append({"name": fname, "error": str(e)})

    # 相关性矩阵
    corr_data = {n: s for n, s in ic_series_dict.items() if len(s) > 10}
    corr_matrix = None
    if len(corr_data) >= 3:
        try:
            corr_matrix = (
                pd.DataFrame(corr_data).corr(method="spearman", min_periods=10).round(3)
            )
        except Exception:
            pass

    log.info(f"  评估因子: {len(results)}, 耗时: {time.time() - t0:.1f}s")
    return {
        "results": results,
        "ic_series": ic_series_dict,
        "group_returns": group_returns_dict,
        "corr_matrix": corr_matrix,
    }


# ════════════════════════════════════════════════════════════════
#  4. 趋势分析
# ════════════════════════════════════════════════════════════════


def phase4_trend_analysis(data: dict) -> dict:
    log.info("\n" + "=" * 64)
    log.info("  阶段 4: 趋势分析")
    log.info("=" * 64)

    close = data["close"]
    ohlcv = data["ohlcv"]
    code_info = data["code_info"]
    t0 = time.time()

    close_r = close.loc[close.index >= TREND_START]
    codes = [c for c in close_r.columns if close_r[c].notna().sum() >= MIN_DATA_TREND]

    # ── 品类趋势 ──
    cat_map = {c: classify_etf(code_info.get(c, {}).get("name", c)) for c in codes}
    trend_data: dict[str, dict] = {}

    # 多周期收益
    for code in codes[:5]:  # sample to check
        pass
    cat_returns = defaultdict(lambda: {"1m": [], "3m": []})
    for period, days in [("1m", 21), ("3m", 63)]:
        fr = close_r.pct_change(days)
        for code in codes:
            vals = fr[code].dropna()
            if len(vals) > 0:
                cat_returns[cat_map[code]][period].append(vals.iloc[-1])

    cat_trends = {}
    for cat, pr in cat_returns.items():
        r1m = np.nanmedian(pr["1m"]) * 100 if pr["1m"] else None
        r3m = np.nanmedian(pr["3m"]) * 100 if pr["3m"] else None
        cat_trends[cat] = {
            "n_etfs": len(pr["1m"]),
            "ret_1m_median": r1m,
            "ret_3m_median": r3m,
        }

    # ── 个体技术面 ──
    tech_signals = {}
    for code in codes:
        s = close_r[code].dropna()
        name = code_info.get(code, {}).get("name", code)
        cat = cat_map.get(code, "其他ETF")
        if len(s) < 30:
            continue

        try:
            # RSI(14)
            rsi_s = rsi(s, 14)
            rsi_v = float(rsi_s.iloc[-1]) if not rsi_s.empty else 50.0
            rsi_reg = (
                "OVERBOUGHT" if rsi_v > 70 else ("OVERSOLD" if rsi_v < 30 else "NORMAL")
            )

            # MACD
            dif, dea, _hist = macd(s)
            macd_reg = (
                "BULL_CROSS"
                if dif.iloc[-1] > dea.iloc[-1]
                and dif.iloc[:-5].mean() < dea.iloc[:-5].mean()
                else "BEAR_CROSS"
                if dif.iloc[-1] < dea.iloc[-1]
                and dif.iloc[:-5].mean() > dea.iloc[:-5].mean()
                else "BULLISH"
                if dif.iloc[-1] > dea.iloc[-1]
                else "BEARISH"
            )

            # Efficiency Ratio
            er = efficiency_ratio(s, 20)
            er_v = float(er.iloc[-1]) if not er.empty else 0.3
            er_reg = (
                "STRONG_TREND"
                if er_v > 0.6
                else ("WEAK_TREND" if er_v > 0.3 else "CHOPPY")
            )

            # Bollinger %B
            _mid, upper, lower = boll(s, 20)
            boll_pct = (s.iloc[-1] - lower.iloc[-1]) / (
                upper.iloc[-1] - lower.iloc[-1] + 1e-10
            )

            # 趋势方向 (MA排列)
            ma20 = s.rolling(20).mean()
            ma60 = s.rolling(60).mean() if len(s) >= 60 else None
            ma120 = s.rolling(120).mean() if len(s) >= 120 else None
            if ma60 is not None and ma120 is not None:
                if s.iloc[-1] > ma20.iloc[-1] > ma60.iloc[-1] > ma120.iloc[-1]:
                    tdir = "STRONG_UP"
                elif ma20.iloc[-1] > ma60.iloc[-1]:
                    tdir = "UP"
                elif s.iloc[-1] > ma20.iloc[-1]:
                    tdir = "WEAK_UP"
                elif ma20.iloc[-1] < ma60.iloc[-1]:
                    tdir = "DOWN"
                else:
                    tdir = "NEUTRAL"
            else:
                tdir = "NEUTRAL"

            # 动量加速度
            accel = momentum_acceleration(s)
            accel_v = float(accel.iloc[-1]) if not accel.empty else 0.0

            tech_signals[code] = {
                "code": code,
                "name": name,
                "category": cat,
                "rsi": _rd(rsi_v, 1),
                "rsi_regime": rsi_reg,
                "macd": macd_reg,
                "er": _rd(er_v, 3),
                "er_regime": er_reg,
                "bollinger_pctb": _rd(boll_pct, 3),
                "trend_direction": tdir,
                "momentum_accel": _rd(accel_v, 6),
                "ret_latest": _rd(float(s.pct_change().iloc[-1]) * 100, 2),
            }
        except Exception as e:
            tech_signals[code] = {
                "code": code,
                "name": name,
                "category": cat,
                "error": str(e),
            }

    log.info(f"  技术面: {len(tech_signals)} ETFs")
    log.info(f"  耗时: {time.time() - t0:.1f}s")
    return {"cat_trends": cat_trends, "tech_signals": tech_signals}


# ════════════════════════════════════════════════════════════════
#  5. 多维度评分
# ════════════════════════════════════════════════════════════════


def phase5_scoring(data: dict) -> list[dict]:
    log.info("\n" + "=" * 64)
    log.info("  阶段 5: 多维度评分")
    log.info("=" * 64)

    close = data["close"]
    ohlcv = data["ohlcv"]
    code_info = data["code_info"]
    t0 = time.time()

    close_r = close.loc[close.index >= RECENT_START]
    results = []

    for code in close_r.columns:
        name = code_info.get(code, {}).get("name", code)
        cat = classify_etf(name)
        s = close_r[code].dropna()
        if len(s) < MIN_DATA_SCORE:
            continue

        try:
            hist_df = pd.DataFrame({"close": s.values, "date": s.index})

            # 收益
            weighted_ret, _ret_m = score_return_from_hist(hist_df)

            # 风险
            risk_m = compute_risk_metrics_from_daily(hist_df)
            risk_s, _risk_d = score_risk(risk_m, cat)

            # 流动性
            hv = ohlcv.get("high", pd.DataFrame()).get(code, s)
            lv = ohlcv.get("low", pd.DataFrame()).get(code, s)
            av = ohlcv.get("amount", pd.DataFrame()).get(
                code, pd.Series(0.0, index=s.index)
            )
            liq_df = pd.DataFrame(
                {
                    "date": s.index.values,
                    "amount": av.reindex(s.index).fillna(0).values[: len(s)],
                    "high": hv.reindex(s.index).values[: len(s)],
                    "low": lv.reindex(s.index).values[: len(s)],
                    "close": s.values,
                }
            )
            liq_m = compute_liquidity_metrics(liq_df)
            liq_s, _liq_d = score_liquidity(liq_m)

            # 成本 (默认)
            cost_s, _cost_d = score_cost(0.50, 0.10)

            # 品类权重
            w = get_weights(cat)
            total = weighted_ret * w[0] + risk_s * w[1] + liq_s * w[2] + cost_s * w[3]

            results.append(
                {
                    "code": code,
                    "name": name,
                    "category": cat,
                    "total_score": _rd(total, 1),
                    "return_score": _rd(weighted_ret, 1),
                    "risk_score": _rd(risk_s, 1),
                    "liquidity_score": _rd(liq_s, 1),
                    "cost_score": _rd(cost_s, 1),
                    "adv_20d_wan": _rd(liq_m.get("adv_20d", 0), 0),
                    "vol_ann_pct": _rd(risk_m.get("vol", 0), 1),
                    "max_dd_pct": _rd(risk_m.get("mdd", 0), 1),
                    "liq_grade": liquidity_grade(liq_m.get("adv_20d", 0)),
                    "n_days": len(s),
                }
            )
        except Exception as e:
            continue

    results.sort(key=lambda r: r["total_score"], reverse=True)
    log.info(f"  评分: {len(results)} ETFs, 耗时: {time.time() - t0:.1f}s")
    return results


# ════════════════════════════════════════════════════════════════
#  6. 投资建议
# ════════════════════════════════════════════════════════════════


def phase6_recommendations(
    score_results: list[dict], tech_signals: dict, factor_eval: dict
) -> list[dict]:
    log.info("\n" + "=" * 64)
    log.info("  阶段 6: 投资建议")
    log.info("=" * 64)
    t0 = time.time()

    # 有效因子 (|IC| top-8)
    factor_results = [
        f for f in factor_eval.get("results", []) if f.get("ic_5d_mean") is not None
    ]
    factor_results.sort(key=lambda f: abs(f["ic_5d_mean"]), reverse=True)

    sc_map = {r["code"]: r for r in score_results}
    ts_map = {
        k: v
        for k, v in tech_signals.items()
        if isinstance(v, dict) and not v.get("error")
    }

    recommendations = []
    for code in set(list(sc_map.keys()) + list(ts_map.keys())):
        sd = sc_map.get(code, {})
        td = ts_map.get(code, {})
        name = sd.get("name") or td.get("name", code)
        cat = sd.get("category") or td.get("category", "其他ETF")

        base = sd.get("total_score", 0) / 100 if sd else 0.3
        trend = td.get("trend_direction", "NEUTRAL")
        tscore = {
            "STRONG_UP": 0.4,
            "UP": 0.2,
            "WEAK_UP": 0.1,
            "NEUTRAL": 0,
            "WEAK_DOWN": -0.1,
            "DOWN": -0.2,
        }.get(trend, 0)
        macd_v = td.get("macd", "BEARISH")
        mscore = {
            "BULL_CROSS": 0.3,
            "BULLISH": 0.15,
            "BEAR_CROSS": -0.2,
            "BEARISH": -0.1,
        }.get(macd_v, 0)
        rsi_val = td.get("rsi", 50)
        rscore = (
            0.15
            if (rsi_val and rsi_val < 30 and trend in ("UP", "WEAK_UP"))
            else (-0.1 if (rsi_val and rsi_val > 70) else 0)
        )
        accel = td.get("momentum_accel", 0)
        ascore = min(0.15, max(-0.15, float(accel) * 10)) if accel else 0

        final = max(-1, min(1, base + tscore + mscore + rscore + ascore))

        adv = sd.get("adv_20d_wan", 0)
        if trend in ("STRONG_UP", "UP") and final > 0.3 and adv > 200:
            rating = "BUY"
        elif final > 0.15 and trend not in ("DOWN", "WEAK_DOWN"):
            rating = "OVERWEIGHT"
        elif final < -0.2 or trend == "DOWN":
            rating = "AVOID" if final < -0.3 else "REDUCE"
        else:
            rating = "HOLD"

        parts = []
        if base > 0.6:
            parts.append("综合评分高")
        if trend in ("STRONG_UP", "UP"):
            parts.append("均线多头")
        elif trend == "DOWN":
            parts.append("均线空头")
        if macd_v == "BULL_CROSS":
            parts.append("MACD金叉")
        elif macd_v == "BEAR_CROSS":
            parts.append("MACD死叉")
        if rsi_val and rsi_val < 30:
            parts.append(f"RSI超卖({rsi_val:.0f})")
        elif rsi_val and rsi_val > 70:
            parts.append(f"RSI超买({rsi_val:.0f})")
        if td.get("er_regime") == "STRONG_TREND":
            parts.append("强趋势")
        if adv > 5000:
            parts.append("高流动性")

        recommendations.append(
            {
                "code": code,
                "name": name,
                "category": cat,
                "rating": rating,
                "final_score": _rd(final, 3),
                "trend": trend,
                "macd": macd_v,
                "rsi": rsi_val,
                "mo_accel": _rd(accel, 6) if accel else None,
                "adv_20d": adv,
                "vol": sd.get("vol_ann_pct"),
                "mdd": sd.get("max_dd_pct"),
                "rationale": "; ".join(parts) if parts else "中性",
                "score_return": sd.get("return_score"),
                "score_risk": sd.get("risk_score"),
                "score_liquidity": sd.get("liquidity_score"),
                "score_cost": sd.get("cost_score"),
            }
        )

    recommendations.sort(key=lambda r: r["final_score"], reverse=True)
    rc = pd.Series([r["rating"] for r in recommendations]).value_counts().to_dict()
    log.info(
        f"  建议: {len(recommendations)}, 评级: {rc}, 耗时: {time.time() - t0:.1f}s"
    )
    return recommendations


# ════════════════════════════════════════════════════════════════
#  7. 输出
# ════════════════════════════════════════════════════════════════


def phase7_output(
    loaded_data: dict,
    factor_eval: dict,
    trend_analysis: dict,
    score_results: list[dict],
    recommendations: list[dict],
):
    global global_t0
    log.info("\n" + "=" * 64)
    log.info("  阶段 7: 输出")
    log.info("=" * 64)

    OUT.mkdir(parents=True, exist_ok=True)
    t_elapsed = time.time() - global_t0
    close = loaded_data["close"]
    hk = loaded_data["hk"]

    # result.json
    valid_factors = sorted(
        [f for f in factor_eval.get("results", []) if f.get("ic_5d_mean") is not None],
        key=lambda f: abs(f["ic_5d_mean"]),
        reverse=True,
    )
    rc = pd.Series([r["rating"] for r in recommendations]).value_counts().to_dict()

    result = {
        "run_id": RUN_ID,
        "n_etfs_total": len(hk),
        "n_with_data": close.shape[1],
        "n_scored": len(score_results),
        "n_recommendations": len(recommendations),
        "date_range": {"start": START, "end": END},
        "top_factors": valid_factors[:10],
        "recommendation_summary": rc,
        "top10_picks": [
            {
                "code": r["code"],
                "name": r["name"][:20],
                "rating": r["rating"],
                "score": r["final_score"],
                "rationale": r["rationale"],
            }
            for r in recommendations[:10]
        ],
        "bottom10": [
            {
                "code": r["code"],
                "name": r["name"][:20],
                "rating": r["rating"],
                "score": r["final_score"],
                "rationale": r["rationale"],
            }
            for r in recommendations[-10:]
        ],
    }
    (OUT / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, default=str, indent=2), encoding="utf-8"
    )

    # Data files
    pd.DataFrame(recommendations).to_csv(OUT / "etf_recommendations.csv", index=False)
    pd.DataFrame(recommendations).to_parquet(
        OUT / "etf_recommendations.parquet", index=False
    )
    pd.DataFrame(score_results).to_csv(OUT / "etf_scoring.csv", index=False)
    pd.DataFrame(score_results).to_parquet(OUT / "etf_scoring.parquet", index=False)
    pd.DataFrame(valid_factors).to_csv(OUT / "factor_evaluation.csv", index=False)

    cat_df = (
        pd.DataFrame(trend_analysis.get("cat_trends", {}))
        .T.reset_index()
        .rename(columns={"index": "category"})
    )
    if not cat_df.empty:
        cat_df.to_csv(OUT / "category_trends.csv", index=False)

    corr = factor_eval.get("corr_matrix")
    if corr is not None:
        corr.to_csv(OUT / "factor_correlation.csv")

    # manifest
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": RUN_ID,
                "cmd": "uv run python3 scripts/data/etf_hk_comprehensive_analysis.py",
                "exit_code": 0,
                "elapsed_seconds": round(t_elapsed, 1),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 报告
    _write_report(
        loaded_data,
        factor_eval,
        trend_analysis,
        score_results,
        recommendations,
        t_elapsed,
    )

    log.info(f"\n{'=' * 64}")
    log.info(f"  输出: {OUT}")
    log.info(f"  耗时: {t_elapsed:.1f}s")
    log.info(f"{'=' * 64}")


def _write_report(
    loaded_data: dict,
    factor_eval: dict,
    trend_analysis: dict,
    score_results: list[dict],
    recommendations: list[dict],
    t_elapsed: float,
):
    close = loaded_data["close"]
    hk = loaded_data["hk"]
    valid_factors = sorted(
        [f for f in factor_eval.get("results", []) if f.get("ic_5d_mean") is not None],
        key=lambda f: abs(f["ic_5d_mean"]),
        reverse=True,
    )
    corr = factor_eval.get("corr_matrix")
    cat_trends = trend_analysis.get("cat_trends", {})
    tech_signals = trend_analysis.get("tech_signals", {})
    rc = pd.Series([r["rating"] for r in recommendations]).value_counts()

    lines = []
    W = lambda t: lines.append(t)
    H = lambda t: W(f"\n## {t}")
    T = lambda t: W(f"\n### {t}")

    W("# 港股 ETF 综合分析报告")
    W("")
    W(
        f"- ETF 注册总数: {len(hk)}, 有数据: {close.shape[1]}, 评分: {len(score_results)}"
    )
    W(f"- 分析期: {EVAL_START} ~ {END}, 趋势检测: {TREND_START} ~ {END}")
    W(f"- 运行耗时: {t_elapsed:.1f}s\n")

    # 1. 数据覆盖
    H("1. 数据覆盖情况")
    dg = loaded_data.get("data_groups", {})
    W("| 完整度 | 数量 |")
    W("|--------|------|")
    for label, grp in dg.items():
        W(f"| {label} | {len(grp)} |")
    W("")
    W(f"- 因子评估池 (>=252天): {len(loaded_data['valid_1y'])}")
    W(f"- 趋势分析池 (>=60天):  {len(loaded_data['valid_recent'])}")

    # 2. 因子有效性
    H("2. 因子有效性排行榜")
    W("| 排名 | 因子 | IC(5d) | IR(5d) | p值 | IC(20d) | 分组收益 | 夏普差(年化) |")
    W("|------|------|--------|--------|-----|---------|---------|-------------|")
    for i, f in enumerate(valid_factors[:20], 1):
        sig = "*" if (f.get("ic_5d_p") is not None and f["ic_5d_p"] < 0.1) else ""
        ic5 = str(_rd(f.get("ic_5d_mean"), 4)) or "N/A"
        ir5 = str(_rd(f.get("ic_5d_ir"), 3)) or "N/A"
        pv = (
            f"{f['ic_5d_p']:.3f}"
            if f.get("ic_5d_p") is not None and not np.isnan(f["ic_5d_p"])
            else "N/A"
        )
        ic20 = str(_rd(f.get("ic_20d_mean"), 4)) or "N/A"
        sp = str(f.get("grp_spread", "N/A"))
        sp_a = str(f.get("grp_spread_ann", "N/A"))
        W(
            f"| {i:4d} | {f['name']:20s} | {ic5:>8s} | {ir5:>8s} | {pv:>5s} | {ic20:>8s} | {sp:>8s} | {sp_a:>8s} |"
        )

    # 3. 因子相关性
    if corr is not None:
        H("3. 因子相关性矩阵 (Top-8)")
        cols = corr.columns[:8]
        header = "| " + " | ".join(f"{c[:10]:>10s}" for c in cols) + " |"
        sep = "|-" + "-|-" * (len(cols) - 1) + "-|"
        W(header)
        W(sep)
        for idx in corr.index[:8]:
            row = " | ".join(f"{corr.loc[idx, c]:>10.2f}" for c in cols)
            W(f"| {idx[:10]:>10s} | {row} |")

    # 4. 品类趋势
    H("4. 品类趋势分析")
    W("| 品类 | ETF数 | 1月净值中位% | 3月净值中位% |")
    W("|------|-------|-------------|-------------|")
    for cat, v in sorted(
        cat_trends.items(), key=lambda kv: kv[1]["ret_1m_median"] or 0, reverse=True
    ):
        r1 = f"{v['ret_1m_median']:+.1f}" if v["ret_1m_median"] is not None else "N/A"
        r3 = f"{v['ret_3m_median']:+.1f}" if v["ret_3m_median"] is not None else "N/A"
        W(f"| {cat:15s} | {v['n_etfs']:5d} | {r1:>8s} | {r3:>8s} |")

    # 5. 投资建议汇总
    H("5. 投资建议汇总")
    rating_desc = {
        "BUY": "强趋势+高评分+高流动性",
        "OVERWEIGHT": "趋势偏多+中等评分",
        "HOLD": "中性/混合信号",
        "REDUCE": "弱势信号",
        "AVOID": "空头+低评分",
    }
    rating_order = ["BUY", "OVERWEIGHT", "HOLD", "REDUCE", "AVOID"]
    W("| 评级 | 数量 | 占比 | 含义 |")
    W("|------|------|------|------|")
    for rd in rating_order:
        c = int(rc.get(rd, 0))
        total = len(recommendations) or 1
        W(
            f"| {rd:>10s} | {c:4d} | {c / total * 100:.0f}% | {rating_desc.get(rd, '')} |"
        )

    # Top 20
    T("Top 20 推荐")
    W("| # | 代码 | 名称 | 品类 | 评级 | 综合分 | 趋势 | MACD | RSI | 理由 |")
    W("|---|------|------|------|------|--------|------|------|-----|------|")
    for i, r in enumerate(recommendations[:20], 1):
        n = str(r.get("name", ""))[:22]
        rat = r.get("rating", "")
        sc = r.get("final_score", 0)
        td = r.get("trend", "")
        md = r.get("macd", "")
        rs = str(r.get("rsi", ""))
        rl = r.get("rationale", "")[:30]
        W(
            f"| {i:3d} | {r['code']:10s} | {n:22s} | {r['category']:12s} | {rat:>10s} | {sc:.3f} | {td:>8s} | {md:>10s} | {rs:>5s} | {rl} |"
        )

    # Bottom 10
    T("Bottom 10 (回避/关注)")
    W("| # | 代码 | 名称 |品类|评级|综合分|趋势|理由|")
    W("|---|------|------|---|----|------|----|----|")
    for i, r in enumerate(recommendations[-10:][::-1], 1):
        n = str(r.get("name", ""))[:20]
        W(
            f"| {i:3d} | {r['code']:10s} | {n:20s} | {r['category'][:10]:10s} | {r['rating']:>10s} | {r['final_score']:.3f} | {r['trend']:>8s} | {r['rationale'][:30]:30s} |"
        )

    # 6. 品类精选
    H("6. 品类内精选")
    rec_by_cat = defaultdict(list)
    for r in recommendations:
        rec_by_cat[r["category"]].append(r)
    for cat in ["港股ETF", "科技ETF", "红利ETF", "跨境ETF", "SmartBetaETF", "商品ETF"]:
        if cat in rec_by_cat:
            items = sorted(
                rec_by_cat[cat], key=lambda x: x["final_score"], reverse=True
            )[:3]
            T(cat)
            W("| 代码 | 名称 | 评级 | 综合分 | 趋势 | 理由 |")
            W("|------|------|------|--------|------|------|")
            for r in items:
                W(
                    f"| {r['code']:10s} | {str(r['name'])[:22]:22s} | {r['rating']:>10s} | {r['final_score']:.3f} | {r['trend']:>8s} | {r['rationale'][:35]:35s} |"
                )

    # 7. 特殊信号
    H("7. 特殊交易信号")
    for label, cond_key, cond_val in [
        ("MACD 金叉 (潜在买入信号)", "macd", "BULL_CROSS"),
        ("RSI 超卖 (潜在反弹机会)", "rsi_regime", "OVERSOLD"),
        ("强上升趋势 (动量持仓)", "trend_direction", "STRONG_UP"),
        ("RSI 超买 (减仓/止盈)", "rsi_regime", "OVERBOUGHT"),
    ]:
        matched = [
            v
            for v in tech_signals.values()
            if isinstance(v, dict) and v.get(cond_key) == cond_val
        ]
        if matched:
            T(label)
            for s in matched[:8]:
                W(
                    f"- {s.get('name', '')} ({s.get('code', '')}) "
                    f"MACD={s.get('macd', '')} RSI={s.get('rsi', '')} 趋势={s.get('trend_direction', '')}"
                )

    # 8. 方法论
    H("8. 方法论")
    W("- 因子面板 → IC(5d/20d) Spearman秩相关")
    W("- 分组收益: 五分位多空差; 因子衰减: lag1~lag10")
    W("- 相关性矩阵: IC序列Spearman相关")
    W("- 评分: 收益+风险+流动+成本 × 品类权重")
    W("- 建议: 评分+趋势+MACD+RSI+动量加速")
    W("")
    W(f"*生成: {datetime.now(timezone.utc).isoformat()}*")

    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ════════════════════════════════════════════════════════════════
#  Main
# ════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    hk, coverage = phase0_data_check()
    loaded = phase1_load_data(hk)
    factors = phase2_compute_factors(loaded)
    feval = phase3_evaluate_factors(factors, loaded)
    trends = phase4_trend_analysis(loaded)
    scores = phase5_scoring(loaded)
    recs = phase6_recommendations(scores, trends["tech_signals"], feval)
    phase7_output(loaded, feval, trends, scores, recs)
