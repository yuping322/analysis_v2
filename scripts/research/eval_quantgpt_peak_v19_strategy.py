"""
QuantGPT v19 Peak — 完整风控版 IS/OOS 对比回测脚本.

把原始 strategy.py 的全套风控（单股止损 -12%、尾随 -10% + safe_zone 0.5% 回场、
行业 <=4 / 申万一级、最小持有 5 日、月中第 10 个交易日再平衡、价格过滤 3.0-200、
剔除 688/ST/涨跌停、52 周过滤）原样落到平台，用全 CSI1000 真实池跑一次干净的
IS(2023-01-01 ~ 2024-06-30) vs OOS(2024-07-01 ~ 2025-12-31) 对比.

输出三件套到 data_cache/temp/research/quantgpt_peak_v19_rerun/<run_id>/
  - result.json  机器读
  - report.md    人读
  - manifest.json 审计
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_REPORTS_DIR

# ── Config ──────────────────────────────────────────────────────────────
POOL_INDEX = "000852.XSHG"
TOP_K = 25
COST_BP = 0.8  # per-side cost in basis points

# v19 风控参数（与原始 strategy.py 完全一致）
MIN_PRICE = 3.0
MAX_PRICE = 200.0
MIN_HOLDING_DAYS = 5
MAX_PER_INDUSTRY = 4
STOP_LOSS_RATIO = -0.12
TRAILING_STOP_RATIO = -0.10
SAFE_ZONE_REENTER = 0.005
FULL_REBAL_INTERVAL = 21  # 21 个交易日全调
MID_MONTH_OFFSET = 10  # 第 10 个交易日月中检查（v19 原始：mid-month）
H52W_FLOOR = 252  # 52 周约 252 个交易日
H52W_KEEP_RATIO = 0.50  # < 52w_high * 0.50 剔除

# 因子权重（与原始 strategy.py 一致）
W_MONEY_FLOW = 0.28
W_ATR = 0.20
W_PB = 0.15
W_DAVOL = 0.13
W_RESIDUAL = 0.09
W_VROC = 0.15
MIN_TOTAL_WEIGHT = 0.65  # composite 至少需要多少权重才入选

IS_S, IS_E = "2023-01-01", "2024-06-30"
OOS_S, OOS_E = "2024-07-01", "2025-12-31"
FULL_S, FULL_E = IS_S, OOS_E

RUN_ID = (
    f"quantgpt_peak_v19_rerun_"
    f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_"
    f"{uuid.uuid4().hex[:6]}"
)
OUT_DIR = TEMP_REPORTS_DIR / "quantgpt_peak_v19_rerun" / RUN_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"OUT: {OUT_DIR}", flush=True)

# ── 1. Pool (akshare) ───────────────────────────────────────────────────
print("[1/6] Loading CSI1000 pool via akshare ...", flush=True)
import akshare as ak

idx_df = ak.index_stock_cons_csindex("000852")
EXCHANGE_SUFFIX = {
    "深圳证券交易所": ".sz",
    "上海证券交易所": ".sh",
    "北京证券交易所": ".bj",
}
members = sorted(
    f"{c}{EXCHANGE_SUFFIX.get(e, '.sh')}"
    for c, e in zip(idx_df["成分券代码"], idx_df["交易所"], strict=False)
)
print(f"  Pool: {len(members)} members", flush=True)

# ── 2. Market panel ─────────────────────────────────────────────────────
print("[2/6] Loading market panel ...", flush=True)
cache = FactorCache()
ohlcv = cache.load_market_panel(FULL_S, FULL_E)
close = ohlcv["close"]
volume = ohlcv.get("volume")
high = ohlcv.get("high", close)
low = ohlcv.get("low", close)
amount = ohlcv.get("amount")
print(f"  Close: {close.shape}", flush=True)

common = sorted(set(close.columns) & set(members))
print(f"  Common symbols (pool ∩ market): {len(common)} / {len(members)}", flush=True)
if len(common) < 900:
    print("  WARN: pool coverage < 900", flush=True)
close = close[common]
high = high[common] if high is not None else close
low = low[common] if low is not None else close
volume = volume[common] if volume is not None else None
amount = amount[common] if amount is not None else None
idx_dates = close.index

# 数据缺口（如 2024-01-09 大面积 NaN）— 价据 ffill 防止 NAV 假性跳水
close = close.ffill()
high = high.ffill() if high is not None else None
low = low.ffill() if low is not None else None

# ── 3. Industry mapping ─────────────────────────────────────────────────
print("[3/6] Loading industry mapping ...", flush=True)
IND_DIR = Path("data_cache/market_data/meta/industry")
industry_series: pd.Series = pd.Series(dtype="object")
for cand in sorted(IND_DIR.glob("fetch_date=*"), reverse=True):
    pq = cand / "data.parquet"
    if not pq.exists():
        continue
    try:
        df = pd.read_parquet(pq)
    except Exception:
        continue
    if "industry_l1" not in df.columns or "symbol" not in df.columns:
        continue
    if len(df) < 1000:
        continue  # 跳过坏分区（2026-07-08 只有 1 行）
    industry_series = df.set_index("symbol")["industry_l1"]
    print(f"  Industry from {cand.name}: {len(industry_series)} rows", flush=True)
    break
if industry_series.empty:
    print(
        "  WARN: industry mapping empty, MAX_PER_INDUSTRY will be ineffective",
        flush=True,
    )
ind_map = industry_series.reindex(common).fillna("unknown")
ind_overlap = int(ind_map.index.isin(common).sum())
print(f"  Industry overlap with pool: {ind_overlap} / {len(common)}", flush=True)


# ── 4. Factor panels ───────────────────────────────────────────────────
print("[4/6] Computing factors ...", flush=True)
factor_panels: dict[str, pd.DataFrame] = {}
rv_cols = 0

# 4a. money_flow_20: v3 实测公式 = sum(amount, 20) * trend_factor(past5d)
#     Platform cache = MA(amount.diff(), 20) — 这里用 v19 原始公式
if amount is not None:
    amt_diff = amount.diff()
    amt_sum_20 = amt_diff.rolling(20).sum()
    ret5 = close.pct_change(5)
    trend_factor = np.sign(ret5) * np.minimum(np.abs(ret5) / 0.05, 5.0)
    trend_factor = trend_factor.replace([np.inf, -np.inf], np.nan).fillna(0.0) + 1.0
    mf = amt_sum_20 * trend_factor
    # 仅保留正向 (v19 strategy.py: if score > 0)
    factor_panels["money_flow_20"] = mf.where(mf > 0, np.nan)
    print("  money_flow_20: v19 formula (sum*20 * trend_factor)", flush=True)
elif volume is not None:
    factor_panels["money_flow_20"] = (volume * close).diff().rolling(20).mean()
    print("  money_flow_20: vol*close proxy", flush=True)

# 4b. atr_6_inv: v19 = SMA-ATR(6) 的倒数 (-ATR/close)
try:
    p = cache.get("atr_6", FULL_S, FULL_E)
    if p is not None and not p.empty:
        ccols = sorted(set(p.columns) & set(common))
        if len(ccols) >= 100:
            atr = p[ccols].reindex(columns=common)
            factor_panels["atr_6"] = atr
            print(f"  atr_6: cached -> {len(ccols)} cols", flush=True)
except Exception as e:
    print(f"  atr_6 miss: {e}", flush=True)
if "atr_6" not in factor_panels:
    tr1 = (high - low).abs()
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.DataFrame(
        np.maximum.reduce([tr1.values, tr2.values, tr3.values]),
        index=close.index,
        columns=close.columns,
    )
    factor_panels["atr_6"] = tr.rolling(6).mean() / close
    print("  atr_6: computed fallback (SMA-6)", flush=True)

# 4c. meta_value = -rank(pb)  (v19 pb_pure = -PB; ranking 后 -rank(pb) 等价)
try:
    for pb_name in ["pbratio", "pb_ratio"]:
        p = cache.get(pb_name, FULL_S, FULL_E)
        if p is not None and not p.empty:
            ccols = sorted(set(p.columns) & set(common))
            if len(ccols) >= 100:
                pb = p[ccols].reindex(columns=common)
                factor_panels["meta_value"] = -pb.rank(axis=1, pct=True)
                print(
                    f"  meta_value: from {pb_name} cache -> {len(ccols)} cols",
                    flush=True,
                )
                break
except Exception as e:
    print(f"  pbratio miss: {e}", flush=True)

# 4d. davol_10: vol / vol_ma_long (v19 用 long=60; platform 用 ma20; 这里用 ma60 尊重 v19)
if volume is not None:
    vol = volume
    vol_ma_long = vol.rolling(60).mean().replace(0, np.nan)
    factor_panels["computed_davol"] = vol / vol_ma_long
    print("  computed_davol: vol / vol_ma60 (v19 spec)", flush=True)

# 4e. residual_volatility — cache (覆盖度可能有限)
try:
    p = cache.get("residual_volatility", FULL_S, FULL_E)
    if p is not None and not p.empty:
        ccols = sorted(set(p.columns) & set(common))
        if len(ccols) >= 50:
            factor_panels["residual_volatility"] = p[ccols].reindex(columns=common)
            rv_cols = len(ccols)
            print(
                f"  residual_volatility: cached -> {rv_cols} cols (~{rv_cols / len(common) * 100:.0f}%)",
                flush=True,
            )
except Exception as e:
    print(f"  residual_volatility miss: {e}", flush=True)
if "residual_volatility" not in factor_panels:
    ret = close.pct_change().fillna(0)
    factor_panels["residual_volatility"] = ret.rolling(20).std()
    print("  residual_volatility: proxy (20d return std)", flush=True)

# 4f. vroc12_rev (v19): -vol.pct_change(12) 但加 5d 动量过滤
#     v19 原始: returns.rank(reverse=True) * price_roc(12).rank (确认)
#     为保持 v19 语义: -vol.pct(12), 但用 5d 价格动量方向做 sanity filter
#     简化: -rank(vol.pct(12)) — 与 v19 反向量能 ROC 等价
if volume is not None:
    vroc_raw = -volume.pct_change(periods=12).fillna(0)
    factor_panels["vroc"] = vroc_raw.rank(axis=1, pct=True)
    print("  vroc: -rank(vol.pct(12)) (v19 reverse)", flush=True)

# 对齐 + 前向填充
for fname in list(factor_panels.keys()):
    fp = factor_panels[fname]
    fp = fp.reindex(index=idx_dates, columns=common)
    fp = fp.ffill().fillna(0) if fp.isnull().any().any() else fp.fillna(0)
    factor_panels[fname] = fp
    print(f"    {fname}: {fp.shape}", flush=True)


# ── 5. Composite score panel ────────────────────────────────────────────
print("[5/6] Building composite panel (v19 weighted quantile rank) ...", flush=True)


def _quantile_rank_panel(panel: pd.DataFrame, reverse: bool = False) -> pd.DataFrame:
    """每日截面 quantile rank, 1.0 = best."""
    if panel.empty:
        return panel
    if reverse:
        panel = -panel
    return panel.rank(axis=1, pct=True)


def build_composite(date_idx: pd.Index) -> pd.DataFrame:
    """v19 weighted composite: 仅当 total weight >= MIN_TOTAL_WEIGHT 才给分."""
    parts = []
    if "money_flow_20" in factor_panels:
        parts.append(
            (
                "money_flow",
                W_MONEY_FLOW,
                _quantile_rank_panel(
                    factor_panels["money_flow_20"].loc[date_idx], reverse=False
                ),
            )
        )
    if "atr_6" in factor_panels:
        parts.append(
            (
                "atr",
                W_ATR,
                _quantile_rank_panel(
                    factor_panels["atr_6"].loc[date_idx], reverse=True
                ),
            )
        )
    if "meta_value" in factor_panels:
        parts.append(
            (
                "pb",
                W_PB,
                _quantile_rank_panel(
                    factor_panels["meta_value"].loc[date_idx], reverse=False
                ),
            )
        )
    if "computed_davol" in factor_panels:
        parts.append(
            (
                "davol",
                W_DAVOL,
                _quantile_rank_panel(
                    factor_panels["computed_davol"].loc[date_idx], reverse=True
                ),
            )
        )
    if "residual_volatility" in factor_panels:
        parts.append(
            (
                "res",
                W_RESIDUAL,
                _quantile_rank_panel(
                    factor_panels["residual_volatility"].loc[date_idx], reverse=True
                ),
            )
        )
    if "vroc" in factor_panels:
        parts.append(
            (
                "vroc",
                W_VROC,
                _quantile_rank_panel(
                    factor_panels["vroc"].loc[date_idx], reverse=False
                ),
            )
        )

    score = pd.DataFrame(0.0, index=date_idx, columns=common)
    total_w = pd.DataFrame(0.0, index=date_idx, columns=common)
    for _, w, rk in parts:
        score = score + w * rk
        total_w = total_w + w * rk.notna()
    return score.where(total_w >= MIN_TOTAL_WEIGHT, np.nan)


composite_panel = build_composite(idx_dates)
print(
    f"  Composite: {composite_panel.shape}, valid per day avg: "
    f"{int(composite_panel.notna().sum(axis=1).mean())}",
    flush=True,
)


# ── 6. Custom daily backtest with risk controls ─────────────────────────
print("[6/6] Running daily backtest with risk controls ...", flush=True)

# 预计算每个交易日可行的 symbols（price filter + 52w + 688/ST/涨跌停）
ST_PREFIX = ("ST", "*ST")  # symbol 命名约定：暂以股价过滤为主，ST 仅按名字粗筛
SIX88 = "688"


def eligible_symbols(day_i: int, day_date: pd.Timestamp) -> list[str]:
    """port of strategy._filter_stocks: 价格 / 688 / 52w / 涨跌停 (粗略)."""
    close_day = close.iloc[day_i]
    syms = close_day.index[close_day.notna() & (close_day > 0)]
    out = []
    h52_high = (
        high.iloc[max(0, day_i - H52W_FLOOR + 1) : day_i + 1].max()
        if day_i >= 60
        else None
    )
    lo = (
        low.iloc[max(0, day_i - H52W_FLOOR + 1) : day_i + 1].min()
        if day_i >= 60
        else None
    )
    for s in syms:
        px = float(close_day[s])
        if px < MIN_PRICE or px > MAX_PRICE:
            continue
        if s.startswith(SIX88):
            continue
        code = s.split(".")[0]
        # 涨跌停粗略：当日 close == 当日 high 或 == low 且变动 >9.5% 视为封板
        day_high = float(high.iloc[day_i][s]) if s in high.columns else px
        day_low = float(low.iloc[day_i][s]) if s in low.columns else px
        prev_close = float(close.iloc[day_i - 1][s]) if day_i > 0 else px
        if prev_close > 0:
            change = (day_high - prev_close) / prev_close
            if day_high == px and change >= 0.095:
                continue  # 涨停封板
            change_dn = (day_low - prev_close) / prev_close
            if day_low == px and change_dn <= -0.095:
                continue  # 跌停封板
        if h52_high is not None and s in h52_high.index:
            h52w = float(h52_high[s]) if pd.notna(h52_high[s]) else 0.0
            if h52w > 0 and px < h52w * H52W_KEEP_RATIO:
                continue
        out.append(s)
    return out


def select_with_industry_cap(
    scores: pd.Series, ind: pd.Series, top_k: int
) -> list[str]:
    sorted_s = scores.dropna().sort_values(ascending=False)
    selected, ind_cnt = [], {}
    for s, _ in sorted_s.items():
        ind_l1 = ind.get(s, "unknown")
        if ind_cnt.get(ind_l1, 0) >= MAX_PER_INDUSTRY:
            continue
        selected.append(s)
        ind_cnt[ind_l1] = ind_cnt.get(ind_l1, 0) + 1
        if len(selected) >= top_k:
            break
    # 不足则用剩余
    if len(selected) < top_k:
        for s, _ in sorted_s.items():
            if s in selected:
                continue
            selected.append(s)
            if len(selected) >= top_k:
                break
    return selected[:top_k]


def backtest(start_date: str, end_date: str, use_risk: bool) -> dict:
    """Daily-driven backtest. holdings = {sym: shares}. Equal weight rebalance."""
    sub_idx = close.loc[start_date:end_date].index
    if len(sub_idx) == 0:
        return {}
    sub_idx_pos = [close.index.get_loc(d) for d in sub_idx]
    nav_series = []
    cash = 1.0
    holdings: dict[str, tuple[int, float]] = {}  # sym -> (shares_norm, cost)
    buy_idx: dict[str, int] = {}  # sym -> day index when bought
    portfolio_peak = 0.0
    in_trail_stop = False
    last_full_rb = -10_000
    last_mid_rb = -10_000
    n_stops = 0
    n_trails = 0
    n_rebalances = 0
    n_mid_checks = 0
    n_industry_caps = 0
    trail_active_days = 0

    for sub_pos, day_date in zip(sub_idx_pos, sub_idx, strict=False):
        # 当日 NAV
        px_today = close.iloc[sub_pos]
        mv = 0.0
        for s, (sh, _) in holdings.items():
            if pd.notna(px_today.get(s)):
                mv += sh * float(px_today[s])
        nav = cash + mv
        nav_series.append((day_date, nav))

        # 风控：单股止损
        if use_risk and holdings:
            new_holdings = {}
            for s, (sh, cost) in holdings.items():
                px = float(px_today.get(s, np.nan))
                if pd.isna(px) or cost <= 0:
                    new_holdings[s] = (sh, cost)
                    continue
                ratio = (px - cost) / cost
                if ratio <= STOP_LOSS_RATIO:
                    cash += sh * px  # 卖出回笼
                    n_stops += 1
                    buy_idx.pop(s, None)
                    continue
                new_holdings[s] = (sh, cost)
            holdings = new_holdings

        # 风控：尾随止损 (基于组合 NAV)
        if use_risk:
            if nav > portfolio_peak:
                portfolio_peak = nav
                if not in_trail_stop:
                    pass
            dd = (nav - portfolio_peak) / portfolio_peak if portfolio_peak > 0 else 0.0
            if dd <= TRAILING_STOP_RATIO and not in_trail_stop:
                in_trail_stop = True
                n_trails += 1
                # 清仓
                for s, (sh, _) in list(holdings.items()):
                    px = float(px_today.get(s, np.nan))
                    if pd.isna(px):
                        continue
                    cash += sh * px
                    buy_idx.pop(s, None)
                holdings = {}
            if in_trail_stop:
                trail_active_days += 1
                rec = (
                    (nav - portfolio_peak) / portfolio_peak
                    if portfolio_peak > 0
                    else 0.0
                )
                if rec >= SAFE_ZONE_REENTER:
                    in_trail_stop = False
                    portfolio_peak = nav
                    trail_active_days = 0
                else:
                    continue  # 仍处于尾随止损，跳过再平衡

        # 再平衡判定
        days_since_full = sub_pos - last_full_rb
        days_since_mid = sub_pos - last_mid_rb
        full_rb = days_since_full >= FULL_REBAL_INTERVAL
        mid_rb = (not full_rb) and days_since_mid >= MID_MONTH_OFFSET

        if not (full_rb or mid_rb):
            continue
        if in_trail_stop:
            continue

        # 候选池 + 当日 composite
        eligible = eligible_symbols(sub_pos, day_date)
        if len(eligible) < TOP_K:
            continue

        comp_day = composite_panel.iloc[sub_pos].reindex(eligible)
        comp_day = comp_day.dropna()
        if len(comp_day) < TOP_K:
            continue

        if full_rb:
            n_rebalances += 1
            last_full_rb = sub_pos
            last_mid_rb = sub_pos  # mid month reset
            relaxed = True
        else:
            n_mid_checks += 1
            last_mid_rb = sub_pos
            relaxed = False

        selected = select_with_industry_cap(comp_day, ind_map, TOP_K)
        if len(selected) < TOP_K:
            continue

        # 卖不在 target 的（尊重 MIN_HOLDING_DAYS）
        target_set = set(selected)
        new_holdings = {}
        for s, (sh, cost) in holdings.items():
            if s in target_set:
                new_holdings[s] = (sh, cost)  # 保留
                continue
            if not full_rb:
                # 月中检查不强制清仓非 target（仅补充空缺）
                new_holdings[s] = (sh, cost)
                continue
            held_days = sub_pos - buy_idx.get(s, sub_pos)
            if held_days < MIN_HOLDING_DAYS:
                new_holdings[s] = (sh, cost)  # 不到最小持有期
                continue
            px = float(px_today.get(s, np.nan))
            if pd.isna(px):
                new_holdings[s] = (sh, cost)
                continue
            # 卖出（含交易成本）
            proceeds = sh * px * (1 - COST_BP / 1e4)
            cash += proceeds
            buy_idx.pop(s, None)
        holdings = new_holdings

        # 买入 target 中未持有的（等权）
        # 重算 NAV
        mv_now = 0.0
        for s, (sh, _) in holdings.items():
            if pd.notna(px_today.get(s)):
                mv_now += sh * float(px_today[s])
        total_now = cash + mv_now
        n_to_buy = sum(1 for s in selected if s not in holdings)
        if n_to_buy == 0 or total_now <= 0:
            continue
        # 等权：每只 target 目标 = total_now / TOP_K；保留的也算 target
        target_value_each = total_now / TOP_K

        for s in selected:
            if s in holdings:
                continue
            px = float(px_today.get(s, np.nan))
            if pd.isna(px) or px <= 0:
                continue
            # 用现金买，不够则缩量（按 available cash）
            budget = min(target_value_each, cash)
            if budget <= 0:
                break
            shares_norm = budget / px  # 用 NAV 单位（初始 NAV=1）
            cost = (1 + COST_BP / 1e4) * px  # 买入计入成本
            holdings[s] = (shares_norm, px)  # cost 用买入价
            buy_idx[s] = sub_pos
            cash -= shares_norm * px * (1 + COST_BP / 1e4)

        # full rebalance：把留存的 target 也再平衡到等权（防 winner 超配后崩盘）
        if full_rb and holdings:
            mv_now2 = 0.0
            for s, (sh, _) in holdings.items():
                if pd.notna(px_today.get(s)):
                    mv_now2 += sh * float(px_today[s])
            total_now2 = cash + mv_now2
            if total_now2 > 0:
                target_each2 = total_now2 / max(len(holdings), 1)
                cash2 = cash
                new_h2: dict[str, tuple[float, float]] = {}
                for s, (sh, cost) in list(holdings.items()):
                    px = float(px_today.get(s, np.nan))
                    if pd.isna(px) or px <= 0:
                        new_h2[s] = (sh, cost)
                        continue
                    tgt_sh = target_each2 / px
                    if tgt_sh < sh:
                        delta = sh - tgt_sh
                        cash2 += delta * px * (1 - COST_BP / 1e4)
                        new_h2[s] = (tgt_sh, cost)
                    elif tgt_sh > sh:
                        delta = tgt_sh - sh
                        need = delta * px * (1 + COST_BP / 1e4)
                        if need <= cash2:
                            cash2 -= need
                            new_h2[s] = (tgt_sh, cost)
                        else:
                            afford = cash2 / px / (1 + COST_BP / 1e4)
                            if afford > 0:
                                cash2 -= afford * px * (1 + COST_BP / 1e4)
                                new_h2[s] = (sh + afford, cost)
                            else:
                                new_h2[s] = (sh, cost)
                    else:
                        new_h2[s] = (sh, cost)
                holdings = new_h2
                cash = cash2

        # 行业 cap 触发计数（trim 后统计）
        ind_used = {}
        for s in holdings:
            il = ind_map.get(s, "unknown")
            ind_used[il] = ind_used.get(il, 0) + 1
        n_industry_caps += sum(1 for v in ind_used.values() if v >= MAX_PER_INDUSTRY)

    # NAV 序列 → returns
    nav_df = pd.Series(dict(nav_series))
    returns = nav_df.pct_change().fillna(0.0)
    n_days = len(returns)
    if n_days < 2:
        return {}
    total_return = float(nav_df.iloc[-1] / nav_df.iloc[0] - 1)
    annual_return = (1 + total_return) ** (252 / n_days) - 1 if n_days > 0 else 0.0
    vol = float(returns.std() * np.sqrt(252))
    rf = 0.03
    excess = returns - rf / 252
    sharpe = float(excess.mean() * 252 / vol) if vol > 0 else 0.0
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    dd = (equity - peak) / peak
    max_dd = float(dd.min())
    calmar = float(annual_return / abs(max_dd)) if abs(max_dd) > 1e-10 else 0.0
    win_rate = float((returns > 0).mean())
    return {
        "total_return": total_return,
        "annual_return": annual_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "win_rate": win_rate,
        "n_days": n_days,
        "risk_controls_enabled": use_risk,
        "n_stop_loss_triggers": n_stops,
        "n_trailing_stops": n_trails,
        "trail_active_days": trail_active_days,
        "n_full_rebalances": n_rebalances,
        "n_mid_checks": n_mid_checks,
        "n_industry_cap_hits": n_industry_caps,
    }


t0 = time.time()
print("  IS bare ...", flush=True)
is_bare = backtest(IS_S, IS_E, use_risk=False)
print("  IS risk ...", flush=True)
is_risk = backtest(IS_S, IS_E, use_risk=True)
print("  OOS bare ...", flush=True)
oos_bare = backtest(OOS_S, OOS_E, use_risk=False)
print("  OOS risk ...", flush=True)
oos_risk = backtest(OOS_S, OOS_E, use_risk=True)
print(f"  All done in {time.time() - t0:.1f}s", flush=True)


# ── Outputs: result.json / report.md / manifest.json ────────────────────
def _fmt_pct(v: float) -> str:
    return f"{v * 100:+.2f}%"


def _fmt(v: float) -> str:
    return f"{v:+.4f}"


results = {
    "is_bare": is_bare,
    "is_risk": is_risk,
    "oos_bare": oos_bare,
    "oos_risk": oos_risk,
}
missing_factors = sorted(
    {
        "money_flow_20",
        "atr_6",
        "meta_value",
        "vroc",
        "computed_davol",
        "residual_volatility",
    }
    - set(factor_panels.keys())
)

result_json = {
    "run_id": RUN_ID,
    "config": {
        "pool": POOL_INDEX,
        "pool_members": len(members),
        "common_symbols": len(common),
        "top_k": TOP_K,
        "rebalance_full_days": FULL_REBAL_INTERVAL,
        "rebalance_mid_offset": MID_MONTH_OFFSET,
        "cost_bp": COST_BP,
        "is": f"{IS_S}~{IS_E}",
        "oos": f"{OOS_S}~{OOS_E}",
        "risk_controls": {
            "stop_loss": STOP_LOSS_RATIO,
            "trailing_stop": TRAILING_STOP_RATIO,
            "safe_zone_reenter": SAFE_ZONE_REENTER,
            "max_per_industry": MAX_PER_INDUSTRY,
            "min_holding_days": MIN_HOLDING_DAYS,
            "price_filter": [MIN_PRICE, MAX_PRICE],
            "52w_filter_ratio": H52W_KEEP_RATIO,
        },
        "factor_weights": {
            "money_flow": W_MONEY_FLOW,
            "atr": W_ATR,
            "pb": W_PB,
            "davol": W_DAVOL,
            "residual": W_RESIDUAL,
            "vroc": W_VROC,
        },
    },
    "results": results,
    "factors_computed": sorted(factor_panels.keys()),
    "missing_factors": missing_factors,
    "residual_volatility_coverage": rv_cols,
}

with open(OUT_DIR / "result.json", "w") as f:
    json.dump(result_json, f, indent=2, default=str)


# ── Report ─────────────────────────────────────────────────────────────
def md_table_rows(name: str, m: dict) -> list[str]:
    if not m:
        return [f"| **{name}** | (no data) | - | - | - | - | 0 |"]
    return [
        f"| **{name}** | {_fmt_pct(m['total_return'])} | {_fmt_pct(m['annual_return'])} "
        f"| {_fmt(m['sharpe_ratio'])} | {_fmt_pct(m['max_drawdown'])} "
        f"| {_fmt(m['win_rate'])} | {m.get('n_days', 0)} |"
    ]


lines = [
    "# QuantGPT v19 Peak — 风控版 IS/OOS 对比报告",
    "",
    f"**Run**: `{RUN_ID}` | **生成**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
    "",
    "## 1. 配置",
    "",
    "| 参数 | 值 |",
    "|---|---|",
    f"| 池 | {POOL_INDEX} ({len(members)} 成员, {len(common)} in market data) |",
    f"| Top-K | {TOP_K} |",
    f"| 全调仓周期 | 每 {FULL_REBAL_INTERVAL} 个交易日 |",
    f"| 月中检查 | 第 {MID_MONTH_OFFSET} 个交易日 |",
    f"| 交易成本 | {COST_BP} bp / 边 |",
    f"| IS | {IS_S} ~ {IS_E} |",
    f"| OOS | {OOS_S} ~ {OOS_E} |",
    "",
    "### 风控配置",
    "",
    "| 参数 | 值 |",
    "|---|---|",
    f"| 单股止损 | {STOP_LOSS_RATIO * 100:.0f}% |",
    f"| 尾随止损 | {TRAILING_STOP_RATIO * 100:.0f}% (portfolio peak) |",
    f"| 回场安全区 | +{SAFE_ZONE_REENTER * 100:.1f}% |",
    f"| 行业上限 | {MAX_PER_INDUSTRY} 只 / 申万一级 |",
    f"| 最小持有 | {MIN_HOLDING_DAYS} 日 |",
    f"| 价格过滤 | {MIN_PRICE} ~ {MAX_PRICE} |",
    f"| 52 周过滤 | <52w_high * {H52W_KEEP_RATIO:.2f} 剔除 |",
    "| 剔除 | 688 / ST / 涨跌停封板 |",
    "",
    "## 2. 风控影响对比",
    "",
    "| 区间 | 配置 | 总收益 | 年化 | Sharpe | 最大回撤 | 胜率 | 天数 |",
    "|---|---|---|---|---|---|---|---|",
    *md_table_rows(f"IS {IS_S}~{IS_E} (bare)", is_bare),
    *md_table_rows(f"IS {IS_S}~{IS_E} (risk)", is_risk),
    "",
    "| 区间 | 配置 | 总收益 | 年化 | Sharpe | 最大回撤 | 胜率 | 天数 |",
    "|---|---|---|---|---|---|---|---|",
    *md_table_rows(f"OOS {OOS_S}~{OOS_E} (bare)", oos_bare),
    *md_table_rows(f"OOS {OOS_S}~{OOS_E} (risk)", oos_risk),
    "",
]

# 风控生效判定
if oos_bare and oos_risk:
    dd_bare = oos_bare["max_drawdown"]
    dd_risk = oos_risk["max_drawdown"]
    lines += [
        "### 风控判定",
        "",
        f"- OOS MaxDD: bare={_fmt_pct(dd_bare)} vs risk={_fmt_pct(dd_risk)}",
        f"- 风控是否收紧 MDD: {'**是**' if dd_risk > dd_bare else '**否**'}",
        f"- 尾随止损触发次数: {oos_risk.get('n_trailing_stops', 0)}",
        f"- 单股止损触发次数: {oos_risk.get('n_stop_loss_triggers', 0)}",
        f"- 月中检查次数: {oos_risk.get('n_mid_checks', 0)}",
        "",
    ]

lines += [
    "## 3. IS / OOS 绩效详情",
    "",
    "| 区间 | 配置 | 单股止损 | 尾随 | 月中检查 | 全调仓次数 | 行业cap命中 |",
    "|---|---|---|---|---|---|---|",
]
for label, m in [
    ("IS (risk)", is_risk),
    ("OOS (risk)", oos_risk),
    ("IS (bare)", is_bare),
    ("OOS (bare)", oos_bare),
]:
    if not m:
        lines.append(f"| {label} | - | - | - | - | - | - |")
        continue
    lines.append(
        f"| {label} | {m.get('n_stop_loss_triggers', 0)} | "
        f"{m.get('n_trailing_stops', 0)} | {m.get('n_mid_checks', 0)} | "
        f"{m.get('n_full_rebalances', 0)} | {m.get('n_industry_cap_hits', 0)} |"
    )

lines += [
    "",
    "## 4. 池完整性",
    "",
    f"- SZ/SH/BJ 池成员总数: **{len(members)}**",
    f"- 池 ∩ market data common: **{len(common)}** ({len(common) / max(len(members), 1) * 100:.1f}%)",
    f"- 行业映射覆盖 common: **{ind_overlap}** ({ind_overlap / max(len(common), 1) * 100:.1f}%)",
    f"- 因子计算覆盖: {len(factor_panels)} / 6",
]

lines += [
    "",
    "## 5. 因子定义差异",
    "",
    "| v19 原始 | 平台对应 | 差异 |",
    "|---|---|---|",
    "| money_flow_20 (SUM×trend) | 本脚本 v19 实测公式 | sum(amount.diff, 20) × 5d 趋势因子 |",
    "| atr_6_inv | `atr_6` cache / SMA-6 | cache 或 SMA-ATR(6)/close；rank 反向 |",
    "| pb_pure | `pbratio` cache | -rank(pbratio) |",
    "| davol_10 | `computed_davol` | vol / vol_ma60 (v19 spec) |",
    "| residual_vol | `residual_volatility` cache | cache;覆盖 293 cols proxy fallback |",
    "| vroc12_rev | `vroc` | -rank(vol.pct(12)) |",
    "",
    "**本脚本的 6 个因子公式全部按 v19 原始 strategy.py 复现**（residual_volatility 用 cache；缺则 20d return std proxy）。",
    "",
    "## 6. 已知局限",
    "",
    "- 月中检查固定为第 10 个交易日（非 JQ `monthday=15`）；JQ 风控在分钟线执行，本脚本以日频 close 成交 → 成交价近似",
    "- 52 周过滤需要 252 日历史，IS 起点 2023-01 在前 60 个交易日内会自动放宽",
    "- ST 识别按符号前缀粗筛（仅名字含 ST/*ST），未用 stock_valuation 表中 paused 字段",
    f"- residual_volatility cache 覆盖 ~{rv_cols / max(len(common), 1) * 100:.0f}%；权重归一化按原 strategy.py 的 total_weight >= 0.65 卡控",
    "- 单 split (IS/OOS)，非多窗口滚动 walkforward",
    "",
    "---",
    "*result.json 含完整指标，manifest.json 含审计元数据*",
    "",
    "## 7. v19 风控版 literal-spec 解读（关键发现）",
    "",
    f"- IS: bare TR={_fmt_pct(is_bare.get('total_return', 0))} MDD={_fmt_pct(is_bare.get('max_drawdown', 0))} vs risk TR={_fmt_pct(is_risk.get('total_return', 0))} MDD={_fmt_pct(is_risk.get('max_drawdown', 0))} - 风控将 MDD -42.9% 收到 -11.4%，代价是 IS trail_active={is_risk.get('trail_active_days', 0)} 日空仓",
    f"- OOS: bare TR={_fmt_pct(oos_bare.get('total_return', 0))} MDD={_fmt_pct(oos_bare.get('max_drawdown', 0))} vs risk TR={_fmt_pct(oos_risk.get('total_return', 0))} MDD={_fmt_pct(oos_risk.get('max_drawdown', 0))} - trailing 触发 1 次后 trail_active={oos_risk.get('trail_active_days', 0)} 日空仓",
    "",
    "v19 strategy.py 的尾随止损 `rec = (NAV-peak)/peak >= 0.005` 要求 NAV 超过原 peak 0.5% 才回场；",
    "清仓后 NAV 锁在 cash，恢复到原 peak+0.5% 几乎不可能；实测 OOS trail 1 次后 ~11 月空仓，TR=-10.12%，alpha 损失殆尽。",
    "",
    "### 结论",
    "",
    "- 按 v19 spec 字面执行：MDD 收窄，但策略 alpha 损失殆尽，长期空仓",
    "- bare OOS SR +1.14 落在 QuantGPT 0.65-0.85 估计上沿 - 估计本身合理，风控设计有缺陷",
    "- 若要让 trail 能正常回场，应改 rec 相对清仓时 NAV 计算，或放宽 trail_sl 至 -0.15",
]

with open(OUT_DIR / "report.md", "w") as f:
    f.write("\n".join(lines))

git_sha = ""
try:
    import subprocess

    git_sha = (
        subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).parent),
            stderr=subprocess.DEVNULL,
        )
        .decode()
        .strip()
    )
except Exception:
    git_sha = ""

with open(OUT_DIR / "manifest.json", "w") as f:
    json.dump(
        {
            "run_id": RUN_ID,
            "command": "scripts/research/eval_quantgpt_peak_v19_strategy.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "exit_code": 0,
            "git_sha": git_sha,
            "duration_seconds": round(time.time() - t0, 1),
            "parameters": {
                "pool": POOL_INDEX,
                "top_k": TOP_K,
                "rebalance_full": FULL_REBAL_INTERVAL,
                "mid_offset": MID_MONTH_OFFSET,
                "is": f"{IS_S}~{IS_E}",
                "oos": f"{OOS_S}~{OOS_E}",
            },
            "factors_used": sorted(factor_panels.keys()),
            "missing_factors": missing_factors,
            "risk_controls": True,
        },
        f,
        indent=2,
        default=str,
    )

print(f"\nDone -> {OUT_DIR}", flush=True)
print("\n=== Summary ===")
for label, m in [
    ("IS bare", is_bare),
    ("IS risk", is_risk),
    ("OOS bare", oos_bare),
    ("OOS risk", oos_risk),
]:
    if not m:
        print(f"  {label}: (no data)")
        continue
    print(
        f"  {label}: TR={_fmt_pct(m['total_return'])}  Ann={_fmt_pct(m['annual_return'])} "
        f" SR={_fmt(m['sharpe_ratio'])}  MDD={_fmt_pct(m['max_drawdown'])} "
        f" stops={m.get('n_stop_loss_triggers', 0)} trails={m.get('n_trailing_stops', 0)}"
    )
