"""
DEPRECATED: 使用 `analysis-v2 eval comprehensive --factor X --mode all` 代替。

此文件为历史脚本，保留用于参考。请勿复制此文件的代码模式
(pd.read_parquet 直接遍历 / scipy.stats.spearmanr 自写 IC /
 groupby(industry).transform 自写中性化)。

替代方案：
- 因子读取: FactorCache().get(name, start, end)
- 因子评估: FactorEval.ic() / FactorEval.group_returns() / FactorEval.ic_decay()
- 综合评估: analysis-v2 eval comprehensive
- API 详见 docs/api_reference.md
"""

from __future__ import annotations

import os
import pathlib
import sys
import time
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 让 v4 的 helper 函数可被复用
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from scripts.comprehensive_factor_eval_v4 import (
    CACHE,
    END_DATE,
    OUTPUT_DIR,
    START_DATE,
    build_dividend_event_ttm,
    load_industry_daily,
    load_industry_mapping,
    load_limit_data,
    load_ohlcv,
    load_valuation_snapshot,
    make_compute_iciles,
    make_eval_panel,
)

# -----------------------------------------------------------------------------
# v5 新增因子构造
# -----------------------------------------------------------------------------


def build_defense_composite(defense: dict) -> pd.DataFrame | None:
    """4 维 rank 均值合成: Quality + Value + LowVol + Dividend"""
    parts = {}
    if "profitability" in defense:
        parts["Q"] = defense["profitability"].rank(axis=1, pct=True)
    if "value_composite" in defense:
        parts["V"] = defense["value_composite"].rank(axis=1, pct=True)
    if "volatility_60_inv" in defense:
        parts["L"] = defense["volatility_60_inv"].rank(axis=1, pct=True)
    if "dividend_yield" in defense:
        parts["D"] = defense["dividend_yield"].rank(axis=1, pct=True)
    if not parts:
        return None
    panel = sum(parts.values()) / len(parts)
    if isinstance(panel, pd.Series):
        return panel.to_frame("defense_composite_score")
    return panel


def _build_l1_panels(c, ind_mapping, min_stocks=3):
    """从 stock-level 数据等权构造 L1 行业面板.
    返回 (l1_close, sym_l1_dict), 覆盖所有在 ind_mapping 中且有价格数据的股票.
    """
    if ind_mapping is None or ind_mapping.empty:
        return None, {}
    sym_l1 = ind_mapping.drop_duplicates("symbol").set_index("symbol")["industry_l1"]
    stocks_in_c = sym_l1.index.intersection(c.columns)
    l1_groups = {}
    for sym in stocks_in_c:
        l = sym_l1[sym]
        l1_groups.setdefault(l, []).append(sym)
    l1_groups = {l: ss for l, ss in l1_groups.items() if len(ss) >= min_stocks}
    l1_close = pd.DataFrame({l1: c[ss].mean(axis=1) for l1, ss in l1_groups.items()})
    return l1_close, sym_l1.to_dict()


def build_industry_l1_momentum(c, ind_mapping):
    """L1 行业截面动量: stock-level 等权聚合, 绕过 ind_daily 的命名不符问题."""
    l1_close, sym_l1 = _build_l1_panels(c, ind_mapping)
    if l1_close is None:
        return {}
    l1_rets = l1_close.pct_change()
    out = {}
    for w in [20, 60]:
        l1_mom = l1_rets.rolling(w).mean()
        stock_panel = pd.DataFrame(
            np.nan, index=c.index, columns=c.columns, dtype=np.float64
        )
        for sym, l1 in sym_l1.items():
            if sym in c.columns and l1 in l1_mom.columns:
                stock_panel[sym] = l1_mom[l1].reindex(c.index)
        out[f"industry_l1_mom_{w}d"] = stock_panel
    return out


def build_industry_relative_strength(c, ind_mapping):
    """L1 行业相对强度 + 轮动信号, 基于 stock-level L1 面板."""
    l1_close, sym_l1 = _build_l1_panels(c, ind_mapping)
    if l1_close is None or not sym_l1:
        return {}
    l1_rets = l1_close.pct_change()
    out = {}
    l1_mom_20d = l1_rets.rolling(20).mean()
    l1_mom_60d = l1_rets.rolling(60).mean()
    r20 = c.pct_change(20)
    r60 = c.pct_change(60)
    rel20 = pd.DataFrame(np.nan, index=c.index, columns=c.columns, dtype=np.float64)
    rel60 = pd.DataFrame(np.nan, index=c.index, columns=c.columns, dtype=np.float64)
    rot = pd.DataFrame(np.nan, index=c.index, columns=c.columns, dtype=np.float64)
    for sym, l1 in sym_l1.items():
        if sym not in c.columns or l1 not in l1_mom_20d.columns:
            continue
        rel20[sym] = r20[sym] - l1_mom_20d[l1].reindex(c.index)
        rel60[sym] = r60[sym] - l1_mom_60d[l1].reindex(c.index)
        r_short = l1_mom_20d[l1].rank(pct=True)
        r_long = l1_mom_60d[l1].rank(pct=True)
        rot[sym] = (r_short - r_long).reindex(c.index)
    out["industry_relative_strength_20d"] = rel20
    out["industry_relative_strength_60d"] = rel60
    out["industry_rotation_signal"] = rot
    return out


def build_sector_volatility(c, ind_mapping):
    """L1 行业截面波动率: stock-level 等权聚合."""
    l1_close, sym_l1 = _build_l1_panels(c, ind_mapping)
    if l1_close is None:
        return {}
    l1_rets = l1_close.pct_change()
    l1_vol = l1_rets.rolling(20).std()
    stock_panel = pd.DataFrame(
        np.nan, index=c.index, columns=c.columns, dtype=np.float64
    )
    for sym, l1 in sym_l1.items():
        if sym in c.columns and l1 in l1_vol.columns:
            stock_panel[sym] = l1_vol[l1].reindex(c.index)
    return {"sector_vol_20": stock_panel}


def build_limit_consecutive_persistence(rets, c, limit_df):
    """连板持续性: 涨停后第 1/3/5 日 forward return"""
    out: dict = {}
    is_limit_up = (rets > 0.095).astype(float)
    out["limit_up_event_20d"] = is_limit_up.rolling(20, min_periods=5).max()

    for horizon in [1, 3, 5]:
        # 修复: fwd 从次日开盘起算, 避免把当天的 +10% 涨跌幅混入 forward return.
        # close(t+horizon) / close(t+1) - 1 表示"次日开盘买入到 horizon 日后的收益".
        fwd = (c.shift(-horizon) / c.shift(-1) - 1).iloc[:-horizon]
        fwd_aligned = fwd.reindex(c.index)
        masked = fwd_aligned.where(is_limit_up > 0)
        out[f"limit_up_fwd_{horizon}d"] = masked
    return out


def build_dt_composite(dt_amount, dt_bs, dt_str):
    """龙虎榜合成: 三因子的截面 rank 均值"""
    parts = []
    for p in [dt_amount, dt_bs, dt_str]:
        if p is None or p.empty:
            continue
        parts.append(p.rank(axis=1, pct=True))
    if not parts:
        return None
    panel = sum(parts) / len(parts)
    if isinstance(panel, pd.Series):
        return panel.to_frame("dt_composite")
    return panel


def build_block_composite(block_premium, block_volume):
    """大宗交易合成"""
    parts = []
    for p in [block_premium, block_volume]:
        if p is None or p.empty:
            continue
        parts.append(p.rank(axis=1, pct=True))
    if not parts:
        return None
    panel = sum(parts) / len(parts)
    if isinstance(panel, pd.Series):
        return panel.to_frame("block_composite")
    return panel


# -----------------------------------------------------------------------------
# v5 增量: 财务质量因子
# -----------------------------------------------------------------------------


def _load_quarterly_panel(parquet_dir):
    """读取按 report_date= 分区的 parquet 目录下最近若干期数据."""
    import pyarrow.parquet as pq

    if not os.path.isdir(parquet_dir):
        return pd.DataFrame()
    parts = sorted(p for p in os.listdir(parquet_dir) if p.startswith("report_date="))
    if not parts:
        return pd.DataFrame()
    frames = []
    for part in parts[-6:]:  # 取最近 6 个季度供 YoY 计算
        fp = f"{parquet_dir}/{part}/data.parquet"
        try:
            # 修复: parquet dataset 跨分区 schema 不一致 (date32 vs dictionary<string>),
            # pq.read_table 会走 dataset 合并报错. 改用 ParquetFile + read_row_group 读单个文件.
            df = pq.ParquetFile(fp).read_row_group(0).to_pandas()
            df["report_date"] = pd.to_datetime(part.split("=")[1])
            frames.append(df)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def build_quality_factors():
    """从财务 4 表构造 quality_* 因子 (Series by symbol, 最新一期的截面快照)."""
    q_root = "data_cache/market_data/quarterly"
    out = {}

    fi = _load_quarterly_panel(f"{q_root}/finance_indicators")
    if not fi.empty:
        fi["report_date"] = pd.to_datetime(fi["report_date"])
        fi_latest = fi.sort_values("report_date").drop_duplicates("symbol", keep="last")
        fi_latest = fi_latest.set_index("symbol")
        fi_latest.index = fi_latest.index.str.upper()

        for col, fname in [
            ("roe", "quality_roe"),
            ("roa", "quality_roa"),
            ("gross_profit_margin", "quality_gross_margin"),
            ("net_profit_margin", "quality_net_margin"),
            ("eps_yoy", "quality_eps_growth"),
            ("debt_to_asset", "quality_leverage"),
        ]:
            if col in fi_latest.columns:
                out[fname] = pd.to_numeric(fi_latest[col], errors="coerce").dropna()

    # quality_revenue_growth: 最近 5 期近似 YoY 增长
    if not fi.empty and "revenue" in fi.columns:
        fi_sorted = fi.sort_values("report_date")
        rev = pd.to_numeric(fi_sorted["revenue"], errors="coerce")
        rev_by_sym = rev.groupby(fi_sorted["symbol"].str.upper())
        rev_t = rev_by_sym.last()
        rev_t5 = rev_by_sym.nth(-5)
        out["quality_revenue_growth"] = (rev_t / rev_t5.replace(0, np.nan) - 1).dropna()

    # quality_dividend_coverage: dividend_interest_cash / |net_profit|
    cf = _load_quarterly_panel(f"{q_root}/financial_cashflow")
    inc = _load_quarterly_panel(f"{q_root}/financial_income")
    if not cf.empty and not inc.empty:
        cf["report_date"] = pd.to_datetime(cf["report_date"])
        inc["report_date"] = pd.to_datetime(inc["report_date"])
        cf_latest = (
            cf.sort_values("report_date")
            .drop_duplicates("symbol", keep="last")
            .set_index("symbol")
        )
        inc_latest = (
            inc.sort_values("report_date")
            .drop_duplicates("symbol", keep="last")
            .set_index("symbol")
        )
        cf_latest.index = cf_latest.index.str.upper()
        inc_latest.index = inc_latest.index.str.upper()
        if (
            "dividend_interest_cash" in cf_latest.columns
            and "net_profit" in inc_latest.columns
        ):
            div = pd.to_numeric(cf_latest["dividend_interest_cash"], errors="coerce")
            np_ = pd.to_numeric(inc_latest["net_profit"], errors="coerce").replace(
                0, np.nan
            )
            common = div.index.intersection(np_.index)
            coverage = (div.loc[common] / np_.loc[common].abs()).dropna()
            out["quality_dividend_coverage"] = coverage

    return out


# -----------------------------------------------------------------------------
# v5 main
# -----------------------------------------------------------------------------


def main() -> pd.DataFrame:
    print("=" * 90)
    print("  全面因子评估 v5 — 4 维度综合评分")
    print("=" * 90)

    # ---- 1. 数据加载 (复用 v4) ----
    print("\n[1/6] 加载数据...", flush=True)
    t0 = time.time()
    panels, _dates = load_ohlcv()
    c = panels["close"]
    v = panels["volume"]
    a = panels["amount"]
    h = panels["high"]
    l_ = panels["low"]
    tr_panel = panels["turnover_rate"]
    rets = c.pct_change()
    S = c.shape[1]
    print(f"  OHLCV: {S} stocks × {len(c)} days ({time.time() - t0:.1f}s)", flush=True)

    val_df = load_valuation_snapshot()
    ind_df = load_industry_mapping()
    ind_daily = load_industry_daily()
    limit_df = load_limit_data()

    fwd_rets = {
        p: (c.shift(-p) / c.values - 1)
        .iloc[:-p]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(how="all")
        for p in [1, 5, 10, 20]
    }

    eval_panel = make_eval_panel(fwd_rets)
    sparse_eval_panel = make_eval_panel(fwd_rets, min_stocks=10, min_dates=5)
    compute_iciles = make_compute_iciles(fwd_rets)

    all_factors: dict = defaultdict(list)

    def add_factors(cat: str, factor_dict: dict, min_stocks: int = 30) -> None:
        for name, fp in factor_dict.items():
            if fp is None or (hasattr(fp, "empty") and fp.empty):
                continue
            fp_clean = fp.dropna(how="all", axis=1)
            if fp_clean.shape[1] < min_stocks:
                continue
            r = sparse_eval_panel(fp_clean)
            if r:
                iciles = compute_iciles(fp_clean)
                r.update(iciles)
                all_factors[cat].append((name, r))

    def add_factors_sparse(cat: str, factor_dict: dict, min_stocks: int = 10) -> None:
        """用于低覆盖度因子的宽松 eval, 降低 min_stocks 到 10."""
        for name, fp in factor_dict.items():
            if fp is None or (hasattr(fp, "empty") and fp.empty):
                continue
            fp_clean = fp.dropna(how="all", axis=1)
            if fp_clean.shape[1] < min_stocks:
                continue
            r = eval_panel(fp_clean)
            if r:
                iciles = compute_iciles(fp_clean)
                r.update(iciles)
                all_factors[cat].append((name, r))

    def val_panel(col: str, invert: bool = False) -> pd.DataFrame | None:
        if col not in val_df.columns:
            return None
        s = val_df.set_index("symbol")[col].dropna()
        common = s.index.intersection(c.columns)
        if len(common) < 50:
            return None
        s = s[common]
        lo, hi = s.quantile(0.01), s.quantile(0.99)
        s = s.clip(lo, hi)
        if invert:
            s = 1.0 / s.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
            s = s.clip(-10, 10)
        return pd.DataFrame(
            np.tile(s.values, (len(c), 1)), index=c.index, columns=s.index
        ).astype(np.float64)

    # ---- 2. 防御底仓 (含 v5 增量) ----
    print("\n[2/6] 防御底仓...", end=" ", flush=True)
    st_def = time.time()
    defense: dict = {}

    profit = rets.rolling(60, min_periods=20).mean() / rets.rolling(
        60, min_periods=20
    ).std().replace(0, np.nan)
    defense["profitability"] = profit
    log_ret = np.log(c / c.shift(1))
    defense["quality_raw"] = log_ret.rolling(60, min_periods=20).mean() / rets.rolling(
        60, min_periods=20
    ).std().replace(0, np.nan)
    defense["quality_profitability"] = (
        rets.rolling(20, min_periods=15).apply(
            lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True
        )
        - 0.5
    )
    defense["roa_proxy"] = rets.rolling(20).mean() * 252
    defense["roe_proxy"] = rets.rolling(60).mean() * 252
    defense["accrual_proxy"] = -rets.rolling(60, min_periods=20).std()
    defense["earnings_stability"] = -rets.rolling(60).std() / rets.rolling(
        60
    ).mean().abs().replace(0, np.nan)
    defense["return_on_risk_20"] = rets.rolling(20).mean() / rets.rolling(
        20
    ).std().replace(0, np.nan)
    defense["return_on_risk_60"] = rets.rolling(60).mean() / rets.rolling(
        60
    ).std().replace(0, np.nan)
    defense["gain_loss_asym"] = rets.rolling(60).apply(
        lambda x: x[x > 0].sum() / abs(x[x < 0].sum()) if (x < 0).sum() > 3 else np.nan,
        raw=True,
    )
    defense["profit_ratio_20"] = rets.rolling(20).apply(
        lambda x: (x > 0).sum() / max((x < 0).sum(), 1), raw=True
    )
    defense["downside_protection"] = -rets.rolling(60).apply(
        lambda x: x[x < 0].mean() if (x < 0).sum() > 5 else np.nan, raw=True
    )

    for col in ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "peg_ratio"]:
        vp = val_panel(col, invert=True)
        if vp is not None:
            defense[f"value_{col.split('_')[0]}_inv"] = vp

    val_comps = [
        vv for k, vv in defense.items() if k.startswith("value_") and vv is not None
    ]
    if val_comps:
        # 修复: pd.concat(axis=1) 把 K 个 (T,N) panel 拼成 (T,K*N), mean(axis=1) 跨所有股票求均值
        # 后变成 1D Series (长度 T). 应该用按元素相加再除以 K, 这样每个 (date,symbol) cell 是
        # K 个 value 因子在该 cell 的均值.
        common_idx = val_comps[0].index
        common_cols = val_comps[0].columns
        aligned = [v.reindex(index=common_idx, columns=common_cols) for v in val_comps]
        val_comp = sum(aligned) / len(aligned)
        defense["value_composite"] = val_comp.reindex(index=c.index, columns=c.columns)

    vp_dv = val_panel("dv_ttm")
    if vp_dv is not None:
        defense["dividend_yield"] = vp_dv
        defense["dividend_yield_rank"] = vp_dv.rank(axis=1, pct=True)
    vp_dvr = val_panel("dv_ratio")
    if vp_dvr is not None:
        defense["dividend_payout_ratio"] = vp_dvr

    div_ttm_panel = build_dividend_event_ttm(c)
    if div_ttm_panel is not None:
        defense["dividend_ttm_event"] = div_ttm_panel
        div_3y_mean = div_ttm_panel.rolling("730D", min_periods=180).mean()
        defense["dividend_growth_3y"] = (
            div_ttm_panel / div_3y_mean.replace(0, np.nan)
        ).clip(0, 5)
        defense["dividend_stability_event"] = -div_ttm_panel.rolling(
            "365D", min_periods=180
        ).std()

    for w in [5, 10, 20, 60, 120]:
        if len(c) < w + 5:
            continue
        vol = rets.rolling(w, min_periods=max(5, w // 3)).std()
        defense[f"volatility_{w}"] = vol
        defense[f"volatility_{w}_inv"] = -vol
        if w >= 20:
            cum = (
                (1 + rets)
                .rolling(w)
                .apply(
                    lambda x: np.prod(1 + x) - 1 if len(x) == w else np.nan, raw=True
                )
            )
            defense[f"max_dd_{w}"] = -cum.rolling(w).min().fillna(0)

    for w in [20, 60]:
        defense[f"downside_risk_{w}"] = rets.rolling(w).apply(
            lambda x: np.sqrt((x[x < 0] ** 2).mean()) if (x < 0).sum() > 3 else np.nan,
            raw=True,
        )
        defense[f"var_95_{w}"] = rets.rolling(w).apply(
            lambda x: np.percentile(x, 5) if len(x) >= w // 2 else np.nan, raw=True
        )
        defense[f"cvar_95_{w}"] = rets.rolling(w).apply(
            lambda x: (
                x[x <= np.percentile(x, 5)].mean()
                if (x <= np.percentile(x, 5)).sum() > 2
                else np.nan
            ),
            raw=True,
        )

    for w in [20, 60, 120]:
        if len(c) < w:
            continue
        vol = rets.rolling(w).std().replace(0, np.nan)
        defense[f"sharpe_{w}"] = rets.rolling(w).mean() / vol
        defense[f"calmar_{w}"] = rets.rolling(w).mean() * 252 / (vol * np.sqrt(252))

    mkt_ret = rets.mean(axis=1)
    mkt_var = mkt_ret.rolling(60, min_periods=20).var().replace(0, np.nan)
    beta_parts = []
    for col in c.columns:
        cov = rets[col].rolling(60, min_periods=20).cov(mkt_ret)
        beta_parts.append((cov / mkt_var).to_frame(col))
    defense["beta_60"] = pd.concat(beta_parts, axis=1)
    defense["beta_sq"] = defense["beta_60"] ** 2
    resid_parts = []
    for col in c.columns:
        beta_s = defense["beta_60"][col]
        resid = rets[col] - beta_s * mkt_ret
        resid_vol = resid.rolling(60).std().to_frame(col)
        resid_parts.append(resid_vol)
    defense["specific_risk"] = pd.concat(resid_parts, axis=1)

    if "dividend_yield" in defense and "volatility_60_inv" in defense:
        defense["guotiao_div_lowvol"] = (
            defense["dividend_yield"].rank(axis=1, pct=True)
            + defense["volatility_60_inv"].rank(axis=1, pct=True)
        ) / 2
    if "profitability" in defense and "value_composite" in defense:
        defense["guotiao_qual_val"] = (
            defense["profitability"].rank(axis=1, pct=True)
            + defense["value_composite"].rank(axis=1, pct=True)
        ) / 2
    if "profitability" in defense:
        sz_inv = -np.log(c.rolling(20).mean())
        defense["small_quality"] = sz_inv.rank(axis=1, pct=True) * defense[
            "profitability"
        ].rank(axis=1, pct=True)
    defense["low_leverage"] = -defense.get("volatility_60", rets.rolling(60).std())
    if "dividend_yield" in defense:
        defense["div_lowvol_rank"] = (
            defense["dividend_yield"].rank(axis=1, pct=True) * 0.6
            + defense["volatility_60_inv"].rank(axis=1, pct=True) * 0.4
        )

    for w in [60, 120]:
        defense[f"tail_ratio_{w}"] = rets.rolling(w).apply(
            lambda x: (
                (x > np.percentile(x, 95)).mean()
                / ((x < np.percentile(x, 5)).mean() + 1e-6)
                if len(x) == w
                else np.nan
            ),
            raw=True,
        )
        defense[f"skew_{w}"] = rets.rolling(w).skew()
        defense[f"kurtosis_{w}"] = rets.rolling(w).kurt()
        defense[f"pain_index_{w}"] = rets.rolling(w).apply(
            lambda x: np.sqrt((x[x < 0] ** 2).sum()) if (x < 0).sum() > 5 else np.nan,
            raw=True,
        )

    # ★ v5 增量: 4 维合成
    defense_composite = build_defense_composite(defense)
    if defense_composite is not None:
        defense["defense_composite_score"] = defense_composite

    # ★ v5 增量: 财务质量因子 (用 finance_indicators/cashflow/income 当期快照 broadcast)
    quality_series = build_quality_factors()
    for qname, qseries in quality_series.items():
        common = qseries.index.intersection(c.columns)
        if len(common) < 50:
            continue
        s = qseries.loc[common]
        defense[qname] = pd.DataFrame(
            np.tile(s.values, (len(c), 1)), index=c.index, columns=s.index
        ).astype(np.float64)

    add_factors("1_防御底仓", defense)
    print(
        f"  {len(defense)} panels, {len(all_factors['1_防御底仓'])} OK ({time.time() - st_def:.1f}s)",
        flush=True,
    )

    # ---- 3. 进攻 Alpha (含 v5 增量) ----
    print("\n[3/6] 进攻 Alpha...", end=" ", flush=True)
    st_alpha = time.time()
    alpha: dict = {}

    for w in [5, 10, 20, 60]:
        if len(c) < w + 5:
            continue
        alpha[f"price_{w}d"] = c.pct_change(w)
        alpha[f"rank_{w}d"] = c.pct_change(w).rank(axis=1, pct=True)
        if w >= 20:
            alpha[f"momentum_{w}d"] = c.pct_change(w)

    if len(c) >= 30:
        ema1 = c.ewm(span=15, adjust=False).mean()
        ema2 = ema1.ewm(span=15, adjust=False).mean()
        ema3 = ema2.ewm(span=15, adjust=False).mean()
        alpha["trix_15d"] = (ema3 - ema3.shift(1)) / ema3.shift(1).replace(0, np.nan)

    for w in [20, 60]:
        if len(c) < w:
            continue
        ma = c.rolling(w).mean()
        std = c.rolling(w).std()
        bb_upper = ma + 2 * std
        bb_lower = ma - 2 * std
        alpha[f"bbic_{w}d"] = (bb_upper - c) / (bb_upper - bb_lower).replace(0, np.nan)

        # ★ L1 行业动量 + 相对强度 + 轮动 (stock-level 聚合, 替换原有 L3/L2 industry 因子)
    l1_factors = build_industry_l1_momentum(c, ind_df)
    alpha.update(l1_factors)
    rs_factors = build_industry_relative_strength(c, ind_df)
    alpha.update(rs_factors)
    sv_factors = build_sector_volatility(c, ind_df)
    alpha.update(sv_factors)

    # (原 L3 industry_mom / code-vs-name 匹配问题已删除)

    if a is not None and v is not None:
        for w in [5, 10, 20, 60]:
            signed_w = (rets > 0).astype(float) * v - (rets < 0).astype(float) * v
            vs = v.rolling(w, min_periods=max(3, w // 3)).sum().replace(0, np.nan)
            alpha[f"vpin_{w}"] = (
                signed_w.rolling(w, min_periods=max(3, w // 3)).sum().abs() / vs
            )
            alpha[f"order_imbalance_{w}"] = (
                signed_w.rolling(w, min_periods=max(3, w // 3)).sum() / vs
            )
            alpha[f"vpin_div_{w}"] = (
                alpha[f"vpin_{w}"] - alpha[f"vpin_{w}"].rolling(20).mean()
            )

    nh_dir = f"{CACHE}/north_holdings"
    if os.path.isdir(nh_dir):
        nh_dates = sorted(
            [d.split("=")[1] for d in os.listdir(nh_dir) if d.startswith("date=")]
        )
        nh_dates = [d for d in nh_dates if d >= START_DATE]
        all_nh = []
        for dt in nh_dates:
            try:
                df = pd.read_parquet(f"{nh_dir}/date={dt}")
                df["date"] = pd.to_datetime(dt)
                all_nh.append(df)
            except Exception:
                continue
        if all_nh:
            nh_full = pd.concat(all_nh, ignore_index=True)
            nh_full["symbol"] = nh_full["symbol"].str.upper()
            nh_panel = nh_full.pivot_table(
                index="date", columns="symbol", values="hold_ratio"
            )
            nh_panel = nh_panel.reindex(c.index, method="ffill").fillna(0)
            alpha["north_hold_ratio"] = nh_panel
            alpha["north_hold_change"] = nh_panel.diff()
            nh_mom_5d = nh_panel.pct_change(5)
            stock_mom_5d = c.pct_change(5)
            common = nh_mom_5d.columns.intersection(stock_mom_5d.columns)
            alpha["north_momentum_5d"] = nh_mom_5d
            alpha["north_divergence"] = stock_mom_5d[common] - nh_mom_5d[common]
            alpha["north_price_confirm"] = stock_mom_5d[common].rank(
                axis=1, pct=True
            ) - nh_mom_5d[common].rank(axis=1, pct=True)

    mf_dir = f"{CACHE}/money_flow"
    if os.path.isdir(mf_dir):
        mf_dates_all = sorted(
            [d.split("=")[1] for d in os.listdir(mf_dir) if d.startswith("date=")]
        )
        mf_dates = [d for d in mf_dates_all if START_DATE <= d <= END_DATE]
        all_mf = []
        for dt in mf_dates:
            try:
                df = pd.read_parquet(f"{mf_dir}/date={dt}")
                df["date"] = pd.to_datetime(dt)
                all_mf.append(df)
            except Exception:
                continue
        if all_mf:
            mf_full = pd.concat(all_mf, ignore_index=True)
            mf_full["symbol"] = mf_full["symbol"].str.upper()
            for col in [
                "main_force",
                "super_large",
                "large",
                "medium",
                "small",
                "total",
            ]:
                colname = f"{col}_net"
                if colname in mf_full.columns:
                    p = mf_full.pivot_table(
                        index="date", columns="symbol", values=colname, aggfunc="sum"
                    ).sort_index()
                    p = p.reindex(c.index).fillna(0)
                    alpha[f"mf_{col}_net"] = p
            if "main_force_net" in mf_full.columns and "small_net" in mf_full.columns:
                p_main = (
                    mf_full.pivot_table(
                        index="date",
                        columns="symbol",
                        values="main_force_net",
                        aggfunc="sum",
                    )
                    .reindex(c.index)
                    .fillna(0)
                )
                p_small = (
                    mf_full.pivot_table(
                        index="date",
                        columns="symbol",
                        values="small_net",
                        aggfunc="sum",
                    )
                    .reindex(c.index)
                    .fillna(0)
                )
                alpha["mf_main_force_ratio"] = p_main / (
                    p_main.abs() + p_small.abs() + 1
                )
                alpha["mf_retail_vs_main"] = p_small - p_main
            if "super_large_net" in mf_full.columns:
                p_sl = (
                    mf_full.pivot_table(
                        index="date",
                        columns="symbol",
                        values="super_large_net",
                        aggfunc="sum",
                    )
                    .reindex(c.index)
                    .fillna(0)
                )
                alpha["mf_super_large_cum_5d"] = p_sl.rolling(5).sum()

    if tr_panel is not None and a is not None:
        smart = (
            a > a.quantile(0.8, axis=1).to_frame().reindex(columns=a.columns)
        ).astype(float)
        alpha["smart_money_activity"] = smart.rolling(20).mean()

    # 龙虎榜 + 大宗
    dt_dir = f"{CACHE}/dragon_tiger"
    if os.path.isdir(dt_dir):
        dt_dates = sorted(
            [d.split("=")[1] for d in os.listdir(dt_dir) if d.startswith("date=")]
        )
        dt_dates = [d for d in dt_dates if START_DATE <= d <= END_DATE]
        all_dt = []
        for dt in dt_dates:
            try:
                df = pd.read_parquet(f"{dt_dir}/date={dt}")
                df["date"] = pd.to_datetime(dt)
                all_dt.append(df)
            except Exception:
                continue
        if all_dt:
            dt_full = pd.concat(all_dt, ignore_index=True)
            dt_full["symbol"] = dt_full["symbol"].str.upper()
            # 修复: dt schema 是 [date, symbol, reason, buy_amount, sell_amount, net_amount, rank]
            # 没有 buy_sell_ratio / strength. 主动合成这两个列让下游 dt_composite 能用.
            if "buy_amount" in dt_full.columns and "sell_amount" in dt_full.columns:
                dt_full["buy_sell_ratio"] = dt_full["buy_amount"] / dt_full[
                    "sell_amount"
                ].replace(0, np.nan)
            if "net_amount" in dt_full.columns:
                dt_full["strength"] = dt_full["net_amount"].abs()
            for col, name in [
                ("net_amount", "dt_net_amount"),
                ("buy_sell_ratio", "dt_buy_sell_ratio"),
                ("strength", "dt_strength"),
            ]:
                if col in dt_full.columns:
                    p = dt_full.pivot_table(
                        index="date", columns="symbol", values=col, aggfunc="first"
                    ).sort_index()
                    p = p.reindex(c.index)
                    alpha[name] = p

    bt_dir = f"{CACHE}/block_trade"
    if os.path.isdir(bt_dir):
        bt_dates = sorted(
            [d.split("=")[1] for d in os.listdir(bt_dir) if d.startswith("date=")]
        )
        bt_dates = [d for d in bt_dates if START_DATE <= d <= END_DATE]
        all_bt = []
        for dt in bt_dates:
            try:
                df = pd.read_parquet(f"{bt_dir}/date={dt}")
                df["date"] = pd.to_datetime(dt)
                all_bt.append(df)
            except Exception:
                continue
        if all_bt:
            bt_full = pd.concat(all_bt, ignore_index=True)
            bt_full["symbol"] = bt_full["symbol"].str.upper()
            # 修复: bt schema 是 [date, symbol, name, price, close, change_pct, volume, amount,
            # amount_to_float_ratio, trade_count, premium_rate, buyer_broker, seller_broker, rank]
            # 没有 volume_ratio / signal. 用 amount 作为量比代理 (成交活跃度), premium_rate 作 signal.
            if "amount" in bt_full.columns:
                bt_full["volume_ratio"] = bt_full["amount"]
            if "premium_rate" in bt_full.columns:
                bt_full["signal"] = bt_full["premium_rate"]
            if "premium_rate" in bt_full.columns:
                p = bt_full.pivot_table(
                    index="date",
                    columns="symbol",
                    values="premium_rate",
                    aggfunc="mean",
                ).sort_index()
                p = p.reindex(c.index)
                alpha["block_premium_rate"] = p
            if "volume_ratio" in bt_full.columns:
                p = bt_full.pivot_table(
                    index="date",
                    columns="symbol",
                    values="volume_ratio",
                    aggfunc="mean",
                ).sort_index()
                p = p.reindex(c.index)
                alpha["block_volume_ratio"] = p
            if "signal" in bt_full.columns:
                p = bt_full.pivot_table(
                    index="date", columns="symbol", values="signal", aggfunc="first"
                ).sort_index()
                p = p.reindex(c.index)
                alpha["block_signal"] = p

    # ★ v5 增量: 龙虎榜 + 大宗合成
    dt_comp = build_dt_composite(
        alpha.get("dt_net_amount"),
        alpha.get("dt_buy_sell_ratio"),
        alpha.get("dt_strength"),
    )
    if dt_comp is not None:
        alpha["dt_composite"] = dt_comp
    block_comp = build_block_composite(
        alpha.get("block_premium_rate"), alpha.get("block_volume_ratio")
    )
    if block_comp is not None:
        alpha["block_composite"] = block_comp

    # 密集因子用标准 eval
    add_factors("2_进攻Alpha", alpha)
    # 稀疏因子用宽松 eval (dt_composite, block_composite 等在 alpha 中, 但标准 eval 已过滤)
    # 单独用 add_factors_sparse 重新评估
    sparse_alpha = {}
    for sk in [
        "dt_composite",
        "block_composite",
        "dt_net_amount",
        "dt_buy_sell_ratio",
        "dt_strength",
        "block_premium_rate",
        "block_volume_ratio",
        "block_signal",
        "industry_l1_mom_20d",
        "industry_l1_mom_60d",
        "sector_vol_20",
        "industry_relative_strength_20d",
        "industry_relative_strength_60d",
        "industry_rotation_signal",
    ]:
        if sk in alpha:
            sparse_alpha[sk] = alpha[sk]
    if sparse_alpha:
        add_factors_sparse("2_进攻Alpha", sparse_alpha)

    print(
        f"  {len(alpha)} panels, {len(all_factors['2_进攻Alpha'])} OK ({time.time() - st_alpha:.1f}s)",
        flush=True,
    )

    # ---- 4. 小盘暴露 (复用 v4) ----
    print("\n[4/6] 小盘暴露...", end=" ", flush=True)
    st_smb = time.time()
    smb: dict = {}
    mcap_panel = val_panel("market_cap")
    if mcap_panel is not None:
        sz = np.log(mcap_panel.replace(0, np.nan))
        smb["size"] = sz
        smb["size_inv"] = -sz
        smb["size_rank"] = sz.rank(axis=1, pct=True)
        smb["mcap"] = mcap_panel
        smb["inv_mcap"] = 1.0 / mcap_panel.replace(0, np.nan)
        smb["size_sq"] = sz**2
        smb["size_cubed"] = sz**3
        smb["size_non_linear"] = sz**1.5
        smb["micro_cap"] = (sz.rank(axis=1, pct=True) < 0.1).astype(float)

    if "size_rank" in smb and "volatility_20" in defense:
        smb["small_lowvol"] = smb["size_rank"] * defense["volatility_20"].rank(
            axis=1, pct=True
        )
    if "size_rank" in smb and "profitability" in defense:
        smb["small_quality"] = smb["size_rank"] * defense["profitability"].rank(
            axis=1, pct=True
        )
    if "size_rank" in smb and "value_composite" in defense:
        smb["small_value"] = smb["size_rank"] * defense["value_composite"].rank(
            axis=1, pct=True
        )

    add_factors("3_小盘暴露", smb)
    print(
        f"  {len(smb)} panels, {len(all_factors['3_小盘暴露'])} OK ({time.time() - st_smb:.1f}s)",
        flush=True,
    )

    # ---- 5. 短线题材 (含 v5 增量) ----
    print("\n[5/6] 短线题材...", end=" ", flush=True)
    st_sent = time.time()
    sent: dict = {}

    if h is not None and l_ is not None:
        for w in [20, 60]:
            if len(c) < w:
                continue
            up_vol = v.where(rets > 0, 0).rolling(w).sum()
            dn_vol = v.where(rets < 0, 0).rolling(w).sum()
            sent[f"AR_{w}d"] = (h - c.shift(1)).rolling(w).sum() / (
                c.shift(1) - l_
            ).rolling(w).sum().replace(0, np.nan)
            sent[f"BR_{w}d"] = up_vol.rolling(w).sum() / dn_vol.rolling(
                w
            ).sum().replace(0, np.nan)

    for w in [12, 24]:
        if len(c) < w:
            continue
        sent[f"PSY_{w}d"] = (rets > 0).rolling(w).mean()

    for w in [20, 60]:
        if len(c) < w:
            continue
        av = v.where(rets > 0.01, 0).rolling(w).sum()
        bv = v.where((rets >= -0.01) & (rets <= 0.01), 0).rolling(w).sum()
        cv = v.where(rets < -0.01, 0).rolling(w).sum()
        sent[f"VR_{w}d"] = (av + bv / 2) / cv.replace(0, np.nan)

    if h is not None and l_ is not None:
        wvad = ((c - l_) - (h - c)) / (h - l_).replace(0, np.nan) * v
        sent["WVAD_20d"] = wvad.rolling(20).sum()
        sent["WVAD_60d"] = wvad.rolling(60).sum()

    if v is not None:
        sent["OBV_slope_20d"] = (v * np.sign(rets)).cumsum().pct_change(20)
        sent["force_index_20d"] = (c.diff() * v).rolling(20).mean()
        sent["CMF_20"] = (a - a.rolling(20).mean()) / a.rolling(20).std().replace(
            0, np.nan
        )

    if h is not None and l_ is not None:
        body = (c - l_).abs()
        upper_shadow = h - pd.concat([c, l_], axis=1).max(axis=1)
        sent["body_ratio_20d"] = body.rolling(20).mean() / (h - l_).rolling(
            20
        ).mean().replace(0, np.nan)
        sent["upper_shadow_ratio_20d"] = upper_shadow.rolling(20).mean() / (
            h - l_
        ).rolling(20).mean().replace(0, np.nan)
        sent["close_location_value"] = (c - l_) / (h - l_).replace(0, np.nan)

    for w in [2, 3, 5]:
        if len(rets) < w + 5:
            continue
        limit_up = (rets > 0.095).rolling(w).sum()
        sent[f"limit_up_{w}d_streak"] = limit_up / w
        limit_down = (rets < -0.095).rolling(w).sum()
        sent[f"limit_down_{w}d_streak"] = limit_down / w

    if limit_df is not None and len(limit_df) > 0 and "open_times" in limit_df.columns:
        seal_data = limit_df[["date", "symbol", "open_times", "limit_times"]].copy()
        seal_data["symbol"] = seal_data["symbol"].str.upper()
        seal_data["date"] = pd.to_datetime(seal_data["date"])
        seal_data = seal_data.drop_duplicates(["date", "symbol"], keep="last")
        seal_pivot = seal_data.pivot_table(
            index="date", columns="symbol", values="open_times", aggfunc="first"
        )
        seal_pivot = seal_pivot.reindex(c.index)
        sent["limit_seal_rate"] = 1.0 / (1.0 + seal_pivot.fillna(2))
        if "limit_times" in seal_data.columns:
            lt_pivot = seal_data.pivot_table(
                index="date", columns="symbol", values="limit_times", aggfunc="first"
            ).reindex(c.index)
            sent["limit_repeat_strength"] = lt_pivot

    sent["concept_heat"] = val_panel("turnover_ratio")
    if sent["concept_heat"] is not None:
        sent["concept_heat_rank"] = sent["concept_heat"].rank(axis=1, pct=True)

    bw_parts = []
    if tr_panel is not None and not tr_panel.empty:
        tr_w = tr_panel.rank(axis=1, pct=True)
        common = tr_w.columns.intersection(c.columns)
        bw_parts.append(tr_w[common])
    if "dividend_yield" in defense:
        dv_w = defense["dividend_yield"].rank(axis=1, pct=True)
        common = dv_w.columns.intersection(c.columns)
        bw_parts.append(dv_w[common])
    if bw_parts:
        bw_panel = sum(bw_parts) / len(bw_parts)
        sent["baker_wurgler_index"] = bw_panel

    # ★ v5 增量: 连板后持续性
    lcp = build_limit_consecutive_persistence(rets, c, limit_df)
    sent.update(lcp)

    add_factors("4_短线题材", sent)
    print(
        f"  {len(sent)} panels, {len(all_factors['4_短线题材'])} OK ({time.time() - st_sent:.1f}s)",
        flush=True,
    )

    # ---- 6. 输出 ----
    print("\n[6/6] 写结果 + Evaluator 综合评分...", flush=True)
    all_rows = []
    for cat, items in all_factors.items():
        for name, r in items:
            row = {"category": cat, "factor": name, **r}
            all_rows.append(row)

    results_df = pd.DataFrame(all_rows)
    out_csv = OUTPUT_DIR / "comprehensive_eval_v5.csv"
    out_parquet = OUTPUT_DIR / "comprehensive_eval_v5.parquet"
    results_df.to_csv(out_csv, index=False)
    results_df.to_parquet(out_parquet, index=False)

    def compute_score(row):
        ic = abs(row.get("ic_5d", 0) or 0)
        ir = row.get("ir_5d", 0) or 0
        pos = row.get("pos_5d", 0) or 0.5
        nd = row.get("n_dates_5d", 50) or 50
        return (
            ic
            * (1 + abs(ir) / max(abs(ir), 1))
            * (1 + abs(pos - 0.5) * 2)
            * min(nd / 150, 1)
            * 100
        )

    results_df["score"] = results_df.apply(compute_score, axis=1)
    results_df.to_csv(OUTPUT_DIR / "scored_eval_v5.csv", index=False)

    # ---- Evaluator 综合评分 (Top-3 per dim) ----
    print("\n[Evaluator] Top-3 per dim → 综合评分 (periods=1,5,10,20)...", flush=True)
    try:
        from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
        from analysis_v2.evaluation.unified_types import FactorSpec, UnifiedConfig

        ev = UnifiedEvaluator(
            config=UnifiedConfig(
                report_dir=str(OUTPUT_DIR / "evaluator_v5"),
                do_backtest=False,
                export_json=False,
                export_html=False,
            )
        )

        top3_per_dim: dict = {}
        for cat in ["1_防御底仓", "2_进攻Alpha", "3_小盘暴露", "4_短线题材"]:
            sub = results_df[results_df["category"] == cat].sort_values(
                "score", ascending=False
            )
            top3_per_dim[cat] = sub.head(3)["factor"].tolist()
            print(f"  {cat} Top 3: {top3_per_dim[cat]}")

        all_panels: dict = {}
        for cat, factors in top3_per_dim.items():
            for f in factors:
                if f in defense:
                    all_panels[f] = defense[f]
                elif f in alpha:
                    all_panels[f] = alpha[f]
                elif f in smb:
                    all_panels[f] = smb[f]
                elif f in sent:
                    all_panels[f] = sent[f]

        if all_panels:
            ev_results = {}
            for name, panel in all_panels.items():
                try:
                    cert = ev.evaluate(FactorSpec(name=name, panel=panel), close_data=c)
                    ev_results[name] = cert
                except Exception as exc:
                    print(f'    Factor "{name}" evaluation failed: {exc}')
                    ev_results[name] = None

            ev_rows = []
            for name, cert in ev_results.items():
                if cert is None or cert.quality_gate_result is None:
                    continue
                qg = cert.quality_gate_result
                row = {
                    "factor": name,
                    "ic_mean": getattr(qg.ic_analysis, "ic_mean", np.nan),
                    "ic_ir": getattr(qg.ic_analysis, "ic_ir", np.nan),
                    "ic_positive_ratio": getattr(
                        qg.ic_analysis, "ic_positive_ratio", np.nan
                    ),
                    "ic_significance": getattr(
                        qg.ic_analysis, "ic_significance", np.nan
                    ),
                    "spread_return": getattr(
                        qg.group_analysis, "spread_return", np.nan
                    ),
                    "annualized_spread": getattr(
                        qg.group_analysis, "annualized_spread", np.nan
                    ),
                    "total_score": cert.score_result.total_score
                    if cert.score_result
                    else np.nan,
                    "grade": cert.score_result.grade if cert.score_result else "N/A",
                }
                if qg.ic_analysis:
                    row["ic_5d"] = qg.ic_analysis.ic_by_period.get(5, np.nan)
                    row["ic_10d"] = qg.ic_analysis.ic_by_period.get(10, np.nan)
                    row["ic_20d"] = qg.ic_analysis.ic_by_period.get(20, np.nan)
                if cert.score_result and cert.score_result.dimension_scores:
                    for dim, sc in cert.score_result.dimension_scores.items():
                        row[f"dim_{dim}"] = sc
                ev_rows.append(row)

            ev_df = pd.DataFrame(ev_rows).sort_values("total_score", ascending=False)
            ev_df.to_csv(OUTPUT_DIR / "evaluator_v5_top.csv", index=False)
            print(f"  Evaluator 输出: {OUTPUT_DIR / 'evaluator_v5_top.csv'}")
            print(
                ev_df[["factor", "ic_ir", "total_score", "grade"]].to_string(
                    index=False
                )
            )
    except Exception as e:
        print(f"  Evaluator 集成失败 (非致命): {e}")
        import traceback

        traceback.print_exc()

    # ---- 总结 ----
    print(f"\n{'=' * 90}")
    print("  v5 评估完成")
    print(f"{'=' * 90}")
    print(f"  Total: {len(results_df)} factors, {S} stocks, {len(c)} days")
    for cat in ["1_防御底仓", "2_进攻Alpha", "3_小盘暴露", "4_短线题材"]:
        sub = results_df[results_df["category"] == cat]
        print(f"  {cat}: {len(sub)} factors")
    print(f"\n  Saved: {out_csv}")

    for cat, cat_label in [
        ("1_防御底仓", "防御底仓"),
        ("2_进攻Alpha", "进攻Alpha"),
        ("3_小盘暴露", "小盘暴露"),
        ("4_短线题材", "短线题材"),
    ]:
        sub = results_df[results_df["category"] == cat].sort_values(
            "score", ascending=False, na_position="last"
        )
        if len(sub) == 0:
            continue
        print(f"\n{'=' * 90}")
        print(f"  {cat_label} Top 5:")
        print(f"{'=' * 90}")
        for _, r in sub.head(5).iterrows():
            ic5 = r.get("ic_5d", np.nan)
            ir5 = r.get("ir_5d", np.nan)
            score = r.get("score", 0)
            print(
                f"  {r['factor']:35s} IC5d={ic5:+.4f} IR5d={ir5:+.4f} Score={score:.1f}"
            )

    return results_df


if __name__ == "__main__":
    main()
