"""
防御(Defense) + 进攻(Alpha) + 题材(Theme) 因子补充与评估

在 fast_batch_evaluator 的基础上：
1. 补充防御基本面因子（质量、估值、分红）
2. 补充 PIN/VPIN 因子（知情交易概率）
3. 补充 Baker-Wurgler 风格情绪复合指数
4. 统一评估 IC/IR/分组收益
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .fast_batch_evaluator import (
    load_raw_data,
    make_factors,
    fast_ic_eval,
    _load_cached_factors,
)

logger = logging.getLogger("factor_pool_ext")


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a.div(b.replace(0, np.nan))


def add_defense_quality(panels: dict, c: pd.DataFrame, o: pd.DataFrame,
                        h: pd.DataFrame, l: pd.DataFrame, v: pd.DataFrame,
                        a: pd.DataFrame, pe: pd.DataFrame | None,
                        mc: pd.DataFrame | None,
                        pb: pd.DataFrame | None,
                        ps: pd.DataFrame | None,
                        pcf: pd.DataFrame | None,
                        dv_ratio: pd.DataFrame | None,
                        dv_ttm: pd.DataFrame | None,
                        turnover_ratio: pd.DataFrame | None,
                        total_shares: pd.DataFrame | None,
                        rets: pd.DataFrame) -> dict:
    """补充防御底仓 — 质量 + 估值 + 分红因子"""
    _N = "defense"
    log_ret = np.log(c / c.shift(1))

    # ── 1. 盈利质量因子 ──
    # ROA proxy: profit margin × turnover = (return_vol) / (price_level)
    # 用 volatility-adjusted return 作为质量代理
    vol_60 = rets.rolling(60, min_periods=20).std()
    panels[f"{_N}_quality_raw"] = (
        log_ret.rolling(60, min_periods=20).mean() /
        vol_60.replace(0, np.nan)
    )

    # Accruals proxy: 价格趋势 vs 成交量趋势的背离
    mom_20 = c.pct_change(20)
    vol_ma20 = v.rolling(20).mean()
    panels[f"{_N}_accrual_proxy"] = (
        mom_20.rank(axis=1, pct=True) -
        (v / vol_ma20).rank(axis=1, pct=True)
    )

    # Profitability: 过去20天正收益占比
    pos_ratio = rets.rolling(20).apply(
        lambda x: (x > 0).mean() if len(x) == 20 else np.nan, raw=True)
    panels[f"{_N}_profitability"] = (pos_ratio - 0.5)  # centered

    # 价格稳定性（CV稳定度）
    cv_60 = vol_60 / c.rolling(60).mean().replace(0, np.nan)
    panels[f"{_N}_price_stability"] = (-cv_60)

    # ── 2. 估值因子（来自 valuation 数据）──
    if pe is not None and not pe.empty:
        panels["value_earnings_yield"] = 1.0 / pe.clip(lower=1e-10).replace(
            [np.inf, -np.inf, 0], np.nan)
    if pb is not None and not pb.empty:
        panels["value_book_to_price"] = 1.0 / pb.replace(0, np.nan)
        panels["value_pb_raw"] = np.log(pb.replace(0, np.nan).clip(lower=1))
    if ps is not None and not ps.empty:
        panels["value_ps_inv"] = 1.0 / ps.replace(0, np.nan)
    if pcf is not None and not pcf.empty:
        panels["value_pcf_inv"] = 1.0 / pcf.replace(0, np.nan)

    # 综合估值得分
    val_cols = [k for k in ["value_earnings_yield", "value_book_to_price",
                            "value_ps_inv", "value_pcf_inv"] if k in panels]
    if len(val_cols) >= 2:
        val_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in val_cols],
            axis=1, keys=val_cols
        )
        # group by date (level=0 in multiindex columns), average
        panels["value_composite"] = val_ranked.groupby(axis=1, level=0).mean()

    # ── 3. 分红因子（来自 valuation dv_ratio / dv_ttm）──
    if dv_ttm is not None and not dv_ttm.empty:
        panels["dividend_yield_ttm"] = dv_ttm
    if dv_ratio is not None and not dv_ratio.empty:
        panels["dividend_yield_trailing"] = dv_ratio

    # 分红稳定性（用 dv_ttm 的 rolling CV 衡量）
    if dv_ttm is not None and not dv_ttm.empty:
        dv_mean = dv_ttm.rolling(60, min_periods=10).mean()
        dv_std = dv_ttm.rolling(60, min_periods=10).std()
        panels["dividend_stability"] = -safe_div(dv_std, dv_mean)

    # 分红得分 = 股息率排名 + 稳定性排名
    div_cols = [k for k in ["dividend_yield_ttm", "dividend_stability"]
                if k in panels]
    if len(div_cols) >= 2:
        div_ranked = pd.concat(
            [panels[k].rank(axis=1, pct=True) for k in div_cols],
            axis=1, keys=div_cols
        )
        panels["dividend_score"] = div_ranked.groupby(axis=1, level=0).mean()

    # ── 4. 综合防御得分 ──
    def_cols = [k for k in panels.keys() if k.startswith(f"{_N}_") or
                k.startswith("value_") or k.startswith("dividend_")]
    logger.info(f"[Defense] Added {len([k for k in panels.keys() if k.startswith(f'{_N}_') or k.startswith('value_') or k.startswith('dividend_')])} quality-value-dividend panels")

    return panels


def add_vpin_factors(panels: dict, c: pd.DataFrame, o: pd.DataFrame,
                     h: pd.DataFrame, l: pd.DataFrame, v: pd.DataFrame,
                     a: pd.DataFrame, rets: pd.DataFrame) -> dict:
    """补充 PIN/VPIN 知情交易概率因子"""
    _N = "vpin"
    log_ret = np.log(c / c.shift(1))

    # ── VPIN: Volume-synchronized PIN ──
    # 在固定volume桶内计算买卖压力
    # proxy: daily order imbalance from return × volume
    signed_vol = v * np.sign(log_ret.fillna(0))

    for bucket_days in [5, 10, 20]:
        # 累计 signed volume 和 total volume
        cum_signed = signed_vol.rolling(bucket_days).sum()
        cum_vol = v.rolling(bucket_days).sum()
        # VPIN = |cum_signed| / cum_vol (越高越可能知情交易)
        panels[f"{_N}_vpin_{bucket_days}"] = safe_div(
            cum_signed.abs(), cum_vol)

    # ── Order Imbalance（日内订单不平衡 proxy）──
    for w in [5, 10, 20]:
        panels[f"{_N}_order_imbalance_{w}"] = (
            signed_vol.rolling(w).sum() /
            v.rolling(w).sum().replace(0, np.nan)
        )

    # ── Amihud Illiquidity（非流动性因子）──
    ret_pct = c.pct_change()
    for w in [20, 60]:
        amihud = (ret_pct.abs() / a.replace(0, np.nan))
        panels[f"{_N}_amihud_illiq_{w}"] = -amihud.rolling(
            w, min_periods=10).mean()  # 负号：流动性越好值越高

    # ── Dollar Volume（成交量/成交额——流动性直接度量）──
    for w in [20, 60]:
        panels[f"{_N}_dvol_{w}"] = a.rolling(w, min_periods=10).mean()

    # ── Price Impact（价格冲击 proxy）──
    for w in [20, 60]:
        impact = (ret_pct.abs() / v).replace([np.inf, -np.inf], np.nan)
        panels[f"{_N}_price_impact_{w}"] = -impact.rolling(
            w, min_periods=10).mean()

    logger.info(f"[PIN/VPIN] Added {len([k for k in panels.keys() if k.startswith(_N)])} panels")
    return panels


def add_sentiment_composite(panels: dict, c: pd.DataFrame, o: pd.DataFrame,
                            h: pd.DataFrame, l: pd.DataFrame, v: pd.DataFrame,
                            a: pd.DataFrame, rets: pd.DataFrame,
                            turnover_ratio: pd.DataFrame | None = None,
                            mc: pd.DataFrame | None = None) -> dict:
    """
    补充 Baker-Wurgler 风格情绪复合指数

    使用可获得的代理变量（市场数据层面）：
    - 换手率变化：成交量偏离度
    - 波动率溢价：高波动 vs 低波动股票的表现差
    - 交易活跃度：成交额变动
    - 小盘-大盘溢价：小盘 vs 大盘表现差
    - IPO数量/首日回报：无法从日线数据获得，跳过
    """
    _N = "sent"
    log_ret = np.log(c / c.shift(1))

    # ── 1. 换手率变化（Turnover Change）──
    if turnover_ratio is not None and not turnover_ratio.empty:
        turn_change = (turnover_ratio - turnover_ratio.rolling(20, min_periods=10).mean()) / \
                       turnover_ratio.rolling(20, min_periods=10).std().replace(0, np.nan)
        panels[f"{_N}_turnover_change"] = turn_change

    # 成交量偏离度（作为换手率代理）
    vol_ma20 = v.rolling(20, min_periods=10).mean()
    vol_std20 = v.rolling(20, min_periods=10).std()
    panels[f"{_N}_vol_abnormality"] = safe_div(v - vol_ma20, vol_std20)

    # ── 2. 波动率溢价（Volatility Premium）──
    vol_20 = rets.rolling(20, min_periods=10).std()
    # 全市场平均波动率
    mkt_vol = vol_20.mean(axis=1)
    # 减去市场平均波动率的差值
    vol_deviation = vol_20.sub(mkt_vol, axis=0)
    panels[f"{_N}_vol_deviation"] = vol_deviation

    # 个股 vol 与市场 vol 的比值
    panels[f"{_N}_vol_ratio"] = safe_div(vol_20, mkt_vol.to_frame(
        ).reindex(columns=vol_20.columns, method='ffill'))

    # ── 3. 交易活跃度（Activity Level）──
    amount_ma20 = a.rolling(20, min_periods=10).mean()
    panels[f"{_N}_amount_abnormality"] = safe_div(a, amount_ma20)

    # 成交额变动趋势
    panels[f"{_N}_amount_trend"] = (
        a.rolling(20, min_periods=10).mean() /
        a.rolling(60, min_periods=20).mean().replace(0, np.nan)
    )

    # ── 4. Advance-Decline Ratio（涨跌比，市场情绪广度）──
    # 每个交易日的上涨股票比例
    adv_ratio = rets.apply(lambda x: (x > 0).mean(), axis=1)
    panels[f"{_N}_adv_ratio"] = adv_ratio.to_frame().reindex(
        columns=rets.columns, method='ffill')

    # 5日涨跌比移动平均
    adv_ma5 = adv_ratio.rolling(5).mean()
    panels[f"{_N}_adv_ma5"] = adv_ma5.to_frame().reindex(
        columns=rets.columns, method='ffill')

    # ── 5. 综合情绪指数（Equal-weighted Composite）──
    sent_cols = [k for k in panels.keys() if k.startswith(f"{_N}_")]
    logger.info(f"[Sentiment] Added {len(sent_cols)} individual sentiment panels")

    if len(sent_cols) >= 3:
        # 将各情绪代理标准化为 z-score 再等权平均
        sent_panels = {k: panels[k] for k in sent_cols}
        z_scores = []
        for sk, sp in sent_panels.items():
            # 截面标准化
            z = sp.sub(sp.mean(axis=1), axis=0).div(
                sp.std(axis=1).replace(0, np.nan), axis=0)
            z_scores.append(z)

        # 平均得到综合指数
        composite = pd.concat(
            [z.rank(axis=1, pct=True) for z in z_scores],
            axis=0, keys=list(sent_panels.keys())
        ).groupby(level=1).mean()

        panels[f"{_N}_composite"] = composite

    # ── 6. 题材动量（Theme Momentum）——连板/题材持续性 proxy──
    # 连续上涨/下跌强度
    for w in [3, 5, 10]:
        streak_up = rets.rolling(w).apply(
            lambda x: (x > 0).all() * x.sum() if len(x) == w else np.nan,
            raw=True)
        streak_down = rets.rolling(w).apply(
            lambda x: (x < 0).all() * x.sum() if len(x) == w else np.nan,
            raw=True)
        panels[f"{_N}_streak_up_{w}"] = streak_up
        panels[f"{_N}_streak_down_{w}"] = streak_down

    # 涨停接近度（连板 proxy）
    limit_up_dist = (0.1 - c.pct_change().abs())  # 越接近涨停越小
    panels[f"{_N}_limit_proximity"] = limit_up_dist

    return panels


def evaluate_new_factors(
    cache_dir: str = "data_cache",
    start_date: str = "2025-09-01",
    end_date: str = "2026-06-26",
    min_dates: int = 15,
    min_stocks: int = 30,
    output_dir: str | None = None,
) -> pd.DataFrame:
    """主入口：加载数据 → 构建已有因子 → 补充新因子 → 评估"""
    if output_dir:
        out_dir = Path(output_dir)
    else:
        from ..core.config import TEMP_DIR
        out_dir = TEMP_DIR / "evaluation" / "defense_alpha_theme"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Defense + Alpha + Theme Factor Extension Evaluation")
    logger.info("=" * 60)

    # ── Step 1: Load raw data ──
    logger.info("[1/4] Loading raw market + valuation data...")
    c, o, h, l, v, a_amt, rets, pe, mc = load_raw_data(
        cache_dir, start_date, end_date)

    # Also load valuation data
    base = Path(cache_dir) / "market_data" / "daily" / "stock_valuation"
    vdirs = sorted(
        [d for d in base.glob("date=*") if start_date <= d.name.split("=")[1] <= end_date]
    ) if base.exists() else []

    val_dfs = []
    for vd in vdirs:
        date_str = vd.name.split("=")[1]
        for fname in ("data.parquet", "part_0000.parquet", "data_0.parquet"):
            fpath = vd / fname
            if fpath.exists():
                try:
                    df = pd.read_parquet(fpath)
                    df["date"] = date_str
                    val_dfs.append(df)
                except Exception:
                    continue
                break

    pb = ps = pcf = dv_ratio = dv_ttm = turnover_ratio = total_shares = None
    if val_dfs:
        val_all = pd.concat(val_dfs, ignore_index=True)
        val_all["symbol"] = val_all["symbol"].str.upper()
        logger.info(f"  Loaded {len(val_all):,} valuation rows, "
                    f"{val_all['date'].nunique()} dates")

        val_pivot = val_all.pivot_table(
            index="date", columns="symbol", values="pe_ratio", aggfunc="first"
        ).sort_index().astype(float)
        val_pivot = val_pivot.reindex(index=rets.index, columns=rets.columns)

        # pe already loaded; load other columns
        pb = val_all.pivot_table(
            index="date", columns="symbol", values="pb_ratio", aggfunc="first"
        ).sort_index().astype(float)
        pb = pb.reindex(index=rets.index, columns=rets.columns)

        ps = val_all.pivot_table(
            index="date", columns="symbol", values="ps_ratio", aggfunc="first"
        ).sort_index().astype(float)
        ps = ps.reindex(index=rets.index, columns=rets.columns)

        pcf = val_all.pivot_table(
            index="date", columns="symbol", values="pcf_ratio", aggfunc="first"
        ).sort_index().astype(float)
        pcf = pcf.reindex(index=rets.index, columns=rets.columns)

        dv_ratio = val_all.pivot_table(
            index="date", columns="symbol", values="dv_ratio", aggfunc="first"
        ).sort_index().astype(float)
        dv_ratio = dv_ratio.reindex(index=rets.index, columns=rets.columns)

        dv_ttm = val_all.pivot_table(
            index="date", columns="symbol", values="dv_ttm", aggfunc="first"
        ).sort_index().astype(float)
        dv_ttm = dv_ttm.reindex(index=rets.index, columns=rets.columns)

        turnover_ratio = val_all.pivot_table(
            index="date", columns="symbol", values="turnover_ratio", aggfunc="first"
        ).sort_index().astype(float)
        turnover_ratio = turnover_ratio.reindex(
            index=rets.index, columns=rets.columns)

        total_shares = val_all.pivot_table(
            index="date", columns="symbol", values="total_shares", aggfunc="first"
        ).sort_index().astype(float)
        total_shares = total_shares.reindex(
            index=rets.index, columns=rets.columns)

    logger.info(f"  Data shapes: c={c.shape}, rets={rets.shape}")
    logger.info(f"  Valuation: PE={pe is not None}, PB={pb is not None}, "
                f"dv_ttm={dv_ttm is not None}")

    # ── Step 2: Build base factors ──
    logger.info("[2/4] Building base factor panels...")
    panels = make_factors(c, o, h, l, v, a_amt, pe, mc)

    # ── Step 3: Add new factor categories ──
    logger.info("[3/4] Adding extension factors...")

    # 3a: Defense quality + value + dividend
    panels = add_defense_quality(
        panels, c, o, h, l, v, a_amt, pe, mc,
        pb, ps, pcf, dv_ratio, dv_ttm, turnover_ratio, total_shares, rets)

    # 3b: PIN/VPIN factors
    panels = add_vpin_factors(panels, c, o, h, l, v, a_amt, rets)

    # 3c: Baker-Wurgler sentiment composite
    panels = add_sentiment_composite(
        panels, c, o, h, l, v, a_amt, rets, turnover_ratio, mc)

    logger.info(f"  Total panels to evaluate: {len(panels)}")

    # ── Step 4: Evaluate ──
    logger.info("[4/4] Running IC evaluation...")
    result = fast_ic_eval(panels, rets, min_dates, min_stocks)

    # Add category labels
    def categorize(name: str) -> str:
        if name.startswith("defense_") or name.startswith("value_") or \
           name.startswith("dividend_") or name in ("quality_score",):
            return "Defense"
        elif name.startswith("vpin_") or name in ("momentum_", "mom_"):
            return "Alpha"
        elif name.startswith("sent_"):
            return "Theme"
        elif name.startswith(("ma_", "ema_", "volatility_", "bias_",
                              "boll_", "macd_", "kdj_", "rsi_", "mfi_",
                              "aroon_", "williams_", "cci_", "trix",
                              "return_", "log_return_")):
            return "Technical"
        elif name.startswith(("size", "ep", "pe_")):
            return "Style"
        else:
            return "Other"

    result["category"] = result["factor"].apply(categorize)

    # Save
    out_path = out_dir / "defense_alpha_theme_evaluation.csv"
    result.to_csv(out_path, index=False)
    logger.info(f"  Saved to {out_path}")

    # Print summary
    elapsed = time.time() - t0
    logger.info(f"Total time: {elapsed:.1f}s")

    print(f"\n{'='*70}")
    print(f"  DEFENSE + ALPHA + THEME FACTOR EVALUATION SUMMARY")
    print(f"  Period: {start_date} → {end_date}")
    print(f"  Total factors evaluated: {len(result)}")
    print(f"  Categories: {result['category'].value_counts().to_dict()}")
    print(f"{'='*70}\n")

    # Top factors by category
    for cat in ["Defense", "Alpha", "Theme", "Technical", "Style"]:
        cat_df = result[result["category"] == cat].head(10)
        if len(cat_df) == 0:
            continue
        print(f"\n  ▸ {cat} (Top {len(cat_df)}):")
        print(f"    {'Factor':<25} {'IC':>7} {'IR':>7} {'Spread':>8} {'Score':>6}")
        print(f"    {'-'*25} {'-'*7} {'-'*7} {'-'*8} {'-'*6}")
        for _, row in cat_df.iterrows():
            print(f"    {row['factor']:<25} {row['ic_mean']:>7.4f} "
                  f"{row['ic_ir']:>7.4f} {row['annualized_spread']:>8.4f} "
                  f"{row['score']:>6.1f}")

    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    result = evaluate_new_factors()
    print(f"\nDone. Top 20 factors by score:")
    print(result.head(20)[["factor", "category", "ic_mean",
                            "ic_ir", "score"]].to_string())
