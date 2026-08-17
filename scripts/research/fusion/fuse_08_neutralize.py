#!/usr/bin/env python3
"""fuse_08 — 风格中性化融合。

对每个因子做截面行业+市值中性化（WLS 残差化），对比三种融合方案与
原始等权的 Sharpe / MDD / HS300 相关性 / Beta 暴露变化。

数据: 2024-01-01 → 2026-06-01
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core.cli_output import header, print_table
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.factor_cache import FactorCache

logger = logging.getLogger(__name__)

# ── 参数 ──────────────────────────────────────────────────────────────────────

FACTOR_NAMES = [
    "corr_c10_amt20",
    "corr_c10_only",
    "bias_20",
    "rsi_14",
    "money_flow_20",
    "amt_1m_3m",
    "mom_1y",
    "ma_20",
]
START = "2024-01-01"
END = "2026-06-01"
MIN_STOCKS = 30
TOP_PCT = 0.3
LNCAP_BIAS = 1e-8  # WLS 权重防除零
HS300_CODE = "000300.SH"
EXPORT_DIR = CACHE_DIR / "temp" / "research" / "fusion"

logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")


# ── 辅助函数 ──────────────────────────────────────────────────────────────────


def compute_portfolio_return(
    factor: pd.DataFrame,
    returns: pd.DataFrame,
    top_pct: float = 0.3,
) -> pd.Series:
    common_dates = factor.index.intersection(returns.index)
    common_symbols = factor.columns.intersection(returns.columns)
    f = factor.loc[common_dates, common_symbols]
    r = returns.loc[common_dates, common_symbols]

    ls_ret = []
    for dt in common_dates:
        f_t = f.loc[dt].dropna().sort_values()
        r_t = r.loc[dt]
        common = f_t.index.intersection(r_t.index)
        if len(common) < MIN_STOCKS:
            ls_ret.append(np.nan)
            continue
        f_t = f_t[common]
        r_t = r_t[common]
        n_top = max(1, int(len(f_t) * top_pct))
        long_idx = f_t.index[-n_top:]
        short_idx = f_t.index[:n_top]
        ls_ret.append(float(r_t[long_idx].mean() - r_t[short_idx].mean()))

    return pd.Series(index=common_dates, data=ls_ret, name="ls_return")


def compute_str_salience_from_close(
    close: pd.DataFrame,
    window: int = 5,
    delta: float = 1.0,
) -> pd.DataFrame:
    ret = close.pct_change().dropna(how="all")
    dates = ret.index
    symbols = ret.columns
    result = pd.DataFrame(index=dates, columns=symbols, dtype=float)
    for i in range(window, len(dates)):
        chunk = ret.iloc[i - window : i]
        abs_delta = chunk.abs() ** delta
        numer = (abs_delta * chunk.apply(np.sign)).sum(skipna=True)
        denom = abs_delta.sum(skipna=True)
        result.iloc[i] = numer / denom.replace(0, np.nan)
    return result


def compute_metrics(ret: pd.Series) -> dict[str, float]:
    ret = ret.dropna()
    if len(ret) < 5:
        return {"ann_ret": 0, "sharpe": 0, "max_dd": 0, "calmar": 0, "monthly_win": 0}
    ann_ret = float(ret.mean() * 252)
    sharpe = float(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0
    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.inf
    monthly = ret.resample("ME").apply(lambda x: x.sum())
    monthly_win = float((monthly > 0).mean())
    return {
        "ann_ret": round(ann_ret, 6),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "monthly_win": round(monthly_win, 4),
    }


# ── 中性化 ────────────────────────────────────────────────────────────────────


def load_industry_map(
    cache: FactorCache,
) -> pd.DataFrame:
    """加载行业映射: symbol → industry_l1 (最新快照)."""
    ind = cache.load_meta_panel("industry")
    if isinstance(ind, dict):
        return pd.DataFrame()
    if ind.empty:
        return pd.DataFrame()
    cols = [c for c in ["symbol", "industry_l1", "industry_l2"] if c in ind.columns]
    if not cols:
        return pd.DataFrame()
    ind["symbol"] = ind["symbol"].str.lower()
    return ind[cols].drop_duplicates(subset="symbol").set_index("symbol")


def load_daily_market_cap_panel(
    cache: FactorCache,
    start: str,
    end: str,
    symbols: pd.Index | None = None,
) -> pd.DataFrame:
    """加载每日市值面板 (date × symbol)."""
    val = cache.load_meta_panel("stock_valuation", start, end)
    if isinstance(val, pd.DataFrame) or not val:
        logger.warning("stock_valuation returned empty or unexpected type")
        return pd.DataFrame()

    parts = []
    for dt, df in sorted(val.items()):
        if df.empty:
            continue
        df = df.copy()
        df["symbol"] = df["symbol"].str.lower()
        if "market_cap" not in df.columns:
            continue
        sub = df[["symbol", "market_cap"]].dropna()
        sub = sub[sub["market_cap"] > 0]
        if symbols is not None:
            sub = sub[sub["symbol"].isin(symbols)]
        if not sub.empty:
            sub["date"] = pd.Timestamp(dt)
            parts.append(sub)

    if not parts:
        return pd.DataFrame()
    all_df = pd.concat(parts, ignore_index=True)
    all_df["ln_cap"] = np.log(all_df["market_cap"].astype(float))
    return all_df.pivot_table(
        index="date", columns="symbol", values="ln_cap", aggfunc="first"
    ).sort_index()


def cross_sectional_neutralize(
    factor: pd.DataFrame,
    industry_map: pd.DataFrame,
    ln_cap_panel: pd.DataFrame,
) -> pd.DataFrame:
    """每日截面 WLS 中性化: factor ~ industry_dummies + ln_market_cap.

    残差 = 中性化后因子值。如果行业数据缺失,降级为只对市值做残差化。
    """
    common_dates = factor.index.intersection(ln_cap_panel.index)
    if len(common_dates) == 0:
        logger.warning("No overlapping dates for neutralization")
        return factor * np.nan

    residual_panel = factor.reindex(index=common_dates).copy()

    for dt in common_dates:
        f_t = factor.loc[dt].dropna()
        cap_t = ln_cap_panel.loc[dt].dropna()
        common_syms = f_t.index.intersection(cap_t.index)
        if len(common_syms) < MIN_STOCKS:
            residual_panel.loc[dt] = np.nan
            continue

        y = f_t[common_syms].values.astype(float)
        ln_cap = cap_t[common_syms].values.astype(float)
        syms = list(common_syms)

        # 只对市值残差化 (简化版: 当行业缺失时)
        if industry_map.empty or "industry_l1" not in industry_map.columns:
            X = np.column_stack([np.ones(len(syms)), ln_cap])
            w = 1.0 / (ln_cap + LNCAP_BIAS)
            W = np.diag(w)
            try:
                beta = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ y, rcond=None)[0]
                resid = y - X @ beta
            except np.linalg.LinAlgError:
                resid = y - y.mean()
        else:
            sym_inds = industry_map.reindex(syms)
            ind_dummies = pd.get_dummies(
                sym_inds["industry_l1"], drop_first=True
            ).values.astype(float)
            X = np.column_stack([np.ones(len(syms)), ln_cap, ind_dummies])
            w = 1.0 / (ln_cap + LNCAP_BIAS)
            W = np.diag(w)
            try:
                beta = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ y, rcond=None)[0]
                resid = y - X @ beta
            except np.linalg.LinAlgError:
                resid = y - y.mean()

        # z-score 标准化残差
        resid = (resid - resid.mean()) / (resid.std() + 1e-10)
        residual_panel.loc[dt, syms] = resid

    return residual_panel.astype(float)


# ── HS300 基准 ────────────────────────────────────────────────────────────────


def load_hs300_returns() -> pd.Series:
    """加载 HS300 日收益率."""
    from analysis_v2.data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()
    df = ds.get_index_daily(HS300_CODE, START, END)
    if df is None or df.empty:
        logger.warning("HS300 data not available")
        return pd.Series(dtype=float)
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    return df["close"].astype(float).pct_change().dropna()


def compute_beta(portfolio_ret: pd.Series, benchmark_ret: pd.Series) -> float:
    common = portfolio_ret.dropna().index.intersection(benchmark_ret.dropna().index)
    if len(common) < 10:
        return float("nan")
    pr = portfolio_ret[common]
    br = benchmark_ret[common]
    cov = np.cov(pr, br)
    if cov[1, 1] <= 0:
        return float("nan")
    return float(cov[0, 1] / cov[1, 1])


# ── 主流程 ────────────────────────────────────────────────────────────────────


def run() -> dict:
    t0 = time.time()
    header("风格中性化融合 (fuse_08)")

    cache = FactorCache()

    # 1. 加载因子
    print("\n[1/5] 加载因子...")
    factors, returns = cache.with_returns(FACTOR_NAMES, START, END, ffill_days=5)
    avail = [n for n in FACTOR_NAMES if n in factors and not factors[n].empty]
    missing = [n for n in FACTOR_NAMES if n not in avail]
    if missing:
        print(f"  缺失: {missing}")

    # 替代 money_flow_20
    if "money_flow_20" not in avail:
        alt = cache.get("flow_net_mom_20", START, END, ffill_days=5)
        if alt is not None and not alt.empty:
            factors["money_flow_20"] = alt
            avail.append("money_flow_20")
            print("  money_flow_20 ← flow_net_mom_20")

    # 2. 计算 STR
    print("\n[2/5] 计算 str_salience...")
    try:
        ohlcv = cache.load_market_panel(START, END)
        if "close" in ohlcv:
            close_panel = ohlcv["close"]
            common_symbols = returns.columns.intersection(close_panel.columns)
            close_panel = close_panel[common_symbols]
            str_sal = compute_str_salience_from_close(close_panel)
            if (
                str_sal is not None
                and not str_sal.empty
                and str_sal.notna().sum().sum() > 1000
            ):
                factors["str_salience"] = str_sal
                avail.append("str_salience")
                print("  str_salience 已加入")
    except Exception as e:
        print(f"  str_salience 计算失败: {e}")

    factors = {k: factors[k] for k in avail}
    print(f"  最终因子 ({len(factors)}): {avail}")

    # 3. 加载中性化数据
    print("\n[3/5] 加载行业 & 市值数据...")
    industry_map = load_industry_map(cache)
    if not industry_map.empty:
        print(
            f"  行业分类: {industry_map['industry_l1'].nunique()} 个行业, {len(industry_map)} 只股票"
        )
    else:
        print("  行业数据不可用,降级为仅市值中性化")

    all_symbols = returns.columns
    ln_cap_panel = load_daily_market_cap_panel(cache, START, END, all_symbols)
    if not ln_cap_panel.empty:
        print(f"  市值面板: {ln_cap_panel.shape[0]} 天 × {ln_cap_panel.shape[1]} 股票")
    else:
        print("  ⚠️ 市值数据不可用,跳过中性化")
        return {}

    # 4. 中性化
    print("\n[4/5] 逐因子截面中性化...")
    neutralized = {}
    for name, panel in factors.items():
        print(f"    {name}...", end=" ")
        neut = cross_sectional_neutralize(panel, industry_map, ln_cap_panel)
        neutralized[name] = neut
        print(f"{neut.notna().sum().sum():,} 非空值")

    # 对齐日期
    all_factor_dates = [set(f.index) for f in factors.values()]
    all_neut_dates = [set(f.index) for f in neutralized.values()]
    common_dates = sorted(
        set.intersection(*all_factor_dates, *all_neut_dates, set(returns.index))
    )
    if len(common_dates) < 20:
        print(f"  数据不足: {len(common_dates)} 天")
        return {}

    returns = returns.loc[common_dates]
    for name in factors:
        factors[name] = factors[name].loc[common_dates]
    for name in neutralized:
        neutralized[name] = neutralized[name].loc[common_dates]

    print(f"  对齐后: {len(common_dates)} 交易日")

    # 5. 融合方案对比
    print("\n[5/5] 计算融合方案...")
    n_factors = len(factors)

    # --- 5a. 原始因子等权 ---
    raw_ew = pd.Series(0.0, index=common_dates)
    for name in factors:
        ls = compute_portfolio_return(factors[name], returns, TOP_PCT)
        raw_ew = raw_ew + ls / n_factors

    # --- 5b. 中性化后等权 ---
    neut_ew = pd.Series(0.0, index=common_dates)
    for name in neutralized:
        ls = compute_portfolio_return(neutralized[name], returns, TOP_PCT)
        neut_ew = neut_ew + ls / n_factors

    # --- 5c. 中性化后 IC 加权 (全样本) ---
    evaluator = FactorEval()
    ic_means = {}
    for name, panel in neutralized.items():
        ic_s = evaluator.ic(panel, returns, min_stocks=MIN_STOCKS)
        ic_clean = ic_s.dropna()
        ic_means[name] = float(ic_clean.mean()) if len(ic_clean) > 10 else 0.0
    print(f"  中性化 IC 均值: {ic_means}")
    abs_sum = sum(abs(v) for v in ic_means.values())
    if abs_sum > 0:
        ic_weights = {k: abs(v) / abs_sum for k, v in ic_means.items()}
    else:
        ic_weights = dict.fromkeys(ic_means, 1.0 / n_factors)

    neut_icw = pd.Series(0.0, index=common_dates)
    for name in neutralized:
        ls = compute_portfolio_return(neutralized[name], returns, TOP_PCT)
        neut_icw = neut_icw + ls * ic_weights[name]

    # 6. 指标计算
    hs300_ret = load_hs300_returns()

    def summarize(ret: pd.Series) -> dict:
        m = compute_metrics(ret)
        corr = ret.dropna().corr(hs300_ret) if not hs300_ret.empty else float("nan")
        beta = compute_beta(ret, hs300_ret)
        return {
            **m,
            "hs300_corr": round(corr, 4)
            if not (isinstance(corr, float) and np.isnan(corr))
            else float("nan"),
            "hs300_beta": round(beta, 4)
            if not (isinstance(beta, float) and np.isnan(beta))
            else float("nan"),
        }

    raw_m = summarize(raw_ew)
    neut_m = summarize(neut_ew)
    neut_icw_m = summarize(neut_icw)

    # 打印对比表
    cmp = pd.DataFrame(
        {
            "原始等权(Baseline)": [
                f"{raw_m['ann_ret'] * 100:.2f}%",
                f"{raw_m['sharpe']:.2f}",
                f"{raw_m['max_dd'] * 100:.2f}%",
                f"{raw_m['calmar']:.2f}",
                f"{raw_m['monthly_win'] * 100:.1f}%",
                f"{raw_m.get('hs300_corr', float('nan')):.4f}",
                f"{raw_m.get('hs300_beta', float('nan')):.4f}",
            ],
            "中性化等权": [
                f"{neut_m['ann_ret'] * 100:.2f}%",
                f"{neut_m['sharpe']:.2f}",
                f"{neut_m['max_dd'] * 100:.2f}%",
                f"{neut_m['calmar']:.2f}",
                f"{neut_m['monthly_win'] * 100:.1f}%",
                f"{neut_m.get('hs300_corr', float('nan')):.4f}",
                f"{neut_m.get('hs300_beta', float('nan')):.4f}",
            ],
            "中性化IC加权": [
                f"{neut_icw_m['ann_ret'] * 100:.2f}%",
                f"{neut_icw_m['sharpe']:.2f}",
                f"{neut_icw_m['max_dd'] * 100:.2f}%",
                f"{neut_icw_m['calmar']:.2f}",
                f"{neut_icw_m['monthly_win'] * 100:.1f}%",
                f"{neut_icw_m.get('hs300_corr', float('nan')):.4f}",
                f"{neut_icw_m.get('hs300_beta', float('nan')):.4f}",
            ],
        },
        index=[
            "年化收益",
            "Sharpe",
            "最大回撤",
            "Calmar",
            "月胜率",
            "HS300相关",
            "HS300 Beta",
        ],
    )
    print_table(cmp, title="融合方案对比 (2024-01 → 2026-06)")

    # Beta 暴露分析
    print("\n📊 Beta 暴露变化:")
    raw_beta = raw_m.get("hs300_beta", float("nan"))
    neut_beta = neut_m.get("hs300_beta", float("nan"))
    icw_beta = neut_icw_m.get("hs300_beta", float("nan"))
    if not any(np.isnan(b) for b in [raw_beta, neut_beta]):
        print(f"  原始等权 Beta: {raw_beta:.4f}")
        print(f"  中性化等权 Beta: {neut_beta:.4f} (Δ={neut_beta - raw_beta:+.4f})")
        print(f"  中性化IC加权 Beta: {icw_beta:.4f} (Δ={icw_beta - raw_beta:+.4f})")
        if abs(neut_beta) < abs(raw_beta):
            print("  ✅ 中性化有效降低 Beta 暴露")
        else:
            print("  ⚠️ Beta 暴露未降低")

    # 保存结果
    run_id = f"fuse_08_neutralize_{time.strftime('%Y%m%d_%H%M%S')}_{np.random.randint(0, 0xFFFFFF):06x}"
    out_dir = EXPORT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "strategies": {
            "raw_equal_weight": raw_m,
            "neutralized_equal_weight": neut_m,
            "neutralized_ic_weighted": neut_icw_m,
        },
        "ic_weights": ic_weights,
        "params": {
            "factors": avail,
            "start": START,
            "end": END,
            "top_pct": TOP_PCT,
            "neutralization": "industry + ln_market_cap (WLS)"
            if not industry_map.empty
            else "ln_market_cap only (WLS)",
            "has_industry": not industry_map.empty,
        },
    }
    (out_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )

    # report.md
    md = [
        "# 风格中性化融合 (fuse_08)\n",
        f"- 数据范围: {START} → {END}",
        f"- 因子 ({len(avail)}): {', '.join(avail)}",
        f"- 中性化方法: {'行业 + 市值 (WLS)' if not industry_map.empty else '仅市值 (WLS)'}",
        f"- 行业数: {industry_map['industry_l1'].nunique() if not industry_map.empty else 'N/A'}",
        "",
        "## 融合方案对比",
        "",
        "| 指标 | 原始等权 | 中性化等权 | 中性化IC加权 |",
        "|---|---|---|---|",
    ]
    for idx in cmp.index:
        md.append(
            f"| {idx} | {cmp.loc[idx, '原始等权(Baseline)']} | {cmp.loc[idx, '中性化等权']} | {cmp.loc[idx, '中性化IC加权']} |"
        )
    md.append("")
    md.append("## Beta 暴露变化")
    md.append(f"- 原始等权 Beta: {raw_beta:.4f}")
    md.append(f"- 中性化等权 Beta: {neut_beta:.4f} (Δ={neut_beta - raw_beta:+.4f})")
    md.append(f"- 中性化IC加权 Beta: {icw_beta:.4f} (Δ={icw_beta - raw_beta:+.4f})")
    if abs(neut_beta) < abs(raw_beta):
        md.append("- ✅ 中性化有效降低了对大盘的 Beta 暴露")
    else:
        md.append("- ⚠️ Beta 暴露未降低")
    md.append("")
    md.append("## IC 权重 (中性化后)")
    for k, v in sorted(ic_weights.items(), key=lambda x: -x[1]):
        md.append(f"- {k}: {v:.4f}")
    md.append("")
    md.append(f"输出: `{out_dir}`")

    (out_dir / "report.md").write_text("\n".join(md))
    print(f"\n结果已保存: {out_dir}")

    header("Done")
    print(f"耗时: {time.time() - t0:.1f}s")
    return result


if __name__ == "__main__":
    run()
