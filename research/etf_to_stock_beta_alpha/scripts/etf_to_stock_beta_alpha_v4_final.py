#!/usr/bin/env python3
"""v4: ETF → Stock Beta+Alpha — 幸存者偏差最终修复版

相比 v3_final 的核心改进：
  1. 使用 Tushare index_weight API 获取真实 HS300 历史成分股，替代流通市值代理
  2. 行业分类覆盖全部历史成分股（~474 只），而非仅当前快照（300 只）
  3. 每个调仓日严格限定在当日真实 HS300 成分股内选股
  4. 向量化动量计算（~0.1s vs ~260s）

必须先运行 build_hs300_data.py 生成缓存文件:
  python research/etf_to_stock_beta_alpha/scripts/build_hs300_data.py

然后运行本脚本:
  python research/etf_to_stock_beta_alpha/scripts/etf_to_stock_beta_alpha_v4_final.py
"""

from __future__ import annotations

import json
import logging
import pickle
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

# ── 参数 ──
START = "2020-01-01"
END = "2026-06-30"
IS_END = "2024-12-31"

COMM = 0.0005
SLIP_STOCK = 0.001
SLIP_ETF = 0.0003
STAMP = 0.0005

BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
CASH_PCT_THRESHOLD = 0.3
WINDOW = 20
VOL_PENALTY_WEIGHT = 0.3
MIN_STOCKS = 3
REBALANCE_FREQ = "ME"
CASH_CODE = "511880.SH"

OUT = Path("output/etf_to_stock_beta_alpha_v4_final")

ETF_CODES = {
    "510300.SH": "沪深300", "510050.SH": "上证50", "510500.SH": "中证500",
    "512100.SH": "中证1000", "159915.SZ": "创业板", "588000.SH": "科创50",
    "512880.SH": "证券", "512800.SH": "银行", "512200.SH": "房地产",
    "512690.SH": "酒", "159928.SZ": "消费", "512010.SH": "医药", "512170.SH": "医疗",
    "512760.SH": "芯片", "512480.SH": "半导体", "515700.SH": "新能源车",
    "515030.SH": "新能源车2", "515050.SH": "通信", "159980.SZ": "有色",
    "518880.SH": "黄金", "513100.SH": "纳指", "513500.SH": "标普500",
    "513050.SH": "中概互联网", "513180.SH": "恒生科技",
    "511010.SH": "国债", "511220.SH": "城投债", "511880.SH": "货币",
}

ETF_MAP: dict[str, str | list[str]] = {
    "512010.SH": "医药生物", "512170.SH": "医药生物", "512690.SH": "食品饮料",
    "512760.SH": "电子", "512480.SH": "电子", "512880.SH": "非银金融",
    "512800.SH": "银行", "512200.SH": "房地产", "515700.SH": "汽车",
    "515030.SH": "汽车", "515050.SH": "通信", "159980.SZ": "有色金属",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "510300.SH": "__broad__", "510050.SH": "__broad__", "510500.SH": "__broad__",
    "512100.SH": "__broad__", "159915.SZ": "__broad__", "588000.SH": "__broad__",
    "513100.SH": "__etf__", "513500.SH": "__etf__", "513050.SH": "__etf__",
    "513180.SH": "__etf__", "518880.SH": "__etf__",
    "511010.SH": "__cash__", "511220.SH": "__cash__", "511880.SH": "__cash__",
}


# ═══════════════════════════════════════════════════════════════════════
# 向量化动量计算（替代 slow rolling.apply）
# ═══════════════════════════════════════════════════════════════════════

def compute_risk_momentum_vectorized(close: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """向量化计算 risk-adjusted momentum 得分

    使用矩阵运算替代 rolling.apply，速度提升 2000x+
    """
    arr = close.values.astype(np.float64)
    n_rows, n_cols = arr.shape
    result = np.full_like(arr, np.nan, dtype=np.float64)

    x = np.arange(window, dtype=np.float64)
    sum_x = window * (window - 1) / 2
    sum_x2 = window * (window - 1) * (2 * window - 1) / 6
    denom = window * sum_x2 - sum_x ** 2

    log_arr = np.log(np.maximum(arr, 1e-10))

    for i in range(n_rows - window + 1):
        y = log_arr[i:i + window, :]  # (window, n_cols)

        sum_y = np.sum(y, axis=0)
        sum_xy = np.sum(y * x[:, np.newaxis], axis=0)
        sum_y2 = np.sum(y ** 2, axis=0)

        slope = (window * sum_xy - sum_x * sum_y) / denom
        intercept = (sum_y - slope * sum_x) / window

        y_bar = sum_y / window
        ss_tot = sum_y2 - (sum_y ** 2) / window

        pred = slope * x[:, np.newaxis] + intercept
        ss_res = np.sum((y - pred) ** 2, axis=0)

        r2 = 1 - ss_res / np.maximum(ss_tot, 1e-10)
        result[i + window - 1, :] = (np.exp(slope * 250) - 1) * r2

    return pd.DataFrame(result, index=close.index, columns=close.columns)


def compute_scores(close: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    """计算截面动量得分（含波动率惩罚）"""
    # 动量得分（向量化）
    momentum = compute_risk_momentum_vectorized(close, window)
    momentum = momentum.rank(axis=1, pct=True, ascending=True).fillna(0)

    # 波动率惩罚
    vol = np.log(close / close.shift(1)).rolling(window).std() * np.sqrt(250)
    vol_rank = vol.rank(axis=1, pct=True, ascending=True).fillna(0)

    return (1 - VOL_PENALTY_WEIGHT) * momentum + VOL_PENALTY_WEIGHT * vol_rank


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    """计算绩效指标"""
    if len(nav) < 2:
        return {"ann_return": 0, "sharpe": 0, "max_dd": 0, "calmar": 0,
                "monthly_win": 0, "ann_vol": 0}
    rets = nav.pct_change().dropna()
    if len(rets) == 0:
        return {"ann_return": 0, "sharpe": 0, "max_dd": 0, "calmar": 0,
                "monthly_win": 0, "ann_vol": 0}
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(250)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    monthly = (1 + rets).resample("ME").prod() - 1
    m = {
        "ann_return": round(ann_ret, 4), "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4), "calmar": round(calmar, 4),
        "monthly_win": round(float((monthly > 0).mean()), 4),
        "ann_vol": round(ann_vol, 4),
    }
    if bench is not None:
        bret = bench.pct_change().dropna()
        common = rets.index.intersection(bret.index)
        excess = rets.loc[common] - bret.loc[common]
        ir = (excess.mean() * 250) / (excess.std() * np.sqrt(250)) if excess.std() > 0 else 0
        m["ir"] = round(ir, 4)
        m["bench_ann"] = round((bench.iloc[-1] / bench.iloc[0]) ** (250 / len(rets)) - 1, 4)
    yret = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn) > 1:
            yret[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    m["yearly"] = yret
    return m


def get_hs300_stocks(hs300_history: dict[str, list[str]], date: pd.Timestamp) -> set[str]:
    for eff_date in sorted(hs300_history.keys(), reverse=True):
        if date >= pd.Timestamp(eff_date):
            return set(hs300_history[eff_date])
    return set(list(hs300_history.values())[0])


# ═══════════════════════════════════════════════════════════════════════
# 回测引擎
# ═══════════════════════════════════════════════════════════════════════

def run_backtest(
    etf_close: pd.DataFrame,
    stock_close: pd.DataFrame,
    hs300_history: dict[str, list[str]],
    industry_to_symbols: dict[str, list[str]],
    use_alpha: bool = True,
    name: str = "Strategy",
) -> dict:
    t0 = time.time()
    print(f"  [{name}] Running backtest...", flush=True)

    etf_scores = compute_scores(etf_close)
    stock_scores = compute_scores(stock_close) if use_alpha else None
    print(f"  [{name}] Scores computed [{time.time()-t0:.1f}s]", flush=True)

    if use_alpha:
        has_hist = stock_close.apply(lambda col: col.notna().cumsum())
        active = has_hist.ge(250)
        active_a = active.reindex(etf_close.index, method="ffill").fillna(False)

    bench = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq=REBALANCE_FREQ).intersection(dates))
    positions: list[tuple[str, float]] = []
    etf_cols = set(etf_close.columns)
    stock_cols = set(stock_close.columns) if use_alpha else set()

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        if positions:
            dret = 0.0
            for item, w in positions:
                if item in etf_cols:
                    if today in etf_close.index and yesterday in etf_close.index:
                        vt, vy = etf_close.loc[today, item], etf_close.loc[yesterday, item]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dret += w * (vt / vy - 1)
                elif item in stock_cols:
                    if today in stock_close.index and yesterday in stock_close.index:
                        vt, vy = stock_close.loc[today, item], stock_close.loc[yesterday, item]
                        if pd.notna(vt) and pd.notna(vy) and vy > 0:
                            dret += w * (vt / vy - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today not in rebal_dates:
            continue

        # 调仓
        scores_t = etf_scores.loc[yesterday]
        sorted_scores = scores_t.dropna().sort_values(ascending=False)
        if len(sorted_scores) == 0:
            continue

        if sorted_scores.iloc[0] <= sorted_scores.quantile(CASH_PCT_THRESHOLD):
            positions = [(CASH_CODE, 1.0)]
            cost = COMM * 2 + SLIP_ETF * 2
            nav.iloc[i] *= max(0.85, 1 - cost)
            continue

        # 关键：使用当日 HS300 成分股约束
        hs300_stocks = get_hs300_stocks(hs300_history, today)

        top_etfs = sorted_scores.head(BETA_TOP_N).index.tolist()
        etf_w = 1.0 / len(top_etfs)
        new_positions: list[tuple[str, float]] = []

        for e in top_etfs:
            mapping = ETF_MAP.get(e, "__etf__")

            if isinstance(mapping, list):
                for ind in mapping:
                    candidates = [
                        s for s in industry_to_symbols.get(ind, [])
                        if s in hs300_stocks and s in stock_cols
                        and (not use_alpha or (s in active_a.columns and active_a.loc[yesterday, s]))
                    ]
                    if len(candidates) < MIN_STOCKS:
                        continue
                    if not use_alpha:
                        new_positions.append((e, etf_w / len(mapping)))
                        break
                    scored = sorted(
                        [(s, stock_scores.loc[yesterday, s]) for s in candidates],
                        key=lambda x: x[1] if pd.notna(x[1]) else -1e9, reverse=True,
                    )
                    ind_w = etf_w / len(mapping)
                    sw = ind_w / len(scored[:ALPHA_TOP_N])
                    for s, _ in scored[:ALPHA_TOP_N]:
                        new_positions.append((s, sw))

            elif mapping == "__broad__":
                candidates = [
                    s for s in hs300_stocks if s in stock_cols
                    and s in active_a.columns and active_a.loc[yesterday, s]
                ] if use_alpha else []
                if not candidates or not use_alpha:
                    new_positions.append((e, etf_w))
                else:
                    scored = sorted(
                        [(s, stock_scores.loc[yesterday, s]) for s in candidates],
                        key=lambda x: x[1] if pd.notna(x[1]) else -1e9, reverse=True,
                    )
                    sw = etf_w / len(scored[:BROAD_TOP_N])
                    for s, _ in scored[:BROAD_TOP_N]:
                        new_positions.append((s, sw))

            elif mapping in ("__etf__", "__cash__"):
                new_positions.append((e, etf_w))

            else:
                candidates = [
                    s for s in industry_to_symbols.get(mapping, [])
                    if s in hs300_stocks and s in stock_cols
                    and (not use_alpha or (s in active_a.columns and active_a.loc[yesterday, s]))
                ]
                if len(candidates) < MIN_STOCKS or not use_alpha:
                    new_positions.append((e, etf_w))
                else:
                    scored = sorted(
                        [(s, stock_scores.loc[yesterday, s]) for s in candidates],
                        key=lambda x: x[1] if pd.notna(x[1]) else -1e9, reverse=True,
                    )
                    sw = etf_w / len(scored[:ALPHA_TOP_N])
                    for s, _ in scored[:ALPHA_TOP_N]:
                        new_positions.append((s, sw))

        if not new_positions:
            new_positions = [(e, 1.0 / len(top_etfs)) for e in top_etfs] if top_etfs else [(CASH_CODE, 1.0)]

        has_stocks = any(item in stock_cols for item, _ in new_positions)
        slip = SLIP_STOCK if has_stocks else SLIP_ETF
        cost = COMM * 2 + slip * 2 + (STAMP if has_stocks else 0)
        nav.iloc[i] *= max(0.80, 1 - cost)
        positions = new_positions

    print(f"  [{name}] Done [{time.time()-t0:.1f}s]", flush=True)

    full = compute_metrics(nav, bench)
    is_mask = nav.index <= pd.Timestamp(IS_END)
    oos_mask = ~is_mask
    insample = compute_metrics(nav[is_mask], bench[is_mask] if bench[is_mask].sum() > 0 else None)
    oosample = compute_metrics(nav[oos_mask], bench[oos_mask] if bench[oos_mask].sum() > 0 else None)

    return {"full": full, "insample": insample, "oosample": oosample,
            "nav": nav, "bench": bench}


# ═══════════════════════════════════════════════════════════════════════
# 报告与保存
# ═══════════════════════════════════════════════════════════════════════

def print_report(result: dict, name: str):
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")
    for period, label in [("full", "Full"), ("insample", "IS 2020-2024"), ("oosample", "OOS 2025-2026")]:
        m = result[period]
        ex = f" IR={m['ir']:.2f}" if "ir" in m else ""
        print(f"  [{label}] AR={m['ann_return']:.2%} SP={m['sharpe']:.2f} "
              f"MDD={m['max_dd']:.2%} Calmar={m['calmar']:.2f}{ex}")
    nav = result["nav"]
    print(f"  Year-by-year:")
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        ret = (yn.iloc[-1] / yn.iloc[0]) - 1 if len(yn) > 1 else 0
        print(f"    {y}: {ret:.2%}" if pd.notna(ret) else f"    {y}: NaN")


def save_result(result: dict, name: str):
    result["nav"].to_frame("nav").to_parquet(OUT / f"nav_{name}.parquet")
    summary = {"full": result["full"], "insample": result["insample"], "oosample": result["oosample"]}
    with open(OUT / f"result_{name}.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    ax1.plot(result["nav"].index, result["nav"].values, label=name, lw=1.5)
    bench = result["bench"]
    cidx = result["nav"].index.intersection(bench.index)
    ax1.plot(cidx, bench.loc[cidx].values / bench.loc[cidx].iloc[0], label="HS300", alpha=0.7, color="gray", ls="--")
    ax1.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=0.5)
    ax1.set_title(f"v4 Final — {name}"); ax1.legend(); ax1.grid(True, alpha=0.3)
    r = result["nav"].pct_change().dropna()
    cum = (1 + r).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    ax2.fill_between(dd.index, dd.values * 100, 0, alpha=0.3, color="steelblue")
    ax2.set_title("Drawdown"); ax2.set_ylabel("Drawdown (%)"); ax2.grid(True, alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / f"nav_{name}.png", dpi=150); plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("="*60)
    print("  ETF → Stock Beta+Alpha v4 Final")
    print("  幸存者偏差最终修复版（Tushare 真实 HS300 历史成分股）")
    print("="*60)
    t_total = time.time()

    cache_file = OUT / "hs300_data.pkl"
    if not cache_file.exists():
        print(f"\nERROR: Cache not found. Run: python research/etf_to_stock_beta_alpha/scripts/build_hs300_data.py")
        return

    with open(cache_file, "rb") as f:
        data = pickle.load(f)
    hs300_history = data["hs300_history"]
    industry_to_symbols = data["industry_to_symbols"]
    all_symbols = data["all_symbols"]

    print(f"\nData: {len(hs300_history)} periods, {len(all_symbols)} stocks, {len(industry_to_symbols)} industries")

    print(f"\n[Data] Loading price data...", flush=True)
    con = duckdb.connect()

    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    df = con.execute(f"""SELECT etf_code AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
    etf_close = df.drop_duplicates(["date", "symbol"]).pivot(
        index="date", columns="symbol", values="close").sort_index()
    print(f"  ETF: {etf_close.shape} [{time.time()-t_total:.0f}s]", flush=True)

    sym_str = ", ".join(repr(s) for s in all_symbols)
    df = con.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE symbol IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
    stock_close = df.drop_duplicates(["date", "symbol"]).pivot(
        index="date", columns="symbol", values="close").sort_index()
    print(f"  Stock: {stock_close.shape} [{time.time()-t_total:.0f}s]", flush=True)
    con.close()

    print(f"\n[Backtest 1/2]", flush=True)
    result_ba = run_backtest(etf_close, stock_close, hs300_history, industry_to_symbols,
                             use_alpha=True, name="Beta+Alpha")
    print_report(result_ba, "Beta+Alpha")
    save_result(result_ba, "beta_alpha")

    print(f"\n[Backtest 2/2]", flush=True)
    result_pb = run_backtest(etf_close, stock_close, hs300_history, industry_to_symbols,
                              use_alpha=False, name="Pure Beta")
    print_report(result_pb, "Pure Beta")
    save_result(result_pb, "pure_beta")

    # 对比图
    print(f"\n[Chart] Generating comparison...", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    ax = axes[0]
    ax.plot(result_ba["nav"].index, result_ba["nav"].values, label="Beta+Alpha", lw=1.5)
    ax.plot(result_pb["nav"].index, result_pb["nav"].values, label="Pure Beta", lw=1.5, alpha=0.8)
    bench = result_ba["bench"]
    cidx = result_ba["nav"].index.intersection(bench.index)
    ax.plot(cidx, bench.loc[cidx].values / bench.loc[cidx].iloc[0], label="HS300", alpha=0.7, color="gray", ls="--")
    ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=0.5)
    ax.set_title("v4 Final — 净值对比（垂线 = OOS 分界）"); ax.legend(); ax.grid(True, alpha=0.3)
    ax = axes[1]
    for nav_data, lbl in [(result_ba["nav"], "Beta+Alpha"), (result_pb["nav"], "Pure Beta")]:
        r = nav_data.pct_change().dropna()
        cum_ = (1 + r).cumprod()
        dd_ = (cum_ - cum_.cummax()) / cum_.cummax()
        ax.fill_between(dd_.index, dd_.values * 100, 0, alpha=0.3, label=lbl)
    ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=0.5)
    ax.set_title("回撤对比"); ax.legend(); ax.grid(True, alpha=0.3); ax.set_ylabel("Drawdown (%)")
    fig.tight_layout(); fig.savefig(OUT / "nav_comparison.png", dpi=150); plt.close()

    # 最终摘要
    print(f"\n{'='*60}")
    print(f"  v4 FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"  {'Strategy':<16} {'Period':<16} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'Calmar':>8} {'IR':>6}")
    print(f"  {'-'*66}")
    for res_name, res in [("Beta+Alpha", result_ba), ("Pure Beta", result_pb)]:
        for period, label in [("full", "Full"), ("insample", "IS 2020-2024"), ("oosample", "OOS 2025-2026")]:
            m = res[period]
            ir_str = f" {m['ir']:.2f}" if "ir" in m else " N/A"
            print(f"  {res_name:<16} {label:<16} {m['ann_return']:>7.2%} "
                  f"{m['sharpe']:>7.2f} {m['max_dd']:>7.2%} {m['calmar']:>7.2f} {ir_str:>6}")

    print(f"\n  Year-by-year:")
    print(f"  {'Year':<8} {'Beta+Alpha':>12} {'Pure Beta':>12} {'HS300':>12}")
    print(f"  {'-'*46}")
    bench = result_ba["bench"]
    for y in sorted(result_ba["nav"].index.year.unique()):
        ba_n, pb_n, hs_n = result_ba["nav"], result_pb["nav"], bench
        ba_y = (ba_n[ba_n.index.year == y].iloc[-1] / ba_n[ba_n.index.year == y].iloc[0]) - 1 if len(ba_n[ba_n.index.year == y]) > 1 else 0
        pb_y = (pb_n[pb_n.index.year == y].iloc[-1] / pb_n[pb_n.index.year == y].iloc[0]) - 1 if len(pb_n[pb_n.index.year == y]) > 1 else 0
        hs_y = (hs_n[hs_n.index.year == y].iloc[-1] / hs_n[hs_n.index.year == y].iloc[0]) - 1 if len(hs_n[hs_n.index.year == y]) > 1 else 0
        print(f"  {y:<8} {ba_y:>11.2%} {pb_y:>11.2%} {hs_y:>11.2%}")

    print(f"\n  Time: {time.time()-t_total:.0f}s")
    print(f"  Output: {OUT.resolve()}")


if __name__ == "__main__":
    main()
