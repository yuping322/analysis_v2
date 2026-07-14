#!/usr/bin/env python3
"""Beta+Alpha: Fixed Version 2 — 简化版，只保留关键修复（不再多窗口，不增加复杂度）。
"""
from __future__ import annotations

import json, time, warnings
from pathlib import Path
import duckdb, numpy as np, pandas as pd

warnings.filterwarnings("ignore")

START, END = "2020-06-01", "2026-06-30"
IS_END = "2024-12-31"

COMM, STOCK_SLIP, ETF_SLIP = 0.0005, 0.001, 0.0003
CASH_CODE = "511880.SH"
CASH_PCT_THRESHOLD = 0.3  # 低于此百分位 → 转货基
ALPHA_TOP_N = 5           # 每行业选股数
BETA_TOP_N = 3            # ETF 选几只
BROAD_TOP_N = 20          # 宽基 ETF 的大盘选股数
REBALANCE_FREQ = "ME"

OUT = Path("output/etf_to_stock_beta_alpha_fixed_v2")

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

# ETF→行业映射（含 fallback 分类）
#   industry: 行业 ETF → 申万一级
#   multi:    多行业
#   broad:    宽基 → 全体 HS300 选股
#   foreign:  跨境 → 直接持 ETF
#   commodity: 商品 → 直接持 ETF
#   cash:     固收 → 直接持 ETF
ETF_MAP: dict[str, str | list[str]] = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
    # 消费ETF → 多行业（不再只映射到 商贸零售 2 只股票）
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    # 宽基
    "510300.SH": "__broad__",
    "510050.SH": "__broad__",
    "510500.SH": "__broad__",
    "512100.SH": "__broad__",
    "159915.SZ": "__broad__",
    "588000.SH": "__broad__",
    # 跨境→直接持 ETF
    "513100.SH": "__etf__",
    "513500.SH": "__etf__",
    "513050.SH": "__etf__",
    "513180.SH": "__etf__",
    # 商品
    "518880.SH": "__etf__",
    # 固收
    "511010.SH": "__cash__",
    "511220.SH": "__cash__",
    "511880.SH": "__cash__",
}


def risk_mom(arr):
    if len(arr) < 5 or np.any(~np.isfinite(np.log(arr))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    slope, _ = np.polyfit(x, y, 1)
    pred = slope * x + _
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - ss_res / max(ss_tot, 1e-10)
    return (np.exp(slope * 250) - 1) * r2


def compute_scores(close: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    momentum = close.rolling(window).apply(risk_mom, raw=False)
    momentum = momentum.rank(axis=1, pct=True, ascending=True).fillna(0)
    vol = np.log(close / close.shift(1)).rolling(window).std() * np.sqrt(250)
    vol_rank = vol.rank(axis=1, pct=True, ascending=True).fillna(0)
    return 0.7 * momentum + 0.3 * vol_rank


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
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
        "ann_return": round(ann_ret, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4),
        "monthly_win": round(float((monthly > 0).mean()), 4),
        "ann_vol": round(ann_vol, 4),
    }
    if bench is not None:
        bret = bench.pct_change().dropna()
        common = rets.index.intersection(bret.index)
        excess = rets.loc[common] - bret.loc[common]
        ir = (excess.mean() * 250) / (excess.std() * np.sqrt(250)) if excess.std() > 0 else 0
        bench_ann = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(rets)) - 1
        m["ir"] = round(ir, 4)
        m["bench_ann"] = round(bench_ann, 4)
    return m


def run_backtest(etf_close, stock_close, ind2stocks) -> dict:
    t0 = time.time()

    # 得分
    etf_scores = compute_scores(etf_close, 20)
    stock_scores = compute_scores(stock_close, 20)

    # 活跃股票：已有 ≥250 天价格数据（约 1 年）
    has_hist = stock_close.apply(lambda col: col.notna().cumsum())
    active = has_hist.ge(250)  # True after stock has 250 days of price data

    # 对齐
    stock_close_a = stock_close.reindex(etf_close.index, method="ffill")
    stock_scores_a = stock_scores.reindex(etf_close.index, method="ffill")
    active_a = active.reindex(etf_close.index, method="ffill").fillna(False)

    # 基准
    bench_nav = etf_close["510300.SH"]
    bench_nav = bench_nav / bench_nav.iloc[0]

    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq=REBALANCE_FREQ).intersection(dates))
    positions: list[tuple[str, float]] = []
    log: list[dict] = []
    etf_cols = set(etf_close.columns)
    stock_cols = set(stock_close.columns)

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        # --- 每日回报 ---
        if positions:
            dret = 0.0
            for item, w in positions:
                if item in etf_cols:
                    # ETF
                    if today in etf_close.index and yesterday in etf_close.index:
                        v_t = etf_close.loc[today, item]
                        v_y = etf_close.loc[yesterday, item]
                        if pd.notna(v_t) and pd.notna(v_y) and v_y > 0:
                            dret += w * (v_t / v_y - 1)
                elif item in stock_cols:
                    # Stock
                    if today in stock_close.index and yesterday in stock_close.index:
                        v_t = stock_close.loc[today, item]
                        v_y = stock_close.loc[yesterday, item]
                        if pd.notna(v_t) and pd.notna(v_y) and v_y > 0:
                            dret += w * (v_t / v_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today not in rebal_dates:
            continue

        # --- 调仓 ---
        scores_t = etf_scores.loc[yesterday]

        # 现金阈值
        sorted_scores = scores_t.dropna().sort_values(ascending=False)
        if len(sorted_scores) == 0:
            continue
        cash_threshold = sorted_scores.quantile(CASH_PCT_THRESHOLD)
        if sorted_scores.iloc[0] <= cash_threshold:
            positions = [(CASH_CODE, 1.0)]
            cost = COMM * 2 + ETF_SLIP * 2
            nav.iloc[i] *= max(0.85, 1 - cost)
            log.append({"date": today, "n_stocks": 0, "n_etfs": 1, "type": "cash"})
            continue

        top_etfs = sorted_scores.head(BETA_TOP_N).index.tolist()
        etf_w = 1.0 / len(top_etfs)

        # 每个 Top ETF 映射到持仓
        new_pos: list[tuple[str, float]] = []
        for e in top_etfs:
            mapping = ETF_MAP.get(e, "__etf__")

            if isinstance(mapping, list):
                # 多行业映射
                for ind in mapping:
                    stocks_in_ind = [s for s in ind2stocks.get(ind, [])
                                     if s in stock_cols and s in active_a.columns
                                     and active_a.loc[yesterday, s]]
                    if len(stocks_in_ind) < 3:
                        continue
                    scored = [(s, stock_scores_a.loc[yesterday, s]) for s in stocks_in_ind]
                    scored.sort(key=lambda x: x[1] if pd.notna(x[1]) else -1e9, reverse=True)
                    top = scored[:ALPHA_TOP_N]
                    ind_w = etf_w / len(mapping)
                    sw = ind_w / len(top)
                    for s, sc in top:
                        new_pos.append((s, sw))

            elif mapping == "__broad__":
                # 宽基 → 全体活跃个股选 Top
                candidates = [s for s in stock_cols if s in active_a.columns
                              and active_a.loc[yesterday, s]]
                if candidates:
                    scored = [(s, stock_scores_a.loc[yesterday, s]) for s in candidates]
                    scored.sort(key=lambda x: x[1] if pd.notna(x[1]) else -1e9, reverse=True)
                    top = scored[:BROAD_TOP_N]
                    sw = etf_w / len(top)
                    for s, sc in top:
                        new_pos.append((s, sw))
                else:
                    new_pos.append((e, etf_w))

            elif mapping in ("__etf__", "__cash__"):
                # 直接持 ETF
                new_pos.append((e, etf_w))

            else:
                # 单行业 ETF
                stocks_in_ind = [s for s in ind2stocks.get(mapping, [])
                                 if s in stock_cols and s in active_a.columns
                                 and active_a.loc[yesterday, s]]
                if len(stocks_in_ind) < 3:
                    new_pos.append((e, etf_w))
                else:
                    scored = [(s, stock_scores_a.loc[yesterday, s]) for s in stocks_in_ind]
                    scored.sort(key=lambda x: x[1] if pd.notna(x[1]) else -1e9, reverse=True)
                    top = scored[:ALPHA_TOP_N]
                    sw = etf_w / len(top)
                    for s, sc in top:
                        new_pos.append((s, sw))

        # Fallback
        if not new_pos:
            if top_etfs:
                new_pos = [(e, 1.0 / len(top_etfs)) for e in top_etfs]
            else:
                new_pos = [(CASH_CODE, 1.0)]

        # 成本
        has_stocks = any(item in stock_cols for item, _ in new_pos)
        slip = STOCK_SLIP if has_stocks else ETF_SLIP
        cost = COMM * 2 + slip * 2
        nav.iloc[i] *= max(0.85, 1 - cost)

        positions = new_pos
        log.append({
            "date": today,
            "n_stocks": sum(1 for item, _ in new_pos if item in stock_cols),
            "n_etfs": sum(1 for item, _ in new_pos if item in etf_cols),
            "type": "normal",
        })

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]")

    print(f"Backtest done [{time.time() - t0:.1f}s]")

    full = compute_metrics(nav, bench_nav)
    is_mask = nav.index <= pd.Timestamp(IS_END)
    oos_mask = nav.index > pd.Timestamp(IS_END)
    print(f"  IS: {is_mask.sum()}d, OOS: {oos_mask.sum()}d")
    insample = compute_metrics(nav[is_mask], bench_nav[is_mask] if bench_nav[is_mask].sum() > 0 else None)
    oosample = compute_metrics(nav[oos_mask], bench_nav[oos_mask] if bench_nav[oos_mask].sum() > 0 else None)

    return {"full": full, "insample": insample, "oosample": oosample,
            "nav": nav, "bench": bench_nav, "log": log}


def print_report(result: dict, name: str):
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    for period, label in [("full", "Full"), ("insample", "IS 2020-2024"),
                          ("oosample", "OOS 2025-2026")]:
        m = result[period]
        print(f"  [{label}] AnnRet={m['ann_return']:.2%} Sharpe={m['sharpe']:.2f} "
              f"MaxDD={m['max_dd']:.2%} Calmar={m['calmar']:.2f} ", end="")
        if "ir" in m:
            print(f"IR={m['ir']:.2f} Bench={m['bench_ann']:.2%}", end="")
        print(f" MW={m['monthly_win']:.2%}")

    nav = result["nav"]
    print(f"  Year-by-year:")
    for y in sorted(nav.index.year.unique()):
        y_nav = nav[nav.index.year == y]
        ret = (y_nav.iloc[-1] / y_nav.iloc[0]) - 1 if len(y_nav) > 0 else 0
        print(f"    {y}: {ret:.2%}" if pd.notna(ret) else f"    {y}: NaN")


def save_result(result: dict, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    result["nav"].to_frame("nav").to_parquet(OUT / "nav.parquet")
    summary = {k: result[k] for k in ("full", "insample", "oosample")}
    with open(OUT / "result.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(result["nav"].index, result["nav"].values, label=name, lw=1.5)
    bench = result["bench"]
    cidx = result["nav"].index.intersection(bench.index)
    ax.plot(cidx, bench.loc[cidx].values / bench.loc[cidx].iloc[0],
            label="HS300", alpha=.7, color="gray")
    ax.axvline(pd.Timestamp("2025-01-01"), color="red", ls="--", alpha=.5, label="OOS")
    ax.set_title(name); ax.legend(); ax.grid(True, alpha=.3)
    fig.savefig(OUT / "nav.png", dpi=150)
    plt.close()
    print(f"Saved: {OUT.resolve()}")


if __name__ == "__main__":
    t0 = time.time()
    print("Loading data...")
    C = duckdb.connect()

    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    df = C.execute(f"""SELECT etf_code AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
    etf_close = df.drop_duplicates(["date", "symbol"]).pivot(
        index="date", columns="symbol", values="close").sort_index()
    print(f"ETF: {etf_close.shape}  [{time.time() - t0:.0f}s]")

    ind_df = pd.read_parquet("data_cache/temp/hs300_industry.parquet")
    col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
    ind_map = {k: v for k, v in zip(ind_df["symbol"], ind_df[col]) if pd.notna(v)}
    ind2stocks: dict[str, list[str]] = {}
    for s, ind in ind_map.items():
        ind2stocks.setdefault(ind, []).append(s)
    sym_str = ", ".join(repr(s.upper()) for s in sorted(ind_map))
    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'""").fetchdf()
    stock_close = df.drop_duplicates(["date", "symbol"]).pivot(
        index="date", columns="symbol", values="close").sort_index()
    print(f"Stock: {stock_close.shape}  [{time.time() - t0:.1f}s]")
    print(f"Industries: {len(ind2stocks)}")
    C.close()

    result = run_backtest(etf_close, stock_close, ind2stocks)
    print_report(result, "Beta+Alpha Fixed v2")
    save_result(result, "Beta+Alpha Fixed v2")
    print(f"\nTotal: {time.time() - t0:.0f}s")
