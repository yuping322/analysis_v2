"""机器人板块信号回测 (修复版) - 用8只全价格覆盖股票 + 从OHLCV算全部指标.

数据:
  股票: 8只全价格覆盖 (300124/301368/600933/603662/603667/603728/688017/688041)
  价格: stock_daily (2018-至今)
  估值: stock_valuation (含 PE, 2018-至今)
  因子: ADX/CMF/RSI/ROC 等全部从OHLCV现算

策略对比 (10种):
  S0  全部 (基准)
  S1  ADX>25
  S2  ADX>25 + ROC20>0
  S3  ADX>25 + ROC20>0 + PE<80
  S4  ★ADX+ROC+PE+CMF>0.1 (建议)
  S5  RSI>70 (传统超买)
  S6  ROC20>0 + PE<80 (无ADX/CMF)
  S7  ADX>25 + CMF>0.1 (无PE)
  S8  ADX>20 (放松)
  S9  ADX>30 (严格)

持有期: 5/10/20 日
止损: 0 / -5% / -10%
参数敏感性: ADX ∈ [20,25,30], CMF ∈ [0,0.05,0.1,0.15], PE ∈ [50,80,100,150]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
DAILY_DIR = ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"
VAL_DIR = ROOT / "data_cache" / "market_data" / "daily" / "stock_valuation"

# 8只全价格覆盖 (2024-2026连续, 2026-05-29有数据)
RELIABLE = [
    "300124.SZ",
    "301368.SZ",
    "600933.SH",
    "603662.SH",
    "603667.SH",
    "603728.SH",
    "688017.SH",
    "688041.SH",
]

START = pd.Timestamp("2024-01-02")
END = pd.Timestamp("2026-05-29")
HOLD_DAYS = [5, 10, 20]


# ====== 数据加载 ======
def read_pq(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        pf = pq.ParquetFile(path)
        return (
            pf.read(columns=columns).to_pandas() if columns else pf.read().to_pandas()
        )
    except Exception:
        return pd.DataFrame()


def norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.upper()


def list_dates(start: pd.Timestamp, end: pd.Timestamp, base: Path) -> list[str]:
    days = []
    for p in sorted(base.iterdir()):
        if not p.is_dir() or not p.name.startswith("date="):
            continue
        try:
            d = pd.Timestamp(p.name.replace("date=", ""))
        except ValueError:
            continue
        if start <= d <= end:
            days.append(d.strftime("%Y-%m-%d"))
    return days


def load_ohlcv(dates: list[str]) -> pd.DataFrame:
    records = []
    for d in dates:
        p = DAILY_DIR / f"date={d}" / "data.parquet"
        df = read_pq(
            p, columns=["symbol", "date", "open", "high", "low", "close", "volume"]
        )
        if df.empty:
            continue
        df["symbol"] = norm(df["symbol"])
        df["date"] = pd.to_datetime(df["date"])
        df = df[df.symbol.isin(RELIABLE)]
        records.append(df)
    if not records:
        return pd.DataFrame()
    full = pd.concat(records, ignore_index=True)
    return full.drop_duplicates(subset=["date", "symbol"], keep="last").sort_values(
        ["symbol", "date"]
    )


def load_pe(dates: list[str]) -> pd.DataFrame:
    records = []
    for d in dates:
        p = VAL_DIR / f"date={d}" / "data.parquet"
        df = read_pq(p, columns=["symbol", "date", "pe_ratio"])
        if df.empty:
            continue
        df["symbol"] = norm(df["symbol"])
        df["date"] = pd.to_datetime(df["date"])
        df = df[df.symbol.isin(RELIABLE)]
        records.append(df)
    if not records:
        return pd.DataFrame()
    full = pd.concat(records, ignore_index=True)
    return full.drop_duplicates(subset=["date", "symbol"], keep="last")


# ====== 指标计算 ======
def compute_adx_wilder(g: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's smoothing ADX."""
    g = g.sort_values("date").reset_index(drop=True).copy()
    g["prev_close"] = g["close"].shift(1)
    g["tr"] = np.maximum(
        g["high"] - g["low"],
        np.maximum(
            (g["high"] - g["prev_close"]).abs(),
            (g["low"] - g["prev_close"]).abs(),
        ),
    )
    g["up_move"] = g["high"] - g["prev_close"]
    g["down_move"] = g["prev_close"] - g["low"]
    g["plus_dm"] = np.where(
        (g["up_move"] > g["down_move"]) & (g["up_move"] > 0), g["up_move"], 0.0
    )
    g["minus_dm"] = np.where(
        (g["down_move"] > g["up_move"]) & (g["down_move"] > 0), g["down_move"], 0.0
    )

    n = len(g)
    tr_s = np.full(n, np.nan)
    pdm_s = np.full(n, np.nan)
    mdm_s = np.full(n, np.nan)
    if n > period:
        tr_s[period] = g["tr"].iloc[1 : period + 1].sum()
        pdm_s[period] = g["plus_dm"].iloc[1 : period + 1].sum()
        mdm_s[period] = g["minus_dm"].iloc[1 : period + 1].sum()
        for i in range(period + 1, n):
            tr_s[i] = tr_s[i - 1] - tr_s[i - 1] / period + g["tr"].iloc[i]
            pdm_s[i] = pdm_s[i - 1] - pdm_s[i - 1] / period + g["plus_dm"].iloc[i]
            mdm_s[i] = mdm_s[i - 1] - mdm_s[i - 1] / period + g["minus_dm"].iloc[i]
    g["tr_s"] = tr_s
    g["pdm_s"] = pdm_s
    g["mdm_s"] = mdm_s
    g["plus_di"] = 100 * g["pdm_s"] / g["tr_s"]
    g["minus_di"] = 100 * g["mdm_s"] / g["tr_s"]
    g["dx"] = (
        100 * (g["plus_di"] - g["minus_di"]).abs() / (g["plus_di"] + g["minus_di"])
    )

    adx = np.full(n, np.nan)
    if n > 2 * period:
        adx[2 * period] = g["dx"].iloc[period + 1 : 2 * period + 1].mean()
        for i in range(2 * period + 1, n):
            adx[i] = (adx[i - 1] * (period - 1) + g["dx"].iloc[i]) / period
    g["adx"] = adx
    return g["adx"]


def compute_cmf_20(g: pd.DataFrame) -> pd.Series:
    g = g.sort_values("date").reset_index(drop=True).copy()
    g["hl_range"] = g["high"] - g["low"]
    g["mfv"] = np.where(
        g["hl_range"] > 0,
        ((g["close"] - g["low"]) - (g["high"] - g["close"]))
        / g["hl_range"]
        * g["volume"],
        0.0,
    )
    mfv_roll = g["mfv"].rolling(20, min_periods=15).sum()
    vol_roll = g["volume"].rolling(20, min_periods=15).sum()
    return mfv_roll / vol_roll


def compute_rsi(g: pd.DataFrame, period: int = 14) -> pd.Series:
    g = g.sort_values("date").reset_index(drop=True).copy()
    delta = g["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


def compute_roc(g: pd.DataFrame, n: int) -> pd.Series:
    g = g.sort_values("date").reset_index(drop=True).copy()
    return g["close"].pct_change(n) * 100


def build_panel(ohlcv: pd.DataFrame, pe_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-(date, symbol) factor panel."""
    rows = []
    for _sym, g in ohlcv.groupby("symbol", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        g["adx_14"] = compute_adx_wilder(g, 14)
        g["cmf_20"] = compute_cmf_20(g)
        g["rsi_14"] = compute_rsi(g, 14)
        for n in [6, 20, 60, 120]:
            g[f"roc_{n}"] = compute_roc(g, n)
        out = g[
            [
                "date",
                "symbol",
                "adx_14",
                "cmf_20",
                "rsi_14",
                "roc_6",
                "roc_20",
                "roc_60",
                "roc_120",
            ]
        ].copy()
        rows.append(out)
    panel = pd.concat(rows, ignore_index=True)

    # 合并PE
    pe_df = pe_df.rename(columns={"pe_ratio": "pe"})
    pe_df["date"] = pe_df["date"].dt.strftime("%Y-%m-%d")
    panel["date_str"] = panel["date"].dt.strftime("%Y-%m-%d")
    panel = panel.merge(
        pe_df[["date", "symbol", "pe"]],
        left_on=["date_str", "symbol"],
        right_on=["date", "symbol"],
        how="left",
        suffixes=("", "_pe"),
    )
    return panel.drop(columns=["date_str", "date_pe"])


def build_close_matrix(ohlcv: pd.DataFrame) -> pd.DataFrame:
    return ohlcv.pivot(index="date", columns="symbol", values="close").sort_index()


def forward_returns(
    close_df: pd.DataFrame, hold_days: list[int]
) -> dict[int, pd.DataFrame]:
    out = {}
    for n in hold_days:
        fwd = close_df.shift(-n) / close_df - 1
        out[n] = fwd.stack().reset_index()
        out[n].columns = ["date", "symbol", f"fwd_{n}d"]
    return out


# ====== 回测 ======
def evaluate_strategy(
    panel: pd.DataFrame,
    fwd_dict: dict[int, pd.DataFrame],
    strategies: list[tuple[str, pd.Series]],
    hold_days: list[int],
    label: str = "",
) -> pd.DataFrame:
    """Evaluate strategies. Returns long-format DataFrame of results."""
    results = []
    for n in hold_days:
        fwd = fwd_dict[n]
        merged = panel.merge(fwd, on=["date", "symbol"], how="left")
        ret_col = f"fwd_{n}d"
        for name, mask in strategies:
            sel = merged[mask.values & merged[ret_col].notna()]
            r = sel[ret_col].dropna()
            if len(r) < 3:
                continue
            results.append(
                {
                    "label": label,
                    "hold_n": n,
                    "strategy": name,
                    "n_signals": int(mask.sum()),
                    "n_valid": len(r),
                    "win_rate": float((r > 0).mean()),
                    "mean_ret": float(r.mean()),
                    "median_ret": float(r.median()),
                    "std_ret": float(r.std()),
                    "sharpe": float(r.mean() / r.std() * np.sqrt(252 / n))
                    if r.std() > 0
                    else 0,
                    "max_loss": float(r.min()),
                    "max_gain": float(r.max()),
                }
            )
    return pd.DataFrame(results)


def main() -> None:
    print("=" * 80)
    print("  机器人板块信号回测 (修复版)")
    print(
        f"  股票: {len(RELIABLE)} 只 (300124/301368/600933/603662/603667/603728/688017/688041)"
    )
    print(f"  区间: {START.date()} ~ {END.date()}")
    print("=" * 80)

    # 1. 加载数据
    print("\n加载OHLCV (2024-01 ~ 2026-06) ...")
    ohlcv_days = list_dates(START, END + pd.Timedelta(days=30), DAILY_DIR)
    ohlcv = load_ohlcv(ohlcv_days)
    print(
        f"  OHLCV: {len(ohlcv)} 行, {ohlcv.symbol.nunique()} 只, {ohlcv.date.nunique()} 天"
    )

    print("\n加载PE (stock_valuation) ...")
    pe_days = list_dates(START, END + pd.Timedelta(days=30), VAL_DIR)
    pe_df = load_pe(pe_days)
    print(f"  PE: {len(pe_df)} 行, {pe_df.symbol.nunique()} 只")

    # 2. 构建因子面板
    print("\n构建因子面板 (从OHLCV算 ADX/CMF/RSI/ROC) ...")
    panel = build_panel(ohlcv, pe_df)
    print(
        f"  面板: {len(panel)} 行, 覆盖 {panel.symbol.nunique()} 只, {panel.date.nunique()} 天"
    )
    print("  NaN 比例:")
    for c in ["adx_14", "cmf_20", "rsi_14", "roc_20", "pe"]:
        if c in panel.columns:
            print(f"    {c}: {panel[c].isna().mean() * 100:.1f}%")

    # 3. 收盘价矩阵 + 前瞻
    close_df = build_close_matrix(ohlcv)
    fwd_dict = forward_returns(close_df, HOLD_DAYS)

    # 4. 策略 (基础版)
    base_strategies = [
        ("S0_all (基准)", pd.Series(True, index=panel.index)),
        ("S1_ADX>25", panel["adx_14"] > 25),
        ("S2_ADX+ROC>0", (panel["adx_14"] > 25) & (panel["roc_20"] > 0)),
        (
            "S3_ADX+ROC+PE<80",
            (panel["adx_14"] > 25) & (panel["roc_20"] > 0) & (panel["pe"] < 80),
        ),
        (
            "S4_ADX+ROC+PE+CMF>0.1 ★",
            (panel["adx_14"] > 25)
            & (panel["roc_20"] > 0)
            & (panel["pe"] < 80)
            & (panel["cmf_20"] > 0.1),
        ),
        ("S5_RSI>70", panel["rsi_14"] > 70),
        ("S6_ROC+PE (无ADX/CMF)", (panel["roc_20"] > 0) & (panel["pe"] < 80)),
        ("S7_ADX+CMF (无PE)", (panel["adx_14"] > 25) & (panel["cmf_20"] > 0.1)),
        ("S8_ADX>20 (放松)", panel["adx_14"] > 20),
        ("S9_ADX>30 (严格)", panel["adx_14"] > 30),
    ]

    # 5. 全期评估
    print("\n" + "=" * 80)
    print("  全期评估 (2024-01-02 ~ 2026-05-29)")
    print("=" * 80)
    res_all = evaluate_strategy(panel, fwd_dict, base_strategies, HOLD_DAYS, "全期")
    print(res_all.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 6. 参数敏感性 (S4分解)
    print("\n" + "=" * 80)
    print("  S4 策略参数敏感性 (5日持有)")
    print("=" * 80)
    print(
        f"{'ADX':<6} {'CMF':<6} {'PE':<6} {'信号':<6} {'胜率':<8} {'均值%':<8} {'中位%':<8} {'夏普':<6}"
    )
    for adx_t in [20, 25, 30]:
        for cmf_t in [0.0, 0.05, 0.1, 0.15]:
            for pe_t in [50, 80, 100, 150]:
                mask = (
                    (panel["adx_14"] > adx_t)
                    & (panel["roc_20"] > 0)
                    & (panel["pe"] < pe_t)
                    & (panel["cmf_20"] > cmf_t)
                )
                merged = panel[mask].merge(
                    fwd_dict[5], on=["date", "symbol"], how="left"
                )
                r = merged["fwd_5d"].dropna()
                if len(r) < 3:
                    continue
                win = (r > 0).mean() * 100
                avg = r.mean() * 100
                med = r.median() * 100
                sharpe = r.mean() / r.std() * np.sqrt(252 / 5) if r.std() > 0 else 0
                print(
                    f"{adx_t:<6} {cmf_t:<6.2f} {pe_t:<6} {len(r):<6} {win:<8.1f} {avg:<+8.2f} {med:<+8.2f} {sharpe:<6.2f}"
                )

    # 7. 分年度
    print("\n" + "=" * 80)
    print("  分年度表现 (S0/S4 5日持有)")
    print("=" * 80)
    panel["year"] = panel["date"].dt.year
    for year in [2024, 2025, 2026]:
        sub = panel[panel["year"] == year]
        if sub.empty:
            continue
        for label, mask in [
            ("S0_全部", pd.Series(True, index=sub.index)),
            (
                "S4_★",
                (sub["adx_14"] > 25)
                & (sub["roc_20"] > 0)
                & (sub["pe"] < 80)
                & (sub["cmf_20"] > 0.1),
            ),
        ]:
            merged = sub[mask].merge(fwd_dict[5], on=["date", "symbol"], how="left")
            r = merged["fwd_5d"].dropna()
            if len(r) < 3:
                continue
            print(
                f"  {year} {label:<8} 信号={len(r):>3} 胜率={(r > 0).mean() * 100:>5.1f}% 均值={r.mean() * 100:>+5.2f}% 中位={r.median() * 100:>+5.2f}%"
            )

    # 8. 移动止损模拟 (5日持有, 但若亏损>阈值则提前平仓)
    print("\n" + "=" * 80)
    print("  移动止损: 持有5日 vs 5日+止损-5%")
    print("=" * 80)
    # 构造日内最大回撤
    # 这里简化: 用每日close vs entry price 的 max drawdown
    print(
        f"{'策略':<28} {'无止损均值%':<12} {'止损-5%均值%':<14} {'止损-10%均值%':<14} {'止损-5%胜率':<12}"
    )
    for name, mask in base_strategies:
        if "S0" in name or "S4" in name or "S5" in name or "S6" in name:
            sel = panel[mask].copy()
            # 取每个信号对应的后续5日价格
            results = []
            for _, row in sel.iterrows():
                sym = row["symbol"]
                entry_date = row["date"]
                entry_price = row["pe"]  # 用pe字段存价格? No, need close
                # 找到该日的close
                prices = close_df.loc[
                    entry_date : entry_date + pd.Timedelta(days=10), sym
                ]
                if len(prices) < 2:
                    continue
                p0 = prices.iloc[0]
                p_seq = prices.values
                # 不止损收益
                ret_no_sl = p_seq[min(5, len(p_seq) - 1)] / p0 - 1
                # -5%止损
                ret_sl5 = ret_no_sl
                for p in p_seq[1:6]:
                    if (p / p0 - 1) < -0.05:
                        ret_sl5 = -0.05
                        break
                    ret_sl5 = p / p0 - 1
                # -10%止损
                ret_sl10 = ret_no_sl
                for p in p_seq[1:6]:
                    if (p / p0 - 1) < -0.10:
                        ret_sl10 = -0.10
                        break
                    ret_sl10 = p / p0 - 1
                results.append((ret_no_sl, ret_sl5, ret_sl10))
            if not results:
                continue
            arr = np.array(results)
            print(
                f"  {name:<26} {arr[:, 0].mean() * 100:>+10.2f}% {arr[:, 1].mean() * 100:>+12.2f}% {arr[:, 2].mean() * 100:>+12.2f}% {(arr[:, 1] > 0).mean() * 100:>10.1f}%"
            )

    # 9. 价格趋势背景
    print("\n" + "=" * 80)
    print("  价格背景: 8只股票等权价格曲线 (2024-01-02 = 100)")
    print("=" * 80)
    norm_close = close_df / close_df.iloc[0] * 100
    eq = norm_close.mean(axis=1)
    for d in [
        "2024-01-02",
        "2024-06-30",
        "2024-12-31",
        "2025-06-30",
        "2025-12-31",
        "2026-05-29",
    ]:
        if d in eq.index.strftime("%Y-%m-%d").tolist():
            ts = pd.Timestamp(d)
            if ts in eq.index:
                print(f"  {d}: {eq[ts]:.1f}")

    # 10. 写文件
    out_csv = ROOT / "data_cache" / "backtest" / "robotics_signal_backtest_v2.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_all.to_csv(out_csv, index=False)
    print(f"\n  结果: {out_csv}")


if __name__ == "__main__":
    main()
