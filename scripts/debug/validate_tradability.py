"""20日相对超跌反转策略的可交易性检查（月调仓，等权，含成本）。

验证：在 HS300 质量池内，每月底买「近20日相对指数跌最多」的股票
（Q1 组），持有20日。对比：买入持有基准 / 等权全池。
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache

INDEX_CODE_RAW = "000300.sh"
START, END = "2018-01-01", "2026-07-31"
HOLD = 20
K = 20
COST = 0.003  # 单边换手成本 0.3%
Q_SELECT = 0.2  # 每期买跌最多 20%


def _read_raw(table: str) -> pd.DataFrame:
    base = Path("data_cache/market_data/daily") / table
    frames = []
    for p in sorted(base.glob("date=*/data.parquet")):
        d = str(p.parent).rsplit("=", 1)[-1]
        if not (START <= d <= END):
            continue
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(d)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    cache = FactorCache()
    members: set[str] = set()
    base = Path("data_cache/market_data/snapshot/index_components")
    for p in sorted(base.glob("date=*/data.parquet")):
        df = pd.read_parquet(p)
        members.update(df[df["index_code"] == "000300.SH"]["symbol"].str.lower())

    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    stock_cols = [s for s in members if s in close.columns]
    close = close[stock_cols]

    idx = _read_raw("index_daily")
    idx_close = (
        idx[idx["symbol"] == INDEX_CODE_RAW][["date", "close"]]
        .drop_duplicates()
        .set_index("date")["close"]
        .sort_index()
    )
    idx_close = idx_close.reindex(close.index).ffill()

    sv = _read_raw("daily_basic")
    sv["symbol"] = sv["symbol"].str.lower()
    sv = sv[sv["symbol"].isin(stock_cols)]
    pb = (
        sv.pivot_table(index="date", columns="symbol", values="pb", aggfunc="last")
        .reindex(close.index)
        .ffill()
    )
    mc = (
        sv.pivot_table(
            index="date", columns="symbol", values="total_mv", aggfunc="last"
        )
        .reindex(close.index)
        .ffill()
    )
    quality = ((pb > 0) & (mc.rank(axis=1, ascending=False) <= 1000)).fillna(False)

    rel = close.div(idx_close, axis=0)
    rel_past = rel / rel.shift(K) - 1
    fwd = close.shift(-HOLD) / close - 1
    fwd_idx = idx_close.shift(-HOLD) / idx_close - 1

    # 每月末调仓
    monthly_dates = close.index[close.index.month.diff() != 0]
    strat_ret: list[float] = []
    idx_ret: list[float] = []
    ew_ret: list[float] = []
    turnover: list[float] = []
    last_picks: set[str] = set()
    for i, dt in enumerate(monthly_dates):
        sig, fut, q = rel_past.loc[dt], fwd.loc[dt], quality.loc[dt]
        mask = (~sig.isna()) & (~fut.isna()) & q
        if mask.sum() < 30:
            continue
        n_sel = max(1, int(mask.sum() * Q_SELECT))
        ranked = sig[mask].sort_values()  # 最负在前
        picks = set(ranked.index[:n_sel])
        # 前向收益（持有到 dt+HOLD）
        strat_ret.append(np.mean(fut[list(picks)]))
        ew_ret.append(np.mean(fut[mask]))
        idx_ret.append(fwd_idx.loc[dt])
        # 换手近似：与上期重叠度
        if i > 0:
            turnover.append(1 - len(picks & last_picks) / len(picks))
        last_picks = picks

    s, i_, e = np.array(strat_ret), np.array(idx_ret), np.array(ew_ret)
    turns = np.array(turnover)
    net = s - np.mean(turns) * COST if len(turns) else s

    def ann(x: np.ndarray) -> tuple[float, float]:
        mean, std = x.mean(), x.std(ddof=1) if len(x) > 1 else 0
        return mean * 12, (mean * 12) / (std * np.sqrt(12)) if std > 0 else 0.0

    as_, ss_ = ann(s)
    ai, si = ann(i_)
    ae, se = ann(e)
    an, sn = ann(net)
    print(f"n_rebalance={len(s)}  avg换手={np.mean(turns):.2f}  单边成本={COST}")
    print(f"{'':<16}{'年化':>8}{'Sharpe':>8}")
    print(f"{'Q1超跌反转(毛)':<16}{as_:>8.2%}{ss_:>8.2f}")
    print(f"{'Q1超跌反转(净)':<16}{an:>8.2%}{sn:>8.2f}")
    print(f"{'等权全质量池':<16}{ae:>8.2%}{se:>8.2f}")
    print(f"{'基准HS300':<16}{ai:>8.2%}{si:>8.2f}")
    # 相对基准
    ex = s - i_
    print(
        f"\n相对基准超额(毛): 年化 {ann(ex)[0]:.2%}  t={ann(ex)[0] / (ex.std(ddof=1) / np.sqrt(len(ex))) if len(ex) > 1 else 0:.2f}"
    )

    # 分年度
    if isinstance(monthly_dates, pd.DatetimeIndex):
        yrs = pd.Series(s, index=monthly_dates[: len(s)]).resample("YE").sum()
        yrs_i = pd.Series(i_, index=monthly_dates[: len(i_)]).resample("YE").sum()
        print("\n分年度收益（毛）")
        for y, (a, b) in enumerate(zip(yrs, yrs_i, strict=False)):
            print(
                f"  {yrs.index[y].year}: 策略 {a:.2%}   基准 {b:.2%}   超额 {a - b:+.2%}"
            )


if __name__ == "__main__":
    main()
