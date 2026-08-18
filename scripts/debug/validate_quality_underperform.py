"""信号验证：质量池内「相对指数超跌」反转多窗口验证（只做信号层，不做完整回测）。

思路：
1. HS300 历史成分做候选池（质地较好）
2. 质量筛：pe_ttm 正常 / pb>0 / 市值前 N 大
3. 信号 rel_past_k = 近 k 日相对指数收益（负值 = 相对超跌）
4. 未来持有 HOLD 日的超额收益 = 个股前向收益 - 基准前向收益
5. 若超跌反转成立 → rel_past_k 与 fwd_excess 负相关（IC<0）
   IC<0 且显著 = 反转策略方向成立；IC>0 = 动量方向
"""

from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache

CACHE = FactorCache()
INDEX_CODE = "000300.SH"
INDEX_CODE_RAW = "000300.sh"
START, END = "2018-01-01", "2026-07-31"
WINDOWS = [20, 60, 120, 240]
HOLD = 20
POOL_N = 1000
N_GROUPS = 5


def _read_raw(table: str) -> pd.DataFrame:
    base = Path("data_cache/market_data/daily") / table
    frames = []
    for p in sorted(base.glob("date=*/data.parquet")):
        d = str(p.parent).rsplit("=", 1)[-1]
        if not (START <= d <= END):
            continue
        # 逐文件 read + 归一日期到 str，规避跨分区 schema 漂移合并崩溃
        df = pd.read_parquet(p)
        df["date"] = pd.to_datetime(d)
        df["date"] = df["date"].dt.tz_localize(None).dt.normalize()
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_hs300_members() -> set[str]:
    base = Path("data_cache/market_data/snapshot/index_components")
    members: set[str] = set()
    for p in sorted(base.glob("date=*/data.parquet")):
        df = pd.read_parquet(p)
        if "index_code" not in df.columns:
            continue
        members.update(df[df["index_code"] == INDEX_CODE]["symbol"].str.lower())
    return members


def main() -> None:
    members = load_hs300_members()
    print(f"[info] HS300 历史成分并集: {len(members)} 只")

    ohlcv = CACHE.load_market_panel(START, END)
    close = ohlcv["close"]  # index=date, columns=symbol
    print(f"[info] close panel: {close.shape}")

    stock_cols = [s for s in members if s in close.columns]
    print(f"[info] 成分内股票: {len(stock_cols)}")
    close = close[stock_cols]

    # 基准指数 close
    idx = _read_raw("index_daily")
    idx_close = (
        idx[idx["symbol"] == INDEX_CODE_RAW][["date", "close"]]
        .drop_duplicates()
        .set_index("date")["close"]
        .sort_index()
    )
    idx_close = idx_close.reindex(close.index).ffill()
    print(
        f"[info] 基准 {INDEX_CODE_RAW} close/n={len(idx_close)} last={idx_close.iloc[-1]:.0f}"
    )

    # 质量筛数据（daily_basic: pe_ttm/pb/total_mv，全 A 覆盖更全）
    sv = _read_raw("daily_basic")
    sv["symbol"] = sv["symbol"].str.lower()
    sv = sv[sv["symbol"].isin(stock_cols)]
    pe = (
        sv.pivot_table(index="date", columns="symbol", values="pe_ttm", aggfunc="last")
        .reindex(close.index)
        .ffill()
    )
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

    pe_ok = (pe > 0) & (pe < 200)
    pb_ok = pb > 0
    mc_rank = mc.rank(axis=1, ascending=False) <= POOL_N
    quality = (pe_ok & pb_ok & mc_rank).fillna(False)
    print(f"[info] 质量池日度平均规模: {quality.sum().mean():.0f} / {len(stock_cols)}")

    # 相对基准 = 个股 / 基准
    rel = close.div(idx_close, axis=0)

    # 前向超额收益 = （个股前向 HOLD） - （基准前向 HOLD）
    fwd_ex = close.shift(-HOLD) / close - 1
    fwd_idx = idx_close.shift(-HOLD) / idx_close - 1
    fwd_excess = fwd_ex.sub(fwd_idx, axis=0)

    print(
        f"\n{'窗口':<6}{'n_days':>7}{'IC':>9}{'IC_std':>9}{'t-stat':>8}{'raw_IC':>9}  结论"
    )
    for k in WINDOWS:
        rel_past = rel / rel.shift(k) - 1  # 近k日相对跌幅（-0.1 = 跌10%相对）
        ics, ics_raw = [], []
        for dt in close.index:
            sig, fut = rel_past.loc[dt], fwd_excess.loc[dt]
            mask = (~sig.isna()) & (~fut.isna()) & quality.loc[dt]
            if mask.sum() < 30:
                continue
            s, f = sig[mask].rank(), fut[mask].rank()
            ics.append(np.corrcoef(s, f)[0, 1])
            mask_raw = (~sig.isna()) & (~fut.isna())
            if mask_raw.sum() >= 30:
                sr, fr = sig[mask_raw].rank(), fut[mask_raw].rank()
                ics_raw.append(np.corrcoef(sr, fr)[0, 1])
        ic = np.nanmean(ics)
        std = np.nanstd(ics) if len(ics) > 1 else 0.0
        t = ic / (std / np.sqrt(len(ics))) if std > 0 else 0.0
        ic_raw = np.nanmean(ics_raw) if ics_raw else float("nan")
        verdict = (
            "反转有效"
            if ic < -0.02
            else "无效/平坦"
            if abs(ic) < 0.02
            else "动量(反向)"
        )
        print(
            f"[{k:>4}]{len(ics):>7}{ic:>9.4f}{std:>9.4f}{t:>8.2f}{ic_raw:>9.4f}  {verdict}"
        )

    # --- 6. 对有效窗口做分组单调性：Q1=跌最多(最负 rel_past) ... Q5=跌最少 ---
    print("\n\n=== 分组前向超额收益（相对基准，HOLD=20日）===")
    print(
        f"{'窗口':<6}"
        + "".join(f"  Q{i}   " for i in range(1, 6))
        + "     Q1-Q5   t(Q1-Q5)"
    )
    for k in WINDOWS:
        rel_past = rel / rel.shift(k) - 1
        grp_fwd: list[list[float]] = [[] for _ in range(N_GROUPS)]
        diffs: list[float] = []
        for dt in close.index:
            sig, fut = rel_past.loc[dt], fwd_excess.loc[dt]
            mask = (~sig.isna()) & (~fut.isna()) & quality.loc[dt]
            if mask.sum() < N_GROUPS * 10:
                continue
            s, f = sig[mask], fut[mask]
            cutoff = (
                [-np.inf, *list(np.quantile(s, np.linspace(0, 1, N_GROUPS + 1)[1:-1])), np.inf]
            )
            for gi in range(N_GROUPS):
                sel = (s >= cutoff[gi]) & (s < cutoff[gi + 1])
                if sel.sum() > 0:
                    grp_fwd[gi].extend(f[sel].tolist())
            diffs.append(np.mean(f[s <= cutoff[1]]) - np.mean(f[s >= cutoff[-2]]))
        if not grp_fwd[0]:
            continue
        means = [np.mean(g) * 100 for g in grp_fwd]
        dt_mean = np.mean(diffs)
        dt_std = np.std(diffs) if len(diffs) > 1 else 0.0
        dt_t = dt_mean / (dt_std / np.sqrt(len(diffs))) * 100 if dt_std > 0 else 0.0
        print(
            f"[{k:>4}]  "
            + " ".join(f"{m:>7.2f}" for m in means)
            + f"      {dt_mean * 100:>7.2f}   t={dt_t:.2f}"
        )

    print(
        "\nQ1(相对跌最多) 前向超额若显著>0 且单调递减到 Q5 → 反转策略（买超跌）方向确认"
    )


if __name__ == "__main__":
    main()
