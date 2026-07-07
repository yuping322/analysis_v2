"""
另类数据因子 IC 评估 — 龙虎榜 + 融资融券

从 Parquet 分区批量构建截面面板 → FactorEval.ic()

龙虎榜因子（日频，仅上榜日有值）：
  dt_net_amount     — 龙虎榜净额（当日 sum）
  dt_buy_amount     — 龙虎榜买入额
  dt_sell_amount    — 龙虎榜卖出额
  dt_appearances    — 上榜次数

融资融券因子（日频，全截面覆盖，仅融资标的）：
  margin_balance_chg_1d  — 融资余额日变化率
  margin_buy_ratio       — 融资买入额 / 成交额（约）
  margin_net_buy_ratio   — (融资买入-偿还) / 融资余额
"""

import pathlib
import sys

import numpy as np
import pandas as pd

# ── 项目路径 ──
PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.unified.evaluator import FactorEval

CACHE = FactorCache()
EVAL = FactorEval()
DATA = PROJECT / "data_cache" / "market_data" / "daily"
DT_DIR = DATA / "dragon_tiger"
MT_DIR = DATA / "margin_trading"

START = "2021-07-21"
END = "2026-07-02"
WARMUP = 20  # 前 20 天仅用于构建 margin 变化率因子


def _collect_dt_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    """龙虎榜因子面板：从 Parquet 分区批量加载。
    
    dtype=float64，缺失=0（未上榜视为无信号）。
    """
    panels: dict[str, list[pd.Series]] = {
        "dt_net_amount": [],
        "dt_buy_amount": [],
        "dt_sell_amount": [],
        "dt_appearances": [],
    }
    # 汇总 1d：同一天同股票多 rank → sum
    agg_cols = {"net_amount": "sum", "buy_amount": "sum", "sell_amount": "sum"}
    
    # 龙虎榜起始日（数据从 2021-07-21 开始）
    dt_start = "2021-07-21"
    date_dirs = sorted(
        [d for d in DT_DIR.glob("date=*") if dt_start <= d.name.split("=")[1] <= end]
    )
    for dpath in date_dirs:
        date_str = dpath.name.split("=")[1]
        dt = pd.to_datetime(date_str)
        f = dpath / "data.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f, columns=["symbol", "net_amount", "buy_amount", "sell_amount"])
        df = df.dropna(subset=["symbol"])
        for col, agg in agg_cols.items():
            ser = df.groupby("symbol")[col].agg(agg)
            ser.name = dt
            panels[f"dt_{col}"].append(ser)
        # appearances = 上榜次数 = groupby count
        cnt = df.groupby("symbol").size()
        cnt.name = dt
        panels["dt_appearances"].append(cnt)
    
    result = {}
    for name, series_list in panels.items():
        panel = pd.DataFrame(series_list).T  # date×symbol
        panel.index = pd.to_datetime(panel.index)
        panel = panel.fillna(0.0).astype(np.float64)
        panel = panel.sort_index().sort_index(axis=1)
        result[name] = panel
    return result


def _collect_mt_panels(start: str, end: str) -> dict[str, pd.DataFrame]:
    """融资融券因子面板。
    
    构建连续时间序列因子（非事件型，所以有变化率类因子）。
    """
    date_dirs = sorted(
        [d for d in MT_DIR.glob("date=*") if start <= d.name.split("=")[1] <= end]
    )
    
    # 先全量读成时间序列
    records = []
    for dpath in date_dirs:
        date_str = dpath.name.split("=")[1]
        dt = pd.to_datetime(date_str)
        f = dpath / "data.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f, columns=["symbol", "margin_balance", "margin_buy", "margin_repay"])
        df["date"] = dt
        records.append(df)
    
    if not records:
        return {}
    
    all_df = pd.concat(records, ignore_index=True)
    
    # → pivot (date×symbol, value)
    def _pivot(col: str) -> pd.DataFrame:
        p = all_df.pivot_table(index="date", columns="symbol", values=col, aggfunc="first")
        p.index = pd.to_datetime(p.index)
        p = p.sort_index().sort_index(axis=1)
        return p.astype(np.float64)
    
    balance = _pivot("margin_balance")
    buy = _pivot("margin_buy")
    repay = _pivot("margin_repay")
    
    # 因子 1：融资余额日变化率
    chg = balance.pct_change().replace([np.inf, -np.inf], np.nan)
    
    # 因子 2：融资买入强度 = 融资买入 / 前日余额
    buy_ratio = buy / balance.shift(1).replace(0, np.nan)
    buy_ratio = buy_ratio.replace([np.inf, -np.inf], np.nan)
    
    # 因子 3：净融资买入率 = (买入 - 偿还) / 前日余额
    net = (buy - repay) / balance.shift(1).replace(0, np.nan)
    net = net.replace([np.inf, -np.inf], np.nan)
    
    return {
        "mt_balance_chg_1d": chg,
        "mt_buy_ratio": buy_ratio,
        "mt_net_buy_ratio": net,
    }


def main():
    print("=" * 60)
    print("另类数据因子 IC 评估")
    print(f"  区间: {START} ~ {END}")
    print("=" * 60)
    
    # 1. 龙虎榜面板
    print("\n[1/3] 加载龙虎榜因子面板 ...")
    dt_panels = _collect_dt_panels(START, END)
    print(f"  dt_net_amount:  {dt_panels['dt_net_amount'].shape}")
    print(f"  dt_buy_amount:  {dt_panels['dt_buy_amount'].shape}")
    
    # 2. 融资融券面板
    print("\n[2/3] 加载融资融券因子面板 ...")
    mt_panels = _collect_mt_panels("2025-05-08", END)
    print(f"  mt_balance_chg_1d: {mt_panels['mt_balance_chg_1d'].shape}")
    
    # 3. 日收益率面板（对齐用 FactorCache）
    print("\n[3/3] 加载日收益率面板 ...")
    ohlcv = CACHE.load_market_panel(START, END)
    close = ohlcv["close"]
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan)
    # 收益率要前移至因子日期对齐：factor[t] 预测 return[t+1]
    # FactorEval.ic() 内部做截面相关，这里用 forward returns
    returns = returns.shift(-1)
    
    # 4. 跑 IC
    print("\n" + "=" * 60)
    print("IC 评估结果")
    print("=" * 60)
    
    all_panels = {**dt_panels, **mt_panels}
    results = {}
    
    for name, panel in all_panels.items():
        # 对齐日期和股票
        common_dates = panel.index.intersection(returns.index)
        common_symbols = panel.columns.intersection(returns.columns)
        if len(common_dates) == 0 or len(common_symbols) == 0:
            print(f"  {name:20s} → 无重叠数据，跳过")
            continue
        
        f = panel.loc[common_dates, common_symbols]
        r = returns.loc[common_dates, common_symbols]
        
        ic_series = EVAL.ic(f, r, method="rank", min_stocks=10)
        summary = EVAL.ic_summary(ic_series)
        results[name] = summary
        
        print(f"\n  {name:20s}  mean_ic={summary['mean_ic']:.4f}  "
              f"IR={summary['ir']:.2f}  "
              f"t={summary['t_stat']:.1f}  "
              f"p={summary['p_value']:.4f}  "
              f"pos%={summary['pos_pct']:.0%}  "
              f"n={summary['n_days']}")
    
    # 5. 排序
    print("\n" + "-" * 60)
    print("排序 (按 mean_IC 降序):")
    ranked = sorted(results.items(), key=lambda x: abs(x[1]["mean_ic"]), reverse=True)
    for i, (name, s) in enumerate(ranked, 1):
        print(f"  {i:2d}. {name:25s}  IC={s['mean_ic']:.4f}  IR={s['ir']:.2f}  p={s['p_value']:.4f}")


if __name__ == "__main__":
    main()
