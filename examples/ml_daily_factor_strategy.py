#!/usr/bin/env python3
"""
日频 ML 因子策略示例 — LightGBM walk-forward + vectorbt 回测

流程:
  1. 加载日频因子数据 (data_cache/ml_data/factors/)
  2. 预处理: 过滤停牌/ST/涨跌停, 截面 rank 标准化
  3. Walk-forward 训练 LightGBM, 生成 OOS 预测
  4. 按预测分数构建 long-short 组合
  5. vectorbt 全指标回测

用法:
    uv run python examples/ml_daily_factor_strategy.py
    uv run python examples/ml_daily_factor_strategy.py --start 2024-01-01 --end 2026-04-30
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ── 项目路径 ──
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
from analysis_v2.core.config import ML_DATA_DIR
from analysis_v2.core.ic_core import cross_sectional_ic_long

FACTORS_DIR = ML_DATA_DIR / "factors"
OUTPUT_DIR = PROJ / "data_cache" / "examples" / "ml_daily_factor"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════
#  1. 数据加载
# ═══════════════════════════════════════════════════════════════════════


def load_daily_panel(start: str, end: str) -> tuple[pd.DataFrame, list[str]]:
    """加载日频因子面板, 返回 (panel, factor_cols)"""
    files = sorted(FACTORS_DIR.rglob("factors_*.csv"))
    files = [
        f
        for f in files
        if start.replace("-", "")
        <= f.stem.replace("factors_", "")
        <= end.replace("-", "")
        and f.stat().st_size > 1000
    ]
    if not files:
        raise FileNotFoundError(f"无日频数据: {FACTORS_DIR} ({start} ~ {end})")

    # 以第一个文件的列作为标准 schema（避免不同文件 schema 差异导致污染）
    std_cols = set(pd.read_csv(files[0], nrows=0).columns)
    factor_cols = sorted(
        std_cols
        - {
            "instrument",
            "trade_date",
            "close",
            "volume",
            "is_suspended",
            "is_st",
            "is_limit",
            "risk_flag",
            "future_return_1d",
            "future_return_3d",
            "future_return_5d",
            "future_return_10d",
            "open",
            "high",
            "low",
            "amount",
        }
    )
    logger.info("标准因子列: %d", len(factor_cols))

    dfs = []
    for f in files:
        try:
            cols = list(std_cols & set(pd.read_csv(f, nrows=0).columns))
            dfs.append(pd.read_csv(f, usecols=cols, low_memory=False))
        except Exception:
            pass

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    logger.info(
        "面板: %s, 交易日=%d, 股票=%d",
        panel.shape,
        panel["trade_date"].nunique(),
        panel["instrument"].nunique(),
    )
    return panel, factor_cols


# ═══════════════════════════════════════════════════════════════════════
#  2. 特征预处理
# ═══════════════════════════════════════════════════════════════════════


def preprocess(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    """过滤不可交易股票 + 截面 rank 标准化"""
    mask = (df["is_suspended"] == 0) & (df["is_st"] == 0) & (df["is_limit"] == 0)
    df = df[mask].copy()
    for col in factor_cols:
        if col in df.columns:
            df[col] = df.groupby("trade_date")[col].transform(
                lambda s: s.fillna(s.median()).rank(pct=True) - 0.5
            )
    # 标签: future_return_1d 截面 rank
    df["label"] = df.groupby("trade_date")["future_return_1d"].transform(
        lambda s: s.rank(pct=True) - 0.5
    )
    return df.dropna(subset=["label"])


# ═══════════════════════════════════════════════════════════════════════
#  3. Walk-Forward 训练
# ═══════════════════════════════════════════════════════════════════════


def walk_forward_oos(
    clean: pd.DataFrame,
    features: list[str],
    train_start_idx: int = 200,
    val_window: int = 63,
    n_estimators: int = 500,
) -> pd.DataFrame:
    """
    扩展窗口 walk-forward 训练, 返回 OOS 预测.
    使用 LightGBM, 每折训练后预测下一段 OOS.
    """
    import lightgbm as lgb

    all_dates = sorted(clean["trade_date"].unique())
    idx = train_start_idx
    folds = []

    while idx < len(all_dates) - 20:
        train_dates = all_dates[:idx]
        val_end = min(idx + val_window, len(all_dates))
        val_dates = all_dates[idx:val_end]

        train_df = clean[clean["trade_date"].isin(train_dates)]
        val_df = clean[clean["trade_date"].isin(val_dates)]
        if len(train_df) < 5000 or len(val_df) < 500:
            idx = val_end
            continue

        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=0.03,
            max_depth=5,
            num_leaves=32,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        model.fit(train_df[features].fillna(0).values, train_df["label"].values)

        val_pred = val_df[["trade_date", "instrument", "label"]].copy()
        val_pred["y_pred"] = model.predict(val_df[features].fillna(0).values)
        folds.append(val_pred)

        logger.info(
            "  折 %d: train=%s~%s(%dd) → val=%s~%s(%dd)",
            len(folds) - 1,
            train_dates[0].strftime("%m-%d"),
            train_dates[-1].strftime("%m-%d"),
            len(train_dates),
            val_dates[0].strftime("%m-%d"),
            val_dates[-1].strftime("%m-%d"),
            len(val_dates),
        )
        idx = val_end

    oos = pd.concat(folds, ignore_index=True).sort_values(["trade_date", "instrument"])
    logger.info("OOS 预测: %s, 交易日=%d", oos.shape, oos["trade_date"].nunique())
    return oos


# ═══════════════════════════════════════════════════════════════════════
#  4. 构建 long-short 组合 & 回测
# ═══════════════════════════════════════════════════════════════════════


def build_long_short_pnl(oos_pred: pd.DataFrame, clean: pd.DataFrame) -> pd.DataFrame:
    """
    根据 OOS 预测构建多空组合 PnL.

    策略: 每交易日前 30% 做多, 后 30% 做空, 等权.
    返回每日 PnL DataFrame.
    """
    # 对齐收益
    rt = clean[["trade_date", "instrument", "future_return_1d"]].rename(
        columns={"future_return_1d": "ret"}
    )
    m = oos_pred.merge(rt, on=["trade_date", "instrument"], how="left")

    daily_pnl = []
    for date, grp in m.groupby("trade_date", sort=True):
        grp = grp.dropna(subset=["y_pred", "ret"]).sort_values(
            "y_pred", ascending=False
        )
        if len(grp) < 20:
            continue
        n = max(1, int(len(grp) * 0.3))
        long_ret = grp["ret"].iloc[:n].mean()
        short_ret = grp["ret"].iloc[-n:].mean()
        daily_pnl.append({"date": date, "pnl": (long_ret - short_ret) / 2})

    pnl_df = pd.DataFrame(daily_pnl).set_index("date")
    return pnl_df


def compute_ic(oos_pred: pd.DataFrame, clean: pd.DataFrame) -> dict:
    """计算 OOS 日频 IC / ICIR"""
    rt = clean[["trade_date", "instrument", "future_return_1d"]].rename(
        columns={"future_return_1d": "ret"}
    )
    m = oos_pred.merge(rt, on=["trade_date", "instrument"], how="left").dropna(
        subset=["y_pred", "ret"]
    )
    ic_s = cross_sectional_ic_long(
        m,
        factor_col="y_pred",
        label_col="ret",
        date_col="trade_date",
        min_stocks=5,
    ).dropna()
    return {
        "ic_mean": float(ic_s.mean()),
        "ic_ir": float(ic_s.mean() / (ic_s.std() + 1e-8)),
        "ic_std": float(ic_s.std()),
    }


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════


def main():
    import argparse

    p = argparse.ArgumentParser(description="ML 日频因子策略 — walk-forward + vbt 回测")
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--mid", default="2025-06-01", help="训练/OOS 分割点")
    p.add_argument("--end", default="2026-04-30")
    p.add_argument("--n-estimators", type=int, default=500)
    p.add_argument("--top-pct", type=float, default=0.3, help="多空分位数")
    args = p.parse_args()
    t0 = time.time()

    # ── 1. 加载 & 预处理 ──
    logger.info("=" * 60)
    logger.info("加载日频数据 %s ~ %s", args.start, args.end)
    panel, factor_cols = load_daily_panel(args.start, args.end)
    clean = preprocess(panel, factor_cols)
    features = [c for c in factor_cols if c in clean.columns]
    logger.info("预处理完成: %s, 特征=%d", clean.shape, len(features))

    # ── 2. Walk-Forward 训练 ──
    logger.info("Walk-Forward 训练 (LightGBM n_est=%d)...", args.n_estimators)
    all_dates = sorted(clean["trade_date"].unique())
    mid_date = pd.Timestamp(args.mid)
    train_start_idx = next(
        (i for i, d in enumerate(all_dates) if d >= mid_date and i >= 200),
        None,
    )
    if train_start_idx is None:
        logger.error("数据不足, mid=%s", args.mid)
        return 1

    oos_pred = walk_forward_oos(
        clean, features, train_start_idx=train_start_idx, n_estimators=args.n_estimators
    )
    if oos_pred is None or len(oos_pred) < 100:
        logger.error("OOS 预测失败")
        return 1

    # ── 3. 构建 PnL ──
    logger.info("构建 long-short PnL (top %.0f%%)...", args.top_pct * 100)
    pnl = build_long_short_pnl(oos_pred, clean)
    logger.info("PnL 序列: %d 个交易日", len(pnl))

    # ── 4. IC 指标 ──
    ic_metrics = compute_ic(oos_pred, clean)

    # ── 5. vectorbt 全指标回测 ──
    logger.info("=" * 60)
    logger.info("vectorbt 回测...")

    # 将 PnL 转为净值曲线 (初始净值 1.0)
    eq = (1 + pnl["pnl"]).cumprod()
    eq.index = pd.DatetimeIndex(eq.index)

    # vectorbt Portfolio — 从每日收益率序列构建（正确反映日频调仓）
    returns = pnl["pnl"].copy()
    returns.index = pd.DatetimeIndex(returns.index)

    pf = vbt.Portfolio.from_returns(
        returns,
        init_cash=1000,
        freq="D",
    )

    stats = pf.stats()
    drawdown = pf.drawdown()

    # ── 6. 打印完整结果 ──
    print("\n" + "=" * 70)
    print("  ML 日频因子策略 — 回测报告")
    print("=" * 70)
    print(
        f"  策略:         Long/Short (top{args.top_pct * 100:.0f}/bottom{args.top_pct * 100:.0f}, EW)"
    )
    print(f"  模型:         LightGBM ({args.n_estimators} trees, depth=5)")
    print(f"  回测区间:     {pnl.index[0].date()} ~ {pnl.index[-1].date()}")
    print(f"  交易日:       {len(pnl)}")
    print(f"  特征/因子数:  {len(features)}")
    print(f"  日频 IC:      {ic_metrics['ic_mean']:.4f}")
    print(f"  日频 ICIR:    {ic_metrics['ic_ir']:.4f}")
    print(f"  日频 IC std:  {ic_metrics['ic_std']:.4f}")
    print("\n  ── vectorbt 核心指标 ──")

    key_metrics = [
        "Total Return [%]",
        "Max Drawdown [%]",
        "Max Drawdown Duration",
        "Win Rate [%]",
        "Profit Factor",
        "Expectancy",
        "Sharpe Ratio",
        "Calmar Ratio",
        "Sortino Ratio",
        "Omega Ratio",
        "Total Trades",
        "Total Closed Trades",
        "Avg Winning Trade [%]",
        "Avg Losing Trade [%]",
        "Avg Winning Trade Duration",
        "Avg Losing Trade Duration",
    ]
    for m in key_metrics:
        try:
            val = stats.loc[m]
            print(f"    {m:30s}: {val}")
        except Exception:
            pass

    # 自定义指标
    total_ret = float(pnl["pnl"].sum())
    ann_ret = float((1 + total_ret) ** (252 / len(pnl)) - 1) if len(pnl) > 0 else 0
    ann_vol = float(pnl["pnl"].std() * np.sqrt(252))
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    dd_series = (eq.cummax() - eq) / eq.cummax()
    max_dd = float(dd_series.max())
    calmar = ann_ret / max_dd if max_dd > 0 else np.inf
    win_rate = float((pnl["pnl"] > 0).mean())

    print("\n  ── 自定义验证 ──")
    print(f"    annualized_return:             {ann_ret * 100:+7.2f}%")
    print(f"    sharpe_ratio:                  {sharpe:>7.2f}")
    print(f"    calmar_ratio:                  {calmar:>7.2f}")
    print(f"    max_drawdown:                  {max_dd * 100:>7.2f}%")
    print(f"    win_rate:                      {win_rate * 100:>7.0f}%")
    print(f"    total_return:                  {total_ret * 100:+7.2f}%")

    # 月度统计
    pnl["month"] = pnl.index.to_period("M")
    monthly = pnl.groupby("month")["pnl"].sum()
    m_ann = (1 + monthly.sum()) ** (12 / len(monthly)) - 1 if len(monthly) > 0 else 0
    m_sharpe = monthly.mean() / monthly.std() * np.sqrt(12) if monthly.std() > 0 else 0
    m_win = (monthly > 0).mean()
    print(f"    monthly_win_rate:              {m_win * 100:>7.0f}%")
    print(f"    monthly_sharpe:                {m_sharpe:>7.2f}")

    # ── 7. 保存 ──
    pnl.to_csv(OUTPUT_DIR / "daily_pnl.csv")
    eq.to_csv(OUTPUT_DIR / "equity_curve.csv")
    pd.DataFrame(
        [
            {
                "strategy": "ML_LongShort",
                "ann_return": ann_ret,
                "sharpe": sharpe,
                "calmar": calmar,
                "max_dd": max_dd,
                "win_rate": win_rate,
                "monthly_win": m_win,
                "daily_ic": ic_metrics["ic_mean"],
                "daily_icir": ic_metrics["ic_ir"],
                "n_days": len(pnl),
                "n_features": len(features),
            }
        ]
    ).to_csv(OUTPUT_DIR / "summary.csv", index=False)

    logger.info("结果保存至: %s/", OUTPUT_DIR)
    print(f"\n耗时: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
