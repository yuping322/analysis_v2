"""
滚动训练回测框架：严格 OOS + T+1 语义 + 截面 IC 统一

核心原则：
1. 每月/每季重训一次，只用历史数据
2. 训练窗口：过去 24 个月
3. Gap：1 个月（防止数据泄漏）
4. 测试窗口：下一个月
5. 严格保证 train_end < gap_start < test_start

用法：
    cd autoresearch_ml_joinquant_factor_v2
    python3 v3/pipelines/rolling_backtest.py --start 2024-01-01 --end 2026-04-30
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import CACHE_DIR, PROJECT_ROOT
from analysis_v2.core.ic_core import cross_sectional_ic_long
from analysis_v2.ml.v3.backtest.engine_daily import run_daily_backtest
from analysis_v2.ml.v3.common.config import DailyConfig
from analysis_v2.ml.v3.evaluation.metrics_daily import (
    compute_all_metrics,
)
from analysis_v2.ml.v3.ml.model_inference import score_cross_section
from analysis_v2.ml.v3.portfolio.optimizer import build_long_only_portfolio
from analysis_v2.ml.v3.rules.rule_registry import apply_all_rules
from analysis_v2.ml.v3.signals.signal_builder import (
    apply_holding_decay,
    smooth_signal_ema,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("rolling_backtest")

FACTORS_DIR = str(CACHE_DIR / "ml_data" / "factors")
MODEL_DIR = str(PROJECT_ROOT / "output" / "v3" / "models")
OUTPUT_DIR = str(CACHE_DIR / "temp" / "v3" / "rolling_backtest")


# ── CLI ───────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description="滚动训练回测框架")
    p.add_argument("--start", default="2024-01-01", help="回测起始日期")
    p.add_argument("--end", default="2026-04-30", help="回测结束日期")
    p.add_argument("--train-window-months", type=int, default=24, help="训练窗口（月）")
    p.add_argument("--gap-months", type=int, default=1, help="训练/测试间隔（月）")
    p.add_argument(
        "--retrain-freq", default="M", choices=["M", "Q"], help="重训频率（M=月，Q=季）"
    )
    p.add_argument(
        "--model-type",
        default="ridge",
        choices=["ridge", "gbm", "lightgbm"],
        help="模型类型",
    )
    p.add_argument("--top-k", type=int, default=50, help="持仓数量")
    p.add_argument("--ema-halflife", type=int, default=3, help="EMA 半衰期（天）")
    p.add_argument("--min-holding-days", type=int, default=5, help="最小持有期（天）")
    p.add_argument("--turnover-cap", type=float, default=0.3, help="日换手上限")
    p.add_argument(
        "--label-horizon",
        type=int,
        default=1,
        choices=[1, 3, 5, 10],
        help="标签周期（天），默认 1",
    )
    return p.parse_args()


# ── 数据加载 ──────────────────────────────────────────────────────────────────


def load_panel(
    start: str,
    end: str,
    factor_cols: list[str],
    factors_dir: str = FACTORS_DIR,
) -> pd.DataFrame:
    """加载天级 CSV 面板。"""
    start_c, end_c = start.replace("-", ""), end.replace("-", "")
    files = sorted(Path(factors_dir).rglob("factors_*.csv"))
    files = [
        f
        for f in files
        if start_c <= f.stem.replace("factors_", "") <= end_c
        and f.stat().st_size > 1000
    ]

    if not files:
        raise FileNotFoundError(f"无 CSV 文件：{factors_dir} ({start} ~ {end})")

    logger.info("加载 %d 个文件（%s ~ %s）", len(files), files[0].stem, files[-1].stem)

    # 先读一个文件确认列名
    sample_file = files[0]
    sample = pd.read_csv(sample_file, nrows=0)
    available_cols = set(sample.columns.tolist())

    base_cols = [
        "instrument",
        "trade_date",
        "is_suspended",
        "is_st",
        "is_limit",
        "future_return_1d",
        "close",
        "volume",
        "risk_flag",
    ]
    # 多周期收益列（仅加载存在的）
    for h in [3, 5, 10]:
        col = f"future_return_{h}d"
        if col in available_cols:
            base_cols.append(col)
    dfs = []
    for f in files:
        try:
            header = pd.read_csv(f, nrows=0).columns.tolist()
            load_cols = base_cols + [c for c in factor_cols if c in header]
            df = pd.read_csv(f, usecols=load_cols, low_memory=False)
            dfs.append(df)
        except Exception as e:
            logger.warning("跳过 %s: %s", f.name, e)

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    logger.info(
        "面板 shape=%s，交易日=%d，股票=%d",
        panel.shape,
        panel["trade_date"].nunique(),
        panel["instrument"].nunique(),
    )
    return panel


# ── 特征预处理 ────────────────────────────────────────────────────────────────


def preprocess(
    df: pd.DataFrame, factor_cols: list[str], horizon: int = 1
) -> pd.DataFrame:
    """截面去极值（MAD）+ rank 标准化，过滤不可交易行。

    Args:
        df: 原始数据
        factor_cols: 因子列列表
        horizon: 标签周期（天），默认 1
    """
    # 过滤停牌/ST/涨跌停
    mask = (df["is_suspended"] == 0) & (df["is_st"] == 0) & (df["is_limit"] == 0)
    df = df[mask].copy()

    # 截面 rank 标准化
    for col in factor_cols:
        if col in df.columns:
            df[col] = df.groupby("trade_date")[col].transform(
                lambda s: s.fillna(s.median()).rank(pct=True) - 0.5
            )

    # 标签：使用指定周期的 future_return_Nd
    return_col = f"future_return_{horizon}d"
    if return_col not in df.columns:
        logger.warning("缺少 %s 列，回退到 future_return_1d", return_col)
        return_col = "future_return_1d"

    df["label"] = df.groupby("trade_date")[return_col].transform(
        lambda s: s.rank(pct=True) - 0.5
    )
    df["label_horizon"] = horizon

    return df.dropna(subset=["label"])


# ── 滚动因子筛选 ──────────────────────────────────────────────────────────────


def select_factors_rolling(
    train_df: pd.DataFrame,
    all_factors: list[str],
    lookback_months: int = 12,
    ic_ir_threshold: float = 0.05,
) -> tuple[list[str], list[str]]:
    """滚动因子筛选：只用训练窗内最近 N 个月的 IC/ICIR 来选因子。

    IC/ICIR 计算委托给 evaluation/ic_core。

    返回：(good_factors, neg_factors)
    """
    # 只用最近 lookback_months 的数据
    cutoff = train_df["trade_date"].max() - pd.DateOffset(months=lookback_months)
    recent_df = train_df[train_df["trade_date"] >= cutoff].copy()

    if len(recent_df) < 100:
        logger.warning("滚动因子筛选：数据量不足，使用全量因子")
        return all_factors, []

    # 计算每个因子的截面 IC（委托给 evaluation/ic_core）
    ic_results = []
    for factor in all_factors:
        if factor not in recent_df.columns:
            continue

        ic_series = cross_sectional_ic_long(
            recent_df,
            factor_col=factor,
            label_col="label",
            date_col="trade_date",
            min_stocks=10,
        )
        if len(ic_series.dropna()) < 5:
            continue

        ic_mean = float(ic_series.dropna().mean())
        ic_std = float(ic_series.dropna().std())
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0

        ic_results.append(
            {
                "factor": factor,
                "ic_mean": ic_mean,
                "ic_ir": ic_ir,
                "ic_std": ic_std,
                "n_days": len(ic_series.dropna()),
            }
        )

    ic_df = pd.DataFrame(ic_results)

    # 筛选：|ICIR| > threshold
    good_factors = ic_df[ic_df["ic_ir"].abs() > ic_ir_threshold]["factor"].tolist()
    neg_factors = ic_df[ic_df["ic_ir"] < -ic_ir_threshold]["factor"].tolist()

    logger.info(
        "滚动因子筛选：%d → %d 个因子（|ICIR|>%.2f），其中 %d 个负向",
        len(all_factors),
        len(good_factors),
        ic_ir_threshold,
        len(neg_factors),
    )

    return good_factors, neg_factors


# ── 训练模型 ──────────────────────────────────────────────────────────────────


def train_model_fold(
    train_df: pd.DataFrame,
    factor_cols: list[str],
    model_type: str = "ridge",
) -> object:
    """训练单折模型。"""
    X = train_df[factor_cols].fillna(0).values
    y = train_df["label"].values

    if model_type == "ridge":
        from sklearn.linear_model import Ridge

        model = Ridge(alpha=1.0)
    elif model_type == "lightgbm":
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        from sklearn.ensemble import GradientBoostingRegressor

        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )

    model.fit(X, y)
    return model


# ── 计算截面 IC ──────────────────────────────────────────────────────────────


def compute_cross_sectional_ic(
    score_df: pd.DataFrame,
    label_df: pd.DataFrame,
    score_col: str = "ml_score",
) -> pd.Series:
    """按日计算截面 IC，返回 IC 序列。

    委托给 evaluation/ic_core.cross_sectional_ic_long。
    """
    merged = score_df.merge(
        label_df[["trade_date", "instrument", "label"]],
        on=["trade_date", "instrument"],
        how="inner",
    )
    return cross_sectional_ic_long(
        merged,
        factor_col=score_col,
        label_col="label",
        date_col="trade_date",
        min_stocks=10,
    )


# ── 主回测流程 ────────────────────────────────────────────────────────────────


def main():
    args = parse_args()

    # 加载因子列表
    from analysis_v2.ml.v3.common.factor_config import get_all_factors

    all_factors = get_all_factors()
    logger.info("因子数量：%d", len(all_factors))

    # 加载全量数据（需要包含训练窗口）
    train_start = pd.Timestamp(args.start) - pd.DateOffset(
        months=args.train_window_months + args.gap_months
    )
    logger.info("加载数据：%s ~ %s（含训练窗口）", train_start.date(), args.end)
    panel = load_panel(train_start.strftime("%Y-%m-%d"), args.end, all_factors)

    # 生成重训时间点
    test_dates = pd.date_range(args.start, args.end, freq=args.retrain_freq)
    logger.info("重训时间点：%d 个（%s）", len(test_dates), args.retrain_freq)

    # 配置
    config = DailyConfig(
        top_k=args.top_k,
        ema_halflife=args.ema_halflife,
        min_holding_days=args.min_holding_days,
        turnover_cap_daily=args.turnover_cap,
        execution_lag_days=1,
        transaction_cost_bps=10,
    )

    logger.info("标签周期：%d 日", args.label_horizon)

    # 滚动回测
    all_results = []
    all_weights = []
    all_ic_series = []

    for i, test_start in enumerate(test_dates):
        # 计算训练窗口
        train_end = test_start - pd.DateOffset(months=args.gap_months)
        train_start_fold = train_end - pd.DateOffset(months=args.train_window_months)

        # 计算测试窗口（到下一个重训点或结束日期）
        if i + 1 < len(test_dates):
            test_end = test_dates[i + 1] - pd.Timedelta(days=1)
        else:
            test_end = pd.Timestamp(args.end)

        logger.info(
            "\n[Fold %d/%d] 训练：%s ~ %s，Gap：%s ~ %s，测试：%s ~ %s",
            i + 1,
            len(test_dates),
            train_start_fold.date(),
            train_end.date(),
            train_end.date(),
            test_start.date(),
            test_start.date(),
            test_end.date(),
        )

        # 提取训练/测试数据
        train_df = panel[
            (panel["trade_date"] >= train_start_fold)
            & (panel["trade_date"] < train_end)
        ].copy()

        test_df = panel[
            (panel["trade_date"] >= test_start) & (panel["trade_date"] <= test_end)
        ].copy()

        if len(train_df) < 1000 or len(test_df) < 100:
            logger.warning("数据量不足，跳过此折")
            continue

        # 预处理训练数据（使用指定标签周期）
        train_df = preprocess(train_df, all_factors, horizon=args.label_horizon)

        # 滚动因子筛选
        good_factors, neg_factors = select_factors_rolling(
            train_df, all_factors, lookback_months=12
        )

        if len(good_factors) < 10:
            logger.warning("有效因子不足，跳过此折")
            continue

        # 负向因子取反
        for col in neg_factors:
            if col in train_df.columns:
                train_df[col] = -train_df[col]
            if col in test_df.columns:
                test_df[col] = -test_df[col]

        # 训练模型
        logger.info(
            "训练模型：%s，样本数=%d，因子数=%d",
            args.model_type,
            len(train_df),
            len(good_factors),
        )
        t0 = time.time()
        model = train_model_fold(train_df, good_factors, model_type=args.model_type)
        logger.info("训练完成，耗时=%.1fs", time.time() - t0)

        # 预处理测试数据（使用指定标签周期）
        test_df = preprocess(test_df, good_factors, horizon=args.label_horizon)

        # 打分
        score_df = score_cross_section(test_df, good_factors, model)

        # EMA 平滑
        score_df = smooth_signal_ema(
            score_df, halflife=config.ema_halflife, score_col="ml_score"
        )
        smoothed_col = "ml_score_smoothed"

        # 规则过滤
        rule_df = apply_all_rules(test_df)

        # 逐日循环构建组合（使用真实持仓状态）
        from analysis_v2.ml.v3.portfolio.position_manager import (
            PositionManager,
            apply_position_constraints,
        )

        position_manager = PositionManager()
        fold_weights = []

        for date in sorted(score_df["trade_date"].unique()):
            day_score = score_df[score_df["trade_date"] == date].copy()
            day_rule = rule_df[rule_df["trade_date"] == date].copy()

            # 持仓衰减
            current_holdings = set(position_manager.get_current_weights()["instrument"])
            day_score = apply_holding_decay(
                day_score, current_holdings, decay_factor=0.95, score_col=smoothed_col
            )

            # 组合构建
            day_weights = build_long_only_portfolio(
                day_score,
                day_rule,
                top_k=config.top_k,
                max_weight=config.max_position_weight,
                score_col=smoothed_col,
            )

            # 应用持仓约束（最小持有期 + 换手上限）
            constrained_weights = apply_position_constraints(
                target_weights=day_weights,
                position_manager=position_manager,
                min_holding_days=config.min_holding_days,
                turnover_cap=config.turnover_cap_daily,
                trade_date=date,
            )

            # 更新持仓状态
            position_manager.update_positions(date, constrained_weights)

            # 记录执行权重
            exec_weights = constrained_weights.copy()
            exec_weights["trade_date"] = date
            fold_weights.append(exec_weights)

        fold_weights_df = pd.concat(fold_weights, ignore_index=True)
        all_weights.append(fold_weights_df)

        # 计算截面 IC
        ic_series = compute_cross_sectional_ic(
            score_df, test_df, score_col=smoothed_col
        )
        all_ic_series.append(ic_series)

        logger.info(
            "Fold %d 完成：测试日=%d，IC均值=%.4f，IC>0比率=%.1f%%",
            i + 1,
            len(ic_series),
            ic_series.mean(),
            (ic_series > 0).mean() * 100,
        )

        all_results.append(
            {
                "fold": i + 1,
                "train_start": str(train_start_fold.date()),
                "train_end": str(train_end.date()),
                "test_start": str(test_start.date()),
                "test_end": str(test_end.date()),
                "label_horizon": args.label_horizon,
                "n_factors": len(good_factors),
                "n_test_days": len(ic_series),
                "ic_mean": float(ic_series.mean()),
                "ic_std": float(ic_series.std()),
                "ic_ir": float(ic_series.mean() / ic_series.std())
                if ic_series.std() > 0
                else 0,
                "ic_positive_rate": float((ic_series > 0).mean()),
            }
        )

    # 拼接所有权重（处理空fold情况）
    if all_weights:
        weights = pd.concat(all_weights, ignore_index=True)
        logger.info("\n开始回测：权重 shape=%s", weights.shape)
    else:
        logger.warning("无有效fold，跳过回测")
        # 创建空的权重和performance DataFrame
        weights = pd.DataFrame(columns=["trade_date", "instrument", "weight"])
        performance = pd.DataFrame(
            columns=["trade_date", "portfolio_return", "cumulative_return"]
        )
        metrics = {}
        ic_series_all = pd.Series(dtype=float)

        # 保存空结果并退出
        out_dir = Path(OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        summary = {
            "run_id": run_id,
            "config": asdict(config),
            "args": vars(args),
            "folds": all_results,
            "overall_metrics": metrics,
            "ic_stats": {},
            "warning": "无有效fold，所有数据被跳过",
        }

        summary_path = out_dir / f"rolling_summary_{run_id}.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

        print(f"\n{'=' * 80}")
        print("警告：无有效fold，所有数据被跳过")
        print(f"结果已保存：{summary_path}")
        print(f"{'=' * 80}\n")
        return

    # 拼接IC序列
    if all_ic_series:
        ic_series_all = pd.concat(all_ic_series)
    else:
        ic_series_all = pd.Series(dtype=float)

    # 回测
    performance = run_daily_backtest(
        weights=weights,
        market=panel,
        transaction_cost_bps=config.transaction_cost_bps,
        execution_lag_days=config.execution_lag_days,
    )

    # 计算指标（处理空performance情况）
    if len(performance) > 0:
        # 从performance DataFrame中提取net_return列作为Series
        if "net_return" in performance.columns:
            returns_series = performance.set_index("trade_date")["net_return"]
            metrics = compute_all_metrics(returns_series)
        else:
            logger.warning("performance DataFrame缺少net_return列，使用空metrics")
            metrics = {}
    else:
        metrics = {}

    # 保存结果
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存摘要
    summary = {
        "run_id": run_id,
        "config": asdict(config),
        "args": vars(args),
        "folds": all_results,
        "overall_metrics": metrics,
        "ic_stats": {
            "mean": float(ic_series_all.mean()),
            "std": float(ic_series_all.std()),
            "ir": float(ic_series_all.mean() / ic_series_all.std())
            if ic_series_all.std() > 0
            else 0,
            "positive_rate": float((ic_series_all > 0).mean()),
        },
    }

    summary_path = out_dir / f"rolling_summary_{run_id}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)

    # 保存详细结果
    performance.to_csv(out_dir / f"rolling_performance_{run_id}.csv", index=False)
    weights.to_csv(out_dir / f"rolling_weights_{run_id}.csv", index=False)
    ic_series_all.to_csv(out_dir / f"rolling_ic_series_{run_id}.csv")

    # 打印摘要
    print(f"\n{'=' * 80}")
    print(f"滚动回测完成：{len(all_results)} 折")
    print(f"{'=' * 80}")
    print("\n整体指标：")
    print(f"  年化收益：{metrics.get('ann_return', 0) * 100:.2f}%")
    print(f"  Sharpe：{metrics.get('sharpe', 0):.2f}")
    print(f"  最大回撤：{metrics.get('max_drawdown', 0) * 100:.2f}%")
    avg_turnover = (
        performance["turnover"].mean() if "turnover" in performance.columns else 0
    )
    print(f"  日均换手：{avg_turnover * 100:.2f}%")
    print("\nIC 统计：")
    print(f"  均值：{summary['ic_stats']['mean']:.4f}")
    print(f"  标准差：{summary['ic_stats']['std']:.4f}")
    print(f"  ICIR：{summary['ic_stats']['ir']:.2f}")
    print(f"  正比率：{summary['ic_stats']['positive_rate'] * 100:.1f}%")
    print("\n各折 IC：")
    for r in all_results:
        print(
            f"  Fold {r['fold']}: IC={r['ic_mean']:+.4f} (IR={r['ic_ir']:.2f}, "
            f"正比率={r['ic_positive_rate'] * 100:.0f}%, 测试日={r['n_test_days']})"
        )
    print(f"\n结果已保存：{out_dir}")
    print(f"  摘要：{summary_path.name}")
    print(f"  净值：rolling_performance_{run_id}.csv")
    print(f"  权重：rolling_weights_{run_id}.csv")
    print(f"  IC序列：rolling_ic_series_{run_id}.csv")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
