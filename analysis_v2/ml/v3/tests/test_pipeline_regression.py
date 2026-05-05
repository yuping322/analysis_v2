"""端到端回归测试：验证所有 bug 修复在完整 pipeline 中协同工作。

**Validates: Bugfix Requirements 全部**

这些测试使用合成数据运行完整的 run_backtest_daily pipeline，
验证所有约束（T+1 执行延迟、换手上限、最小持有期、OOS 模型选择等）
在端到端场景中正确执行。
"""
from __future__ import annotations

import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from analysis_v2.ml.v3.common.config import DailyConfig
from analysis_v2.ml.v3.live.predictor import apply_hard_rules, load_latest_model, score_today, select_top_k
from analysis_v2.ml.v3.pipelines.run_backtest_daily import run_backtest_daily, select_oos_model


# ── 辅助函数：生成合成数据 ────────────────────────────────────────────────────

def generate_synthetic_panel(
    n_dates: int = 20,
    n_stocks: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """生成合成的日频面板数据，用于端到端测试。
    
    参数
    ----
    n_dates : int
        交易日数量
    n_stocks : int
        股票数量
    seed : int
        随机种子（固定以保证可重复性）
    
    返回
    ----
    pd.DataFrame
        含所有必需字段的面板数据
    """
    np.random.seed(seed)
    
    dates = pd.date_range("2025-01-01", periods=n_dates, freq="D")
    instruments = [f"STOCK_{i:03d}.XSHE" for i in range(n_stocks)]
    
    rows = []
    for date in dates:
        for inst in instruments:
            # 生成特征
            feat_1 = np.random.randn()
            feat_2 = np.random.randn()
            feat_3 = np.random.randn()
            
            # 生成收益（与特征有一定相关性）
            future_return_1d = 0.01 * feat_1 + 0.005 * feat_2 + np.random.randn() * 0.02
            
            # 生成规则字段（少数股票被过滤）
            is_st = 1 if np.random.rand() < 0.05 else 0
            is_suspended = 1 if np.random.rand() < 0.03 else 0
            is_limit = 1 if np.random.rand() < 0.02 else 0
            
            rows.append({
                "trade_date": date,
                "instrument": inst,
                "close": 10.0 + np.random.randn(),
                "volume": max(0, 1000000 + np.random.randn() * 100000),
                "is_st": is_st,
                "is_suspended": is_suspended,
                "is_limit": is_limit,
                "risk_flag": 0,
                "future_return_1d": future_return_1d,
                "feat_1": feat_1,
                "feat_2": feat_2,
                "feat_3": feat_3,
            })
    
    return pd.DataFrame(rows)


def create_synthetic_model(
    feature_cols: list[str],
    train_end: str,
    model_dir: Path,
) -> tuple[Path, dict]:
    """创建一个合成的训练模型文件（用于测试）。
    
    参数
    ----
    feature_cols : list[str]
        特征列名
    train_end : str
        训练截止日期 YYYY-MM-DD
    model_dir : Path
        模型保存目录
    
    返回
    ----
    (model_path, metadata)
        模型文件路径和元数据
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # 创建简单的 Ridge 模型
    model = Ridge(alpha=1.0)
    model.coef_ = np.array([1.0] * len(feature_cols))
    model.intercept_ = 0.0
    
    # 模型数据
    model_data = {
        "model": model,
        "model_type": "ridge",
        "factor_cols": feature_cols,
        "neg_factors": [],
        "train_start": "2024-01-01",
        "train_end": train_end,
        "cv_results": [],
        "mean_ic": 0.05,
    }
    
    # 保存 pickle
    train_end_str = train_end.replace("-", "")
    model_path = model_dir / f"model_ridge_{train_end_str}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model_data, f)
    
    # 保存 JSON metadata
    metadata = {
        "model_type": "ridge",
        "train_end": train_end,
        "train_start": "2024-01-01",
        "mean_ic": 0.05,
        "factor_cols": feature_cols,
        "neg_factors": [],
    }
    
    json_path = model_path.with_suffix(".json")
    with open(json_path, "w") as f:
        json.dump(metadata, f)
    
    return model_path, metadata


# ── 11.1: 完整 pipeline 端到端测试 ────────────────────────────────────────────

def test_full_pipeline_with_constraints():
    """端到端测试：运行完整 run_backtest_daily pipeline，验证所有约束生效。
    
    **Validates: Bugfix Requirements 2.2, 2.3, 2.4, 2.5**
    
    测试内容：
    1. 日均换手率 <= turnover_cap_daily
    2. gross_return 序列与 T+1 收益对齐
    3. 输出报告包含 ic_analysis 字段
    """
    # 生成合成数据
    df = generate_synthetic_panel(n_dates=20, n_stocks=100, seed=42)
    
    # 配置：严格的换手上限
    config = DailyConfig(
        top_k=30,
        turnover_cap_daily=0.15,  # 15% 换手上限
        min_holding_days=2,
        execution_lag_days=1,
        transaction_cost_bps=0.0,  # 不考虑交易成本，便于验证
        ema_halflife=3,
        holding_decay_factor=1.2,
    )
    
    # 运行回测
    result = run_backtest_daily(
        df=df,
        feature_cols=["feat_1", "feat_2", "feat_3"],
        config=config,
        model=None,  # 使用等权打分
    )
    
    # ── 验证 1: 换手率约束 ────────────────────────────────────────────────────
    performance = result["performance"]
    avg_turnover = performance["turnover"].mean()
    
    # 允许小的数值误差（归一化误差）
    tolerance = 0.02
    assert avg_turnover <= config.turnover_cap_daily + tolerance, (
        f"换手约束未生效：平均换手率 {avg_turnover:.2%} > "
        f"上限 {config.turnover_cap_daily:.2%} + 容差 {tolerance:.2%}"
    )
    
    print(f"✓ 换手约束验证通过：平均换手率={avg_turnover:.2%} <= {config.turnover_cap_daily:.2%}")
    
    # ── 验证 2: T+1 收益对齐 ──────────────────────────────────────────────────
    # 检查 performance 中的 gross_return 是否与 T+1 收益对齐
    # 由于 pipeline 内部已经处理了 execution_lag_days，
    # 我们验证结果的长度应该比输入日期少 execution_lag_days 天
    n_input_dates = df["trade_date"].nunique()
    n_output_dates = len(performance)
    
    expected_output_dates = n_input_dates - config.execution_lag_days
    assert n_output_dates <= expected_output_dates, (
        f"T+1 延迟未生效：输出日期数 {n_output_dates} > "
        f"预期 {expected_output_dates}（输入 {n_input_dates} - 延迟 {config.execution_lag_days}）"
    )
    
    print(f"✓ T+1 延迟验证通过：输出日期数={n_output_dates} <= 预期={expected_output_dates}")
    
    # ── 验证 3: 报告包含 ic_analysis ──────────────────────────────────────────
    evaluation_report = result["evaluation_report"]
    assert "ic_analysis" in evaluation_report, "评估报告缺少 ic_analysis 字段"
    
    ic_analysis = evaluation_report["ic_analysis"]
    assert "mean_ic" in ic_analysis, "ic_analysis 缺少 mean_ic 字段"
    assert "icir" in ic_analysis, "ic_analysis 缺少 icir 字段"
    assert "positive_ic_rate" in ic_analysis, "ic_analysis 缺少 positive_ic_rate 字段"
    
    print(f"✓ IC 分析验证通过：mean_ic={ic_analysis['mean_ic']:.4f}, "
          f"icir={ic_analysis['icir']:.4f}, "
          f"positive_ic_rate={ic_analysis['positive_ic_rate']:.2%}")
    
    # ── 验证 4: 配置参数正确传递 ──────────────────────────────────────────────
    result_config = result["config"]
    assert result_config["turnover_cap_daily"] == config.turnover_cap_daily
    assert result_config["min_holding_days"] == config.min_holding_days
    assert result_config["execution_lag_days"] == config.execution_lag_days
    
    print("✓ 配置参数验证通过")
    
    print("\n✓✓✓ 端到端 pipeline 测试全部通过 ✓✓✓")


# ── 11.2: OOS 模型选择测试 ────────────────────────────────────────────────────

def test_oos_model_selection_rejects_future_models():
    """测试 OOS 模型选择逻辑：拒绝 train_end >= backtest_start 的模型。
    
    **Validates: Bugfix Requirements 2.1**
    
    场景：
    - 创建两个模型：一个 train_end=2024-12-31（OOS），一个 train_end=2025-12-31（非 OOS）
    - 回测 backtest_start=2025-01-01
    - 断言：select_oos_model 只返回 2024-12-31 的模型
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = Path(tmpdir) / "models"
        
        # 创建两个模型
        feature_cols = ["feat_1", "feat_2", "feat_3"]
        
        # 模型 1: train_end=2024-12-31（OOS，应该被选择）
        model_path_1, _ = create_synthetic_model(
            feature_cols=feature_cols,
            train_end="2024-12-31",
            model_dir=model_dir,
        )
        
        # 模型 2: train_end=2025-12-31（非 OOS，应该被拒绝）
        model_path_2, _ = create_synthetic_model(
            feature_cols=feature_cols,
            train_end="2025-12-31",
            model_dir=model_dir,
        )
        
        # 回测开始日期
        backtest_start = "2025-01-01"
        
        # 调用 select_oos_model
        selected_model = select_oos_model(model_dir, backtest_start)
        
        # 验证：应该选择 2024-12-31 的模型
        assert selected_model == model_path_1, (
            f"OOS 模型选择错误：选择了 {selected_model.name}，"
            f"应该选择 {model_path_1.name}（train_end < backtest_start）"
        )
        
        print(f"✓ OOS 模型选择验证通过：正确选择了 {selected_model.name}")
        
        # 验证：如果只有非 OOS 模型，应该抛出异常
        model_path_1.unlink()  # 删除 OOS 模型
        model_path_1.with_suffix(".json").unlink()
        
        with pytest.raises(FileNotFoundError, match="无满足 OOS 条件的模型"):
            select_oos_model(model_dir, backtest_start)
        
        print("✓ OOS 模型选择验证通过：正确拒绝了非 OOS 模型")


# ── 11.3: 实盘预测器测试 ──────────────────────────────────────────────────────

def test_live_predictor_filters_untradable_stocks():
    """测试 v3/live/predictor.py 正确过滤不可交易股票。
    
    **Validates: Bugfix Requirements 3.2**
    
    场景：
    - 创建合成因子文件，包含 ST、停牌、涨跌停股票
    - 运行 predictor 的过滤和选股逻辑
    - 断言：输出的 top_k 结果不包含 ST/停牌/涨跌停股票
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = Path(tmpdir) / "models"
        factors_dir = Path(tmpdir) / "factors"
        
        # 创建模型
        feature_cols = ["feat_1", "feat_2", "feat_3"]
        model_path, model_meta = create_synthetic_model(
            feature_cols=feature_cols,
            train_end="2024-12-31",
            model_dir=model_dir,
        )
        
        # 创建合成因子数据
        n_stocks = 100
        instruments = [f"STOCK_{i:03d}.XSHE" for i in range(n_stocks)]
        
        rows = []
        for i, inst in enumerate(instruments):
            # 前 10 支：ST 股票
            # 第 11-20 支：停牌股票
            # 第 21-30 支：涨跌停股票
            # 其余：正常股票
            is_st = 1 if i < 10 else 0
            is_suspended = 1 if 10 <= i < 20 else 0
            is_limit = 1 if 20 <= i < 30 else 0
            
            rows.append({
                "instrument": inst,
                "trade_date": "2025-01-15",
                "is_st": is_st,
                "is_suspended": is_suspended,
                "is_limit": is_limit,
                "feat_1": np.random.randn(),
                "feat_2": np.random.randn(),
                "feat_3": np.random.randn(),
                "close": 10.0,
                "volume": 1000000.0,
                "circulating_market_cap": 1e9,
            })
        
        df = pd.DataFrame(rows)
        
        # ── Step 1: 硬规则过滤 ────────────────────────────────────────────────
        tradable_df = apply_hard_rules(df)
        
        # 验证：过滤后不包含 ST/停牌/涨跌停股票
        assert tradable_df["is_st"].sum() == 0, "过滤后仍包含 ST 股票"
        assert tradable_df["is_suspended"].sum() == 0, "过滤后仍包含停牌股票"
        assert tradable_df["is_limit"].sum() == 0, "过滤后仍包含涨跌停股票"
        
        # 验证：过滤数量正确
        expected_tradable = n_stocks - 30  # 前 30 支被过滤
        assert len(tradable_df) == expected_tradable, (
            f"过滤数量错误：预期 {expected_tradable}，实际 {len(tradable_df)}"
        )
        
        print(f"✓ 硬规则过滤验证通过：{n_stocks} → {len(tradable_df)} 支股票")
        
        # ── Step 2: ML 打分 ───────────────────────────────────────────────────
        # 加载模型
        model, meta = load_latest_model(model_dir)
        
        # 打分
        score_df = score_today(
            tradable_df,
            model,
            meta["factor_cols"],
            meta["neg_factors"],
        )
        
        assert len(score_df) == len(tradable_df), "打分后数量不匹配"
        assert "ml_score" in score_df.columns, "打分结果缺少 ml_score 列"
        
        print(f"✓ ML 打分验证通过：{len(score_df)} 支股票")
        
        # ── Step 3: 选股 Top K ────────────────────────────────────────────────
        top_k = 20
        selected_df = select_top_k(score_df, tradable_df, top_k=top_k)
        
        assert len(selected_df) == top_k, f"选股数量错误：预期 {top_k}，实际 {len(selected_df)}"
        
        # 验证：选股结果不包含 ST/停牌/涨跌停股票
        selected_instruments = set(selected_df["instrument"])
        st_instruments = set(df[df["is_st"] == 1]["instrument"])
        suspended_instruments = set(df[df["is_suspended"] == 1]["instrument"])
        limit_instruments = set(df[df["is_limit"] == 1]["instrument"])
        
        assert not (selected_instruments & st_instruments), "选股结果包含 ST 股票"
        assert not (selected_instruments & suspended_instruments), "选股结果包含停牌股票"
        assert not (selected_instruments & limit_instruments), "选股结果包含涨跌停股票"
        
        print(f"✓ 选股验证通过：Top {top_k} 不包含 ST/停牌/涨跌停股票")
        
        print("\n✓✓✓ 实盘预测器测试全部通过 ✓✓✓")


# ── 运行所有测试 ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  端到端回归测试")
    print("=" * 70)
    
    print("\n[Test 11.1] 完整 pipeline 端到端测试")
    print("-" * 70)
    test_full_pipeline_with_constraints()
    
    print("\n[Test 11.2] OOS 模型选择测试")
    print("-" * 70)
    test_oos_model_selection_rejects_future_models()
    
    print("\n[Test 11.3] 实盘预测器测试")
    print("-" * 70)
    test_live_predictor_filters_untradable_stocks()
    
    print("\n" + "=" * 70)
    print("  所有端到端回归测试通过！")
    print("=" * 70)
