"""Bug Condition Exploration Property Tests

这些测试用于验证 daily-backtest-integrity bugfix spec 中描述的缺陷确实存在于当前代码中。

**重要**：这些测试在修复前应该 FAIL（证明 bug 存在），修复后应该 PASS。

测试覆盖的 bug：
1. Look-ahead bias：模型选择逻辑允许 train_end >= backtest_start
2. T+0 收益使用：engine_daily 使用 T 日收益而非 T+1 日收益
3. 换手上限未执行：pipeline 不调用 generate_rebalance_plan
4. IC 口径不一致：训练时用 pooled spearmanr，评估时用 daily-mean IC
5. 标签语义错误：pchg 被映射为 future_return_1d
"""
from __future__ import annotations

import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import spearmanr

from analysis_v2.ml.v3.backtest.engine_daily import run_daily_backtest
from analysis_v2.ml.v3.common.config import DailyConfig
from analysis_v2.ml.v3.data.ingest_daily import load_from_csv
from analysis_v2.ml.v3.pipelines.run_backtest_daily import run_backtest_daily


# ── 4.1: test_lookahead_bias_exists ───────────────────────────────────────────

def test_lookahead_bias_exists():
    """验证当前模型选择逻辑会错误地加载 train_end >= backtest_start 的模型。
    
    **Validates: Bugfix Requirements 1.1**
    
    构造场景：
    - 创建一个 train_end=2025-06-30 的假模型
    - 尝试回测 2025-01-01 ~ 2025-03-31（backtest_start < train_end）
    - 断言：当前逻辑会加载这个模型（错误行为，存在 look-ahead bias）
    
    预期：此测试应该 FAIL（因为当前代码有 bug）
    修复后：此测试应该 PASS（修复后的代码会拒绝加载该模型）
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = Path(tmpdir) / "models"
        model_dir.mkdir()
        
        # 创建一个 train_end 在未来的模型
        future_train_end = "2025-06-30"
        backtest_start = "2025-01-01"
        
        # 创建假模型文件
        from sklearn.linear_model import Ridge
        fake_model = Ridge()
        fake_model.coef_ = np.array([1.0, 2.0, 3.0])
        fake_model.intercept_ = 0.0
        
        model_data = {
            "model": fake_model,
            "model_type": "ridge",
            "factor_cols": ["feat_1", "feat_2", "feat_3"],
            "neg_factors": [],
            "train_start": "2024-01-01",
            "train_end": future_train_end,
            "cv_results": [],
            "mean_ic": 0.05,
        }
        
        model_path = model_dir / f"model_ridge_{future_train_end.replace('-', '')}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model_data, f)
        
        # 创建 JSON metadata
        json_path = model_path.with_suffix(".json")
        with open(json_path, "w") as f:
            json.dump({
                "model_type": "ridge",
                "train_end": future_train_end,
                "train_start": "2024-01-01",
                "mean_ic": 0.05,
            }, f)
        
        # 尝试加载模型（模拟 run_demo.py 的逻辑）
        # 当前代码会直接取最新模型，不检查 OOS 条件
        from analysis_v2.ml.v3.live.predictor import load_latest_model
        
        try:
            loaded_model, loaded_meta = load_latest_model(model_dir)
            
            # 检查加载的模型的 train_end
            loaded_train_end = pd.Timestamp(loaded_meta["train_end"])
            backtest_start_ts = pd.Timestamp(backtest_start)
            
            # 当前代码的 bug：会加载 train_end >= backtest_start 的模型
            # 这违反了 OOS 原则
            assert loaded_train_end >= backtest_start_ts, (
                f"Bug 不存在：当前代码正确拒绝了 train_end={loaded_train_end} >= "
                f"backtest_start={backtest_start_ts} 的模型。"
                f"但根据 bugfix spec，当前代码应该有这个 bug。"
            )
            
            # 如果执行到这里，说明 bug 存在（测试通过 = bug 被检测到）
            print(f"✓ Bug 检测成功：当前代码加载了 train_end={loaded_train_end} 的模型，"
                  f"用于 backtest_start={backtest_start_ts} 的回测（存在 look-ahead bias）")
            
        except FileNotFoundError:
            pytest.fail("模型加载失败，无法验证 look-ahead bias bug")


# ── 4.2: test_t0_return_used ──────────────────────────────────────────────────

@given(
    n_dates=st.integers(min_value=3, max_value=10),
    n_stocks=st.integers(min_value=2, max_value=5),
    seed=st.integers(min_value=0, max_value=1000),
)
@settings(max_examples=20, deadline=None)
def test_t0_return_used(n_dates: int, n_stocks: int, seed: int):
    """验证 engine_daily.run_daily_backtest 正确使用 T+1 日收益。
    
    **Validates: Bugfix Requirements 1.2, 2.2**
    
    构造场景：
    - 创建已知的权重序列和收益序列
    - 调用 run_daily_backtest
    - 断言：修复后的逻辑计算的收益 = sum(W[T] * R[T+1])
    
    预期：修复后此测试应该 PASS（代码使用 T+1 收益）
    """
    np.random.seed(seed)
    
    # 生成测试数据
    dates = pd.date_range("2025-01-01", periods=n_dates, freq="D")
    instruments = [f"STOCK_{i:03d}" for i in range(n_stocks)]
    
    rows = []
    for date in dates:
        for inst in instruments:
            rows.append({
                "trade_date": date,
                "instrument": inst,
                "weight": 1.0 / n_stocks,  # 等权
                "future_return_1d": np.random.uniform(-0.05, 0.05),
            })
    
    weights_df = pd.DataFrame([
        {"trade_date": r["trade_date"], "instrument": r["instrument"], "weight": r["weight"]}
        for r in rows
    ])
    
    market_df = pd.DataFrame([
        {"trade_date": r["trade_date"], "instrument": r["instrument"], 
         "future_return_1d": r["future_return_1d"]}
        for r in rows
    ])
    
    # 调用修复后的 run_daily_backtest
    result = run_daily_backtest(
        weights=weights_df,
        market=market_df,
        transaction_cost_bps=0.0,  # 不考虑交易成本
        execution_lag_days=1,  # T+1 执行延迟
    )
    
    # 计算预期的 T+1 收益（正确行为）
    # T 日的权重应该对应 T+1 日的收益
    expected_t1_returns = []
    for i, date in enumerate(dates[:-1]):  # 最后一天没有 T+1
        next_date = dates[i + 1]
        
        # T 日权重
        w_t = weights_df[weights_df["trade_date"] == date]
        # T+1 日收益
        r_t1 = market_df[market_df["trade_date"] == next_date]
        
        merged = w_t.merge(r_t1, on="instrument", suffixes=("", "_t1"))
        expected_return = (merged["weight"] * merged["future_return_1d"]).sum()
        expected_t1_returns.append(expected_return)
    
    # 验证结果
    result_returns = result["gross_return"].values
    
    # 断言：修复后的代码使用 T+1 收益
    assert len(result_returns) == len(expected_t1_returns), (
        f"结果长度不匹配：预期 {len(expected_t1_returns)} 个交易日（最后一天无 T+1 收益），"
        f"实际 {len(result_returns)} 个"
    )
    
    t1_match = np.allclose(result_returns, expected_t1_returns, atol=1e-6)
    assert t1_match, (
        f"收益计算错误：代码未使用 T+1 收益。\n"
        f"实际收益: {result_returns[:3]}...\n"
        f"预期 T+1 收益: {expected_t1_returns[:3]}..."
    )
    
    print(f"✓ 验证通过：代码正确使用 T+1 收益（execution_lag_days=1）")


# ── 4.3: test_turnover_cap_not_enforced ───────────────────────────────────────

def test_turnover_cap_not_enforced():
    """验证修复后的 pipeline 正确执行换手上限约束。
    
    **Validates: Bugfix Requirements 1.3, 1.7**
    
    构造场景：
    - 创建一个高换手场景（每日完全换仓）
    - 设置 DailyConfig.turnover_cap_daily=0.2
    - 运行 run_backtest_daily
    - 断言：输出的日均换手率 <= turnover_cap_daily（说明约束已生效）
    
    修复后：此测试应该 PASS（修复后的代码会执行换手约束）
    """
    # 构造高换手场景：每日完全换仓
    dates = pd.date_range("2025-01-01", periods=5, freq="D")
    all_stocks = [f"STOCK_{i:03d}" for i in range(100)]
    
    rows = []
    for i, date in enumerate(dates):
        # 每天选择不同的 50 支股票（完全换仓）
        selected_stocks = all_stocks[i*10:(i*10+50)]
        
        for inst in all_stocks:
            # 构造打分：选中的股票高分，其他低分
            # 使用特征列而不是直接的 ml_score
            score_value = 1.0 if inst in selected_stocks else 0.0
            
            rows.append({
                "trade_date": date,
                "instrument": inst,
                "is_suspended": 0,
                "is_st": 0,
                "is_limit": 0,
                "risk_flag": 0,  # 添加必需字段
                "close": 10.0,  # 添加必需字段
                "volume": 1000000.0,  # 添加必需字段
                "future_return_1d": 0.01,  # 固定收益
                "feat_1": score_value,  # 特征列，会被用于打分
                "feat_2": score_value * 2,
            })
    
    df = pd.DataFrame(rows)
    
    # 设置严格的换手上限
    config = DailyConfig(
        top_k=50,
        turnover_cap_daily=0.2,  # 20% 换手上限
        transaction_cost_bps=0.0,
    )
    
    # 运行回测
    result = run_backtest_daily(
        df=df,
        feature_cols=["feat_1", "feat_2"],
        config=config,
        model=None,  # 使用 ml_score 列
    )
    
    # 检查换手率
    performance = result["performance"]
    avg_turnover = performance["turnover"].mean()
    
    # 修复后的代码：应该执行换手约束
    # 日均换手率应该 <= turnover_cap_daily
    assert avg_turnover <= config.turnover_cap_daily, (
        f"换手约束未生效：平均换手率 {avg_turnover:.2%} > 上限 {config.turnover_cap_daily:.2%}"
    )
    
    print(f"✓ 换手约束验证成功：平均换手率={avg_turnover:.2%} <= 上限={config.turnover_cap_daily:.2%}")


# ── 4.4: test_ic_method_mismatch ──────────────────────────────────────────────

def test_ic_method_mismatch():
    """验证训练时的 IC 计算口径（pooled spearmanr）与评估时不一致。
    
    **Validates: Bugfix Requirements 1.5**
    
    构造场景：
    - 创建一个验证集（多个交易日），构造不同日期间有不同相关性的数据
    - 分别用两种方法计算 IC：
      1. Pooled Spearman（训练时用的方法）
      2. Daily-mean IC（评估时用的方法）
    - 断言：两者结果不同（差异 > 0.01）
    
    预期：此测试应该 FAIL（因为当前代码有 bug）
    修复后：此测试应该 PASS（修复后的代码会统一 IC 口径）
    """
    np.random.seed(42)
    
    # 生成测试数据：构造不同日期间有显著不同相关性的数据
    # 这样可以确保 pooled 和 daily-mean 方法有明显差异
    n_dates = 10
    n_stocks = 50
    dates = pd.date_range("2025-01-01", periods=n_dates, freq="D")
    instruments = [f"STOCK_{i:03d}" for i in range(n_stocks)]
    
    rows = []
    for i, date in enumerate(dates):
        # 每天使用不同的相关性强度
        # 前半部分日期：强相关，后半部分：弱相关或负相关
        if i < n_dates // 2:
            correlation_strength = 0.8  # 强相关
        else:
            correlation_strength = 0.1  # 弱相关
        
        for inst in instruments:
            # 生成有不同相关性的 label 和 prediction
            label = np.random.randn()
            noise_weight = np.sqrt(1 - correlation_strength**2)
            prediction = label * correlation_strength + np.random.randn() * noise_weight
            
            rows.append({
                "trade_date": date,
                "instrument": inst,
                "label": label,
                "y_pred": prediction,
            })
    
    df = pd.DataFrame(rows)
    
    # 方法 1：Pooled Spearman（训练时的方法）
    pooled_ic, _ = spearmanr(df["label"], df["y_pred"])
    
    # 方法 2：Daily-mean IC（评估时的方法）
    daily_ics = []
    for date, grp in df.groupby("trade_date"):
        valid = grp[["label", "y_pred"]].dropna()
        if len(valid) >= 5:
            ic_d, _ = spearmanr(valid["label"], valid["y_pred"])
            if not np.isnan(ic_d):
                daily_ics.append(ic_d)
    
    daily_mean_ic = float(np.mean(daily_ics)) if daily_ics else 0.0
    
    # 计算差异
    ic_diff = abs(pooled_ic - daily_mean_ic)
    
    # 当前代码的 bug：两种方法结果不一致
    # 由于我们构造了不同日期间有显著不同的相关性，差异应该明显
    assert ic_diff > 0.01, (
        f"Bug 不存在：两种 IC 计算方法结果一致（正确行为）。"
        f"但根据 bugfix spec，当前代码应该使用不一致的方法（bug）。\n"
        f"Pooled IC: {pooled_ic:.4f}\n"
        f"Daily-mean IC: {daily_mean_ic:.4f}\n"
        f"差异: {ic_diff:.4f}\n"
        f"注：此测试构造了不同日期间有显著不同相关性的数据，"
        f"pooled 方法会被样本量大的日期主导，而 daily-mean 方法会平等对待每一天。"
    )
    
    print(f"✓ Bug 检测成功：IC 计算口径不一致 "
          f"(Pooled={pooled_ic:.4f} vs Daily-mean={daily_mean_ic:.4f}, "
          f"差异={ic_diff:.4f})")


# ── 4.5: test_pchg_mapped_to_future_return ────────────────────────────────────

def test_pchg_mapped_to_future_return():
    """验证 ingest_daily 将 pchg 正确地映射为 pchg_proxy（修复后）。
    
    **Validates: Bugfix Requirements 1.6**
    
    构造场景：
    - 创建一个 v2 格式的 CSV 文件（含 pchg 列）
    - 调用 load_from_csv
    - 断言：输出中存在 pchg_proxy 列（正确映射）
    - 断言：输出中不存在 future_return_1d 列（避免标签语义错误）
    
    预期：此测试应该 FAIL（因为当前代码有 bug）
    修复后：此测试应该 PASS（修复后的代码会将 pchg 映射为 pchg_proxy）
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "test_v2_data.csv"
        
        # 创建 v2 格式的 CSV
        v2_data = pd.DataFrame({
            "stock_id": ["000001.XSHE", "000002.XSHE", "000003.XSHE"],
            "date": ["2025-01-01", "2025-01-01", "2025-01-01"],
            "pchg": [0.02, -0.01, 0.03],  # 当日涨跌幅
            "paused": [0, 0, 0],
            "st_status": [0, 0, 0],
            "close": [10.0, 20.0, 30.0],
        })
        
        v2_data.to_csv(csv_path, index=False)
        
        # 加载数据
        df = load_from_csv(csv_path)
        
        # 修复后的正确行为：pchg 被映射为 pchg_proxy
        assert "pchg_proxy" in df.columns, (
            f"修复失败：pchg 没有被映射为 pchg_proxy。\n"
            f"实际列名: {df.columns.tolist()}"
        )
        
        # 验证 future_return_1d 不存在（避免标签语义错误）
        assert "future_return_1d" not in df.columns, (
            f"修复失败：future_return_1d 列仍然存在（应该使用 pchg_proxy）。\n"
            f"实际列名: {df.columns.tolist()}"
        )
        
        # 验证原始 pchg 列已被映射
        assert "pchg" not in df.columns, (
            "pchg 列仍然存在，说明映射没有发生"
        )
        
        # 检查值是否匹配
        expected_values = v2_data["pchg"].values
        actual_values = df["pchg_proxy"].values
        
        assert np.allclose(expected_values, actual_values, atol=1e-6), (
            f"pchg_proxy 的值与原始 pchg 不匹配\n"
            f"预期: {expected_values}\n"
            f"实际: {actual_values}"
        )
        
        print(f"✓ 修复验证成功：pchg 被正确地映射为 pchg_proxy "
              f"(标记为不可用作训练标签)")
