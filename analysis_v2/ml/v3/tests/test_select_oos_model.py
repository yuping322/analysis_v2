"""Unit tests for select_oos_model function."""
from __future__ import annotations

import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from analysis_v2.ml.v3.pipelines.run_backtest_daily import select_oos_model


def test_select_oos_model_rejects_future_models():
    """验证 select_oos_model 正确拒绝 train_end >= backtest_start 的模型。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = Path(tmpdir) / "models"
        model_dir.mkdir()
        
        # 创建一个 train_end 在未来的模型
        future_train_end = "2025-06-30"
        backtest_start = "2025-01-01"
        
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
        }
        
        model_path = model_dir / f"model_ridge_{future_train_end.replace('-', '')}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump(model_data, f)
        
        json_path = model_path.with_suffix(".json")
        with open(json_path, "w") as f:
            json.dump({
                "model_type": "ridge",
                "train_end": future_train_end,
                "train_start": "2024-01-01",
            }, f)
        
        # 尝试选择 OOS 模型，应该抛出异常
        with pytest.raises(FileNotFoundError) as exc_info:
            select_oos_model(model_dir, backtest_start)
        
        error_msg = str(exc_info.value)
        assert "无满足 OOS 条件的模型" in error_msg
        assert backtest_start in error_msg
        
        print(f"✓ 测试通过：select_oos_model 正确拒绝了未来模型")


def test_select_oos_model_returns_latest_valid():
    """验证 select_oos_model 返回满足 OOS 条件的最新模型。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        model_dir = Path(tmpdir) / "models"
        model_dir.mkdir()
        
        backtest_start = "2025-01-01"
        train_ends = ["2024-06-30", "2024-09-30", "2024-12-31"]
        
        for train_end in train_ends:
            fake_model = Ridge()
            fake_model.coef_ = np.array([1.0, 2.0, 3.0])
            fake_model.intercept_ = 0.0
            
            model_data = {"model": fake_model, "train_end": train_end}
            model_path = model_dir / f"model_ridge_{train_end.replace('-', '')}.pkl"
            
            with open(model_path, "wb") as f:
                pickle.dump(model_data, f)
            
            json_path = model_path.with_suffix(".json")
            with open(json_path, "w") as f:
                json.dump({"train_end": train_end}, f)
        
        selected_model = select_oos_model(model_dir, backtest_start)
        
        expected_model_name = "model_ridge_20241231.pkl"
        assert selected_model.name == expected_model_name
        
        print(f"✓ 测试通过：select_oos_model 正确返回了最新的 OOS 模型")
