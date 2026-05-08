"""
测试 v3/live/predictor.py 中的 load_latest_model 函数

验证：
1. 能够正确扫描 model_*.pkl 文件
2. 能够读取对应的 .json sidecar 文件获取 train_end
3. 返回 train_end 最新的模型
4. 返回模型对象和元数据
5. 实盘模式：直接取最新，无 OOS 约束
"""
from __future__ import annotations

import json
import pickle
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from analysis_v2.ml.v3.live.predictor import load_latest_model


class TestLoadLatestModel:
    """测试 load_latest_model 函数"""

    def test_load_latest_model_basic(self, tmp_path):
        """测试基本功能：加载最新模型"""
        # 创建测试模型目录
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        # 创建多个模型文件（不同 train_end）
        models_data = [
            ("2024-06-30", 0.05),
            ("2024-12-31", 0.06),
            ("2025-06-30", 0.07),  # 最新
        ]

        for train_end, ic in models_data:
            # 创建模型对象
            model = Ridge(alpha=1.0)
            model.coef_ = np.array([1.0, 2.0, 3.0])
            model.intercept_ = 0.5

            # 保存模型
            pkl_path = model_dir / f"model_ridge_{train_end.replace('-', '')}.pkl"
            with open(pkl_path, "wb") as f:
                pickle.dump({"model": model}, f)

            # 保存元数据
            json_path = pkl_path.with_suffix(".json")
            metadata = {
                "model_type": "ridge",
                "train_end": train_end,
                "mean_ic": ic,
                "factor_cols": ["f1", "f2", "f3"],
                "neg_factors": ["f3"],
            }
            with open(json_path, "w") as f:
                json.dump(metadata, f)

        # 测试：加载最新模型
        model, meta = load_latest_model(model_dir)

        # 验证：返回的是 train_end 最新的模型
        assert meta["train_end"] == "2025-06-30"
        assert meta["mean_ic"] == 0.07
        assert isinstance(model, Ridge)
        assert len(meta["factor_cols"]) == 3

    def test_load_latest_model_no_oos_constraint(self, tmp_path):
        """测试实盘模式：无 OOS 约束，直接取最新"""
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        # 创建一个"未来"模型（train_end 在当前日期之后）
        future_date = "2026-12-31"
        model = Ridge(alpha=1.0)
        model.coef_ = np.array([1.0])
        model.intercept_ = 0.0

        pkl_path = model_dir / f"model_ridge_{future_date.replace('-', '')}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump({"model": model}, f)

        json_path = pkl_path.with_suffix(".json")
        metadata = {
            "model_type": "ridge",
            "train_end": future_date,
            "mean_ic": 0.08,
            "factor_cols": ["f1"],
            "neg_factors": [],
        }
        with open(json_path, "w") as f:
            json.dump(metadata, f)

        # 测试：实盘模式应该能加载"未来"模型
        model_loaded, meta = load_latest_model(model_dir)

        # 验证：成功加载未来模型（无 OOS 约束）
        assert meta["train_end"] == future_date
        assert isinstance(model_loaded, Ridge)

    def test_load_latest_model_no_models(self, tmp_path):
        """测试错误处理：模型目录为空"""
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        # 测试：应该抛出 FileNotFoundError
        with pytest.raises(FileNotFoundError, match="未找到模型文件"):
            load_latest_model(model_dir)

    def test_load_latest_model_no_json(self, tmp_path):
        """测试错误处理：缺少 .json sidecar 文件"""
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        # 创建模型文件但不创建 .json
        model = Ridge(alpha=1.0)
        pkl_path = model_dir / "model_ridge_20250630.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump({"model": model}, f)

        # 测试：应该抛出 FileNotFoundError
        with pytest.raises(FileNotFoundError, match="未找到有效的模型元数据文件"):
            load_latest_model(model_dir)

    def test_load_latest_model_returns_both(self, tmp_path):
        """测试返回值：同时返回模型对象和元数据"""
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        # 创建模型
        model = Ridge(alpha=1.0)
        model.coef_ = np.array([1.0, 2.0])
        model.intercept_ = 0.5

        pkl_path = model_dir / "model_ridge_20250630.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump({"model": model, "extra_info": "test"}, f)

        json_path = pkl_path.with_suffix(".json")
        metadata = {
            "model_type": "ridge",
            "train_end": "2025-06-30",
            "mean_ic": 0.06,
            "factor_cols": ["f1", "f2"],
            "neg_factors": ["f2"],
        }
        with open(json_path, "w") as f:
            json.dump(metadata, f)

        # 测试：加载模型
        model_loaded, meta = load_latest_model(model_dir)

        # 验证：返回模型对象
        assert isinstance(model_loaded, Ridge)
        assert hasattr(model_loaded, "coef_")
        assert len(model_loaded.coef_) == 2

        # 验证：返回元数据
        assert isinstance(meta, dict)
        assert "train_end" in meta
        assert "factor_cols" in meta
        assert "neg_factors" in meta
        assert meta["model_type"] == "ridge"

        # 验证：元数据包含 pickle 中的额外信息
        assert "extra_info" in meta
        assert meta["extra_info"] == "test"

    def test_load_latest_model_multiple_candidates(self, tmp_path):
        """测试多个候选模型：选择 train_end 最新的"""
        model_dir = tmp_path / "models"
        model_dir.mkdir()

        # 创建多个模型，train_end 乱序
        models_data = [
            ("2024-03-31", 0.04),
            ("2025-09-30", 0.08),  # 最新
            ("2024-09-30", 0.05),
            ("2025-03-31", 0.07),
            ("2024-12-31", 0.06),
        ]

        for train_end, ic in models_data:
            model = Ridge(alpha=1.0)
            pkl_path = model_dir / f"model_ridge_{train_end.replace('-', '')}.pkl"
            with open(pkl_path, "wb") as f:
                pickle.dump({"model": model}, f)

            json_path = pkl_path.with_suffix(".json")
            metadata = {
                "model_type": "ridge",
                "train_end": train_end,
                "mean_ic": ic,
                "factor_cols": ["f1"],
                "neg_factors": [],
            }
            with open(json_path, "w") as f:
                json.dump(metadata, f)

        # 测试：加载最新模型
        model, meta = load_latest_model(model_dir)

        # 验证：选择了 train_end 最新的模型
        assert meta["train_end"] == "2025-09-30"
        assert meta["mean_ic"] == 0.08

    def test_load_latest_model_with_real_model(self):
        """集成测试：使用真实模型文件（如果存在）"""
        from analysis_v2.ml.v3.live.predictor import MODELS_DIR

        if not MODELS_DIR.exists():
            pytest.skip("真实模型目录不存在")

        model_files = list(MODELS_DIR.glob("model_*.pkl"))
        if not model_files:
            pytest.skip("未找到真实模型文件")

        # 测试：加载真实模型
        model, meta = load_latest_model()

        # 验证：返回有效的模型和元数据
        assert model is not None
        assert isinstance(meta, dict)
        assert "train_end" in meta
        assert "factor_cols" in meta
        assert "neg_factors" in meta
        assert "model_type" in meta
        assert len(meta["factor_cols"]) > 0

        # 验证：模型可以用于预测
        n_features = len(meta["factor_cols"])
        X_test = np.random.randn(10, n_features)
        predictions = model.predict(X_test)
        assert len(predictions) == 10
        assert not np.isnan(predictions).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
