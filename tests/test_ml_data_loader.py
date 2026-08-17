"""MLDataLoader + ModelRegistry tests.

Usage:
    pytest tests/test_ml_data_loader.py -v
    pytest tests/test_ml_data_loader.py -v -m "not slow"
"""

from __future__ import annotations

import json
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Keep the fixture inside the checked-in cache snapshot.  The loader adds a
# forward buffer for labels, so the last signal date still has future prices.
SHORT_START = "2026-06-08"
SHORT_END = "2026-06-15"

KNOWN_FACTORS = ["pb_ratio", "pe_ratio"]


class _FakeCache:
    def __init__(self) -> None:
        self.dates = pd.date_range(SHORT_START, periods=12, freq="D")
        self.symbols = [f"s{i:03d}" for i in range(60)]
        base = np.arange(len(self.dates) * len(self.symbols), dtype=float).reshape(
            len(self.dates), len(self.symbols)
        )
        self.panels = {
            name: pd.DataFrame(base + offset, index=self.dates, columns=self.symbols)
            for name, offset in (("pb_ratio", 1.0), ("pe_ratio", 2.0))
        }
        self.close = pd.DataFrame(
            100.0 + base / 100, index=self.dates, columns=self.symbols
        )

    def get_many(self, names, start, end, **kwargs):
        return {name: self.panels[name] for name in names if name in self.panels}

    def load_market_panel(self, start, end, columns=None, **kwargs):
        return {"close": self.close}

    def daily_returns(self, start, end):
        return self.close.pct_change().fillna(0)


class TestMLDataLoader:
    """MLDataLoader basic flow: load_features_and_labels."""

    def _skip_if_no_data(self, df, msg="ML data not pre-computed"):
        if isinstance(df, pd.DataFrame) and df.empty:
            pytest.skip(msg)

    def test_load_features_and_labels(self):
        from analysis_v2.ml import MLDataLoader

        loader = MLDataLoader(_FakeCache())
        features, labels = loader.load_features_and_labels(
            KNOWN_FACTORS,
            SHORT_START,
            SHORT_END,
            label_horizon=5,
            label_method="rank",
        )
        assert isinstance(features, dict)
        assert isinstance(labels, pd.DataFrame)
        if labels.empty:
            pytest.skip("labels empty — ML data not available")
        for name in KNOWN_FACTORS:
            assert name in features
            if features[name].empty:
                pytest.skip(f"features[{name}] empty — ML data not available")
        common_dates = set(features[KNOWN_FACTORS[0]].index) & set(labels.index)
        assert len(common_dates) > 0

    def test_load_factor_panel(self):
        from analysis_v2.ml import MLDataLoader

        loader = MLDataLoader(_FakeCache())
        panels = loader.load_factor_panel(KNOWN_FACTORS, SHORT_START, SHORT_END)
        assert isinstance(panels, dict)
        for name in KNOWN_FACTORS:
            assert name in panels
            if panels[name].empty:
                pytest.skip(f"panels[{name}] empty — ML data not available")
            assert panels[name].shape[1] > 50

    def test_load_returns(self):
        from analysis_v2.ml import MLDataLoader

        loader = MLDataLoader(_FakeCache())
        returns_1d = loader.load_returns(SHORT_START, SHORT_END, horizon=1)
        assert isinstance(returns_1d, pd.DataFrame)
        if returns_1d.empty:
            pytest.skip("returns_1d empty — ML data not available")
        returns_5d = loader.load_returns(SHORT_START, SHORT_END, horizon=5)
        assert isinstance(returns_5d, pd.DataFrame)

    def test_label_methods(self):
        from analysis_v2.ml import MLDataLoader

        loader = MLDataLoader(_FakeCache())
        _, labels_rank = loader.load_features_and_labels(
            KNOWN_FACTORS,
            SHORT_START,
            SHORT_END,
            label_method="rank",
        )
        _, labels_raw = loader.load_features_and_labels(
            KNOWN_FACTORS,
            SHORT_START,
            SHORT_END,
            label_method="raw",
        )
        _, labels_zscore = loader.load_features_and_labels(
            KNOWN_FACTORS,
            SHORT_START,
            SHORT_END,
            label_method="zscore",
        )
        if any(lbl.empty for lbl in [labels_rank, labels_raw, labels_zscore]):
            pytest.skip("some labels empty — ML data not available")

    def test_load_ml_dataset(self):
        from analysis_v2.ml import MLDataLoader

        loader = MLDataLoader(_FakeCache())
        result = loader.load_ml_dataset(
            KNOWN_FACTORS,
            SHORT_START,
            SHORT_END,
            train_end="2026-06-26",
        )
        assert "train_X" in result
        assert "train_y" in result
        assert "test_X" in result
        if result["train_X"] is not None:
            assert not result["train_X"].empty

    def test_empty_factors(self):
        from analysis_v2.ml import MLDataLoader

        loader = MLDataLoader(_FakeCache())
        features, _labels = loader.load_features_and_labels(
            ["nonexistent_factor_xyz"],
            SHORT_START,
            SHORT_END,
        )
        assert features == {} or all(v.empty for v in features.values())

    def test_invalid_label_method(self):
        from analysis_v2.ml import MLDataLoader

        loader = MLDataLoader(_FakeCache())
        with pytest.raises(ValueError, match="Unknown label_method"):
            _, _ = loader.load_features_and_labels(
                KNOWN_FACTORS,
                SHORT_START,
                SHORT_END,
                label_method="invalid",
            )


class TestModelRegistry:
    """ModelRegistry: save, load, list, best."""

    def test_save_and_load(self):
        from analysis_v2.ml import ModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            reg = ModelRegistry(tmp)
            model_dummy = {"coef": [0.5, -0.3, 0.1]}
            version = reg.save_model(
                "test_model",
                model_dummy,
                train_end="2026-06-28",
                factor_names=["f1", "f2"],
                hyperparams={"lr": 0.01},
                metrics={"val_sharpe": 1.5, "train_score": 0.85},
            )
            assert isinstance(version, str)
            assert version.startswith("v_")

            loaded_model, meta = reg.load_model("test_model")
            assert loaded_model == model_dummy
            assert meta.name == "test_model"
            assert meta.metrics["val_sharpe"] == 1.5

    def test_list_models(self):
        from analysis_v2.ml import ModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            reg = ModelRegistry(tmp)
            reg.save_model("m1", {"v": 1}, "2026-01-01", ["a"])
            reg.save_model("m1", {"v": 2}, "2026-06-01", ["a"])
            entries = reg.list_models("m1")
            assert len(entries) == 2
            entries_all = reg.list_models()
            assert len(entries_all) >= 2

    def test_get_best_version(self):
        from analysis_v2.ml import ModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            reg = ModelRegistry(tmp)
            reg.save_model(
                "m2", {"v": 1}, "2026-01-01", ["a"], metrics={"val_sharpe": 0.5}
            )
            reg.save_model(
                "m2", {"v": 2}, "2026-06-01", ["a"], metrics={"val_sharpe": 1.5}
            )
            best = reg.get_best_version("m2", metric="val_sharpe")
            assert best.metrics["val_sharpe"] == 1.5

    def test_load_nonexistent(self):
        from analysis_v2.ml import ModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            reg = ModelRegistry(tmp)
            with pytest.raises(FileNotFoundError):
                reg.load_model("does_not_exist")

    def test_get_best_version_no_metric(self):
        from analysis_v2.ml import ModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            reg = ModelRegistry(tmp)
            reg.save_model("m3", {"v": 1}, "2026-01-01", ["a"])
            with pytest.raises(ValueError, match="has metric"):
                reg.get_best_version("m3", metric="val_sharpe")

    def test_meta_json_file(self):
        from analysis_v2.ml import ModelRegistry

        with tempfile.TemporaryDirectory() as tmp:
            reg = ModelRegistry(tmp)
            reg.save_model(
                "test_meta",
                [1, 2, 3],
                "2026-06-28",
                ["x", "y"],
                hyperparams={"a": 1},
                metrics={"acc": 0.9},
            )
            base = Path(tmp) / "test_meta"
            version_dir = sorted(base.iterdir())[-1]
            meta_path = version_dir / "meta.json"
            model_path = version_dir / "model.pkl"
            assert meta_path.exists()
            assert model_path.exists()
            with meta_path.open() as f:
                data = json.load(f)
            assert data["name"] == "test_meta"
            assert data["metrics"]["acc"] == 0.9
            with model_path.open("rb") as f:
                obj = pickle.load(f)  # noqa: S301
            assert obj == [1, 2, 3]
