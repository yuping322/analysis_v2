"""Logistic Regression 4-Factor model — walk-forward LR on quarterly valuation+quality."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

from analysis_v2.ml.platform.protocols.component import ComponentBase, ComponentMeta

logger = logging.getLogger(__name__)


@dataclass
class Logistic4FConfig:
    features: tuple[str, ...] = ("pe", "pb", "roe", "roa")
    n_splits: int = 5
    min_train_quarters: int = 2
    top_k: int = 10
    model_params: dict[str, Any] = field(
        default_factory=lambda: {
            "C": 100,
            "max_iter": 200,
            "random_state": 42,
            "class_weight": "balanced",
        }
    )


@dataclass
class FoldResult:
    fold_id: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    model: Any
    scaler: Any
    ic: float
    metrics: dict[str, float] = field(default_factory=dict)


class Logistic4FTrainer:
    """Walk-forward LR trainer, 4 quarterly factors → binary label.

    Constructs label as: future quarterly return > cross-sectional median → 1 else 0.
    """

    def __init__(self, config: Logistic4FConfig | None = None):
        self.config = config or Logistic4FConfig()

    def _build_label(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
    ) -> pd.DataFrame:
        idx = factor_panel.index
        aligned = returns_panel.reindex(idx)
        median = (
            aligned.groupby("trade_date").transform("median")
            if "trade_date" in aligned.index.names
            else aligned.median()
        )
        label = (aligned > median).astype(int)
        df = factor_panel.copy()
        df["label"] = label.values
        return df.dropna()

    def _quarterly_splits(self, dates: list) -> list[tuple[list, list]]:
        cfg = self.config
        q_size = max(len(dates) // (cfg.n_splits + cfg.min_train_quarters), 1)
        splits = []
        for i in range(cfg.n_splits):
            train_end = (cfg.min_train_quarters + i) * q_size
            test_end = train_end + q_size
            if test_end > len(dates):
                break
            train = dates[:train_end]
            test = dates[train_end:test_end]
            if len(set(test)) >= 5:
                splits.append((train, test))
        return splits

    def train(
        self,
        factor_panel: pd.DataFrame,
        returns_panel: pd.DataFrame,
    ) -> list[FoldResult]:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        df = self._build_label(factor_panel, returns_panel)
        dates = (
            sorted(df["trade_date"].unique())
            if "trade_date" in df.columns
            else sorted(df.index.get_level_values("trade_date").unique())
        )
        splits = self._quarterly_splits(dates)
        results = []

        cfg = self.config
        for fold_id, (train_dates, test_dates) in enumerate(splits):
            train = (
                df[df.index.get_level_values("trade_date").isin(train_dates)]
                if "trade_date" in df.index.names
                else df[df["trade_date"].isin(train_dates)]
            )
            test = (
                df[df.index.get_level_values("trade_date").isin(test_dates)]
                if "trade_date" in df.index.names
                else df[df["trade_date"].isin(test_dates)]
            )

            feats = list(cfg.features)
            X_train = train[feats].values
            y_train = train["label"].values
            X_test = test[feats].values
            y_test = test["label"].values

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            model = LogisticRegression(**cfg.model_params)
            try:
                model.fit(X_train_s, y_train)
            except Exception as e:
                logger.warning("Fold %d: fit failed: %s", fold_id, e)
                continue

            y_pred = model.predict_proba(X_test_s)[:, 1]
            ic_val = (
                np.corrcoef(y_pred, y_test)[0, 1] if len(np.unique(y_test)) > 1 else 0.0
            )
            if np.isnan(ic_val):
                ic_val = 0.0

            results.append(
                FoldResult(
                    fold_id=fold_id,
                    train_start=str(train_dates[0]),
                    train_end=str(train_dates[-1]),
                    test_start=str(test_dates[0]),
                    test_end=str(test_dates[-1]),
                    model=model,
                    scaler=scaler,
                    ic=float(ic_val),
                    metrics={
                        "accuracy": float((model.predict(X_test_s) == y_test).mean())
                    },
                )
            )
            logger.info(
                "Fold %d: IC=%.4f, acc=%.4f",
                fold_id,
                ic_val,
                float((model.predict(X_test_s) == y_test).mean()),
            )

        return results

    def predict(
        self,
        factor_panel: pd.DataFrame,
        models: list[FoldResult],
    ) -> pd.DataFrame:
        if not models:
            return pd.DataFrame({"ml_score": [], "score_rank": [], "ml_pred": []})
        latest = models[-1]
        feats = list(self.config.features)
        X = factor_panel[feats].values
        X_s = latest.scaler.transform(X)
        proba = latest.model.predict_proba(X_s)[:, 1]
        result = (
            factor_panel[[]].copy()
            if isinstance(factor_panel, pd.DataFrame)
            else pd.DataFrame(index=factor_panel.index)
        )
        result["ml_score"] = proba
        result["score_rank"] = (
            pd.Series(proba).rank(ascending=False, method="min").values
        )
        result["ml_pred"] = latest.model.predict(X_s)
        return result


class Logistic4FModel(ComponentBase):
    """Platform-compatible wrapper for LR 4-factor model."""

    meta = ComponentMeta(
        name="logistic_4f",
        category="ml",
        lifecycle="CORE",
        description="Walk-forward LogisticRegression on PE/PB/ROE/ROA → binary label, top-k holdings",
        tags=("walk_forward", "logistic_regression", "valuation", "quality"),
        version="0.1.0",
        depends_on=("factor_panel", "returns_panel"),
    )

    def __init__(
        self,
        top_k: int = 10,
        n_splits: int = 5,
        **model_params: Any,
    ) -> None:
        config = Logistic4FConfig(
            top_k=top_k,
            n_splits=n_splits,
            model_params=model_params or Logistic4FConfig().model_params,
        )
        self._trainer = Logistic4FTrainer(config)
        self._models: list[FoldResult] = []

    @property
    def trainer(self) -> Logistic4FTrainer:
        return self._trainer

    @property
    def models(self) -> list[FoldResult]:
        return self._models

    def __call__(self, ctx: Context) -> pd.DataFrame:
        factor_panel = ctx.panel("factor_panel")
        returns_panel = ctx.panel("returns_panel")
        if self._models:
            return self._trainer.predict(factor_panel, self._models)
        self._models = self._trainer.train(factor_panel, returns_panel)
        return self._trainer.predict(factor_panel, self._models)
