"""XGBoost + 5-fold Inductive Conformal Prediction model.

Predicts prediction intervals [lower, upper] with calibrated coverage.
Uses sklearn's QuantileRegressor as a simple baseline; falls back to
nonconformity-score approach (abs residuals) when XGBRegressor is available.
"""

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
class ConformalXGBConfig:
    features: tuple[str, ...] = (
        "non_linear_size",
        "beta",
        "book_to_price_ratio",
        "earnings_yield",
        "growth",
    )
    n_splits: int = 5
    significance: float = 0.05
    top_k: int = 5
    xgb_params: dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 200,
            "max_depth": 5,
            "learning_rate": 0.05,
            "random_state": 42,
            "verbosity": 0,
        }
    )


@dataclass
class ConformalFoldResult:
    fold_id: int
    model: Any
    cal_residuals: np.ndarray
    lower_quantile: float
    upper_quantile: float


class ConformalXGBTrainer:
    """5-fold Conformal Prediction with XGBoost.

    Each fold:
    1. Split train into train-calibration (80/20).
    2. Train XGBRegressor on train subset.
    3. Compute abs residuals on calibration subset.
    4. Prediction: y_pred ± quantile(cal_residuals, 1 - significance).
    """

    def __init__(self, config: ConformalXGBConfig | None = None):
        self.config = config or ConformalXGBConfig()

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> list[ConformalFoldResult]:
        from sklearn.model_selection import StratifiedKFold

        cfg = self.config
        results = []
        skf = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=42)
        y_binned = (
            pd.qcut(y, 4, labels=False, duplicates="drop")
            if len(np.unique(y)) > 4
            else (y > y.mean()).astype(int)
        )

        for fold_id, (train_idx, cal_idx) in enumerate(skf.split(X, y_binned)):
            X_train, X_cal = X[train_idx], X[cal_idx]
            y_train, y_cal = y[train_idx], y[cal_idx]

            model = self._build_model()
            model.fit(X_train, y_train)

            cal_preds = model.predict(X_cal)
            residuals = np.abs(y_cal - cal_preds)
            q = np.quantile(residuals, 1.0 - cfg.significance)

            results.append(
                ConformalFoldResult(
                    fold_id=fold_id,
                    model=model,
                    cal_residuals=residuals,
                    lower_quantile=float(np.median(residuals) - q),
                    upper_quantile=float(np.median(residuals) + q),
                )
            )
            logger.info(
                "Fold %d: cal_size=%d, q(%.2f)=%.4f",
                fold_id,
                len(residuals),
                1.0 - cfg.significance,
                q,
            )

        return results

    def track_coverage(
        self,
        y_true: np.ndarray,
        y_pred: pd.DataFrame,
        target_coverage: float | None = None,
        coverage_warn_gap: float = 0.05,
    ) -> dict[str, Any]:
        """Track realised coverage of a conformal prediction interval.

        Parameters
        ----------
        y_true : np.ndarray, shape (n_samples,)
            Realised forward returns / labels.
        y_pred : pd.DataFrame
            Output of :meth:`predict`. Must have ``lower`` and ``upper`` columns.
        target_coverage : float, optional
            Desired coverage (e.g. 0.95). Defaults to ``1 - config.significance``.
        coverage_warn_gap : float
            Tolerated gap below target before triggering ``alert``.

        Returns
        -------
        dict with keys ``coverage_rate``, ``target``, ``n``, ``gap``, ``alert``.
        """
        if y_pred is None or len(y_pred) == 0 or len(y_true) == 0:
            return {"coverage_rate": float("nan"), "n": 0, "alert": False}
        if target_coverage is None:
            target_coverage = 1.0 - self.config.significance
        lower = y_pred["lower"].to_numpy()
        upper = y_pred["upper"].to_numpy()
        n = min(len(y_true), len(lower))
        inside = (y_true[:n] >= lower[:n]) & (y_true[:n] <= upper[:n])
        coverage = float(inside.mean()) if n > 0 else float("nan")
        gap = target_coverage - coverage
        return {
            "coverage_rate": coverage,
            "target": float(target_coverage),
            "gap": float(gap),
            "alert": bool(gap > coverage_warn_gap),
            "n": int(n),
        }

    def predict(
        self,
        X: np.ndarray,
        models: list[ConformalFoldResult],
    ) -> pd.DataFrame:
        if not models:
            return pd.DataFrame(
                {"ml_score": [], "lower": [], "upper": [], "score_rank": []}
            )

        all_preds = np.zeros((X.shape[0], len(models)))
        lower = np.zeros((X.shape[0], len(models)))
        upper = np.zeros((X.shape[0], len(models)))

        for i, fr in enumerate(models):
            raw = fr.model.predict(X)
            all_preds[:, i] = raw
            q = np.quantile(fr.cal_residuals, 1.0 - self.config.significance)
            lower[:, i] = raw - q
            upper[:, i] = raw + q

        midpoint = all_preds.mean(axis=1)
        lo = lower.min(axis=1)
        hi = upper.max(axis=1)

        return pd.DataFrame(
            {
                "ml_score": midpoint,
                "lower": lo,
                "upper": hi,
                "score_rank": pd.Series(midpoint)
                .rank(ascending=False, method="min")
                .values,
            }
        )

    def _build_model(self) -> Any:
        try:
            import xgboost as xgb

            return xgb.XGBRegressor(**self.config.xgb_params)
        except ImportError:
            logger.warning(
                "xgboost not available, falling back to sklearn GradientBoostingRegressor"
            )
            from sklearn.ensemble import GradientBoostingRegressor

            return GradientBoostingRegressor(
                n_estimators=self.config.xgb_params.get("n_estimators", 200),
                max_depth=self.config.xgb_params.get("max_depth", 5),
                learning_rate=self.config.xgb_params.get("learning_rate", 0.05),
                random_state=self.config.xgb_params.get("random_state", 42),
            )


class ConformalXGBModel(ComponentBase):
    """Platform-compatible wrapper for XGBoost + conformal prediction."""

    meta = ComponentMeta(
        name="conformal_xgb",
        category="ml",
        lifecycle="EXPERIMENTAL",
        description="XGBoost + 5-fold conformal prediction → prediction interval + midpoint score",
        tags=("conformal_prediction", "xgboost", "barra_factors", "uncertainty"),
        version="0.1.0",
        depends_on=("factor_panel", "returns_panel"),
    )

    def __init__(
        self,
        top_k: int = 5,
        n_splits: int = 5,
        significance: float = 0.05,
        **xgb_params: Any,
    ) -> None:
        config = ConformalXGBConfig(
            top_k=top_k,
            n_splits=n_splits,
            significance=significance,
            xgb_params=xgb_params or ConformalXGBConfig().xgb_params,
        )
        self._trainer = ConformalXGBTrainer(config)
        self._models: list[ConformalFoldResult] = []

    @property
    def trainer(self) -> ConformalXGBTrainer:
        return self._trainer

    @property
    def models(self) -> list[ConformalFoldResult]:
        return self._models

    def __call__(self, ctx: Context) -> pd.DataFrame:
        factor_panel = ctx.panel("factor_panel")
        returns_panel = ctx.panel("returns_panel")
        feats = list(self._trainer.config.features)
        ret = (
            returns_panel.values.flatten()
            if hasattr(returns_panel, "values")
            else returns_panel.iloc[:, 0].values
        )

        if not self._models:
            X = factor_panel[feats].values
            y = ret
            self._models = self._trainer.train(X, y)

        X = factor_panel[feats].values
        return self._trainer.predict(X, self._models)
