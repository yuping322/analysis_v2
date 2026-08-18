"""分类模型 Walk-Forward 评估流水线。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.base import clone as sk_clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from analysis_v2.ml.pipelines.walk_forward import (
    FoldResult,
    WalkForwardConfig,
    WalkForwardTrainer,
)

logger = logging.getLogger(__name__)


@dataclass
class ClassificationFoldResult(FoldResult):
    accuracy: float = 0.0
    f1: float = 0.0
    auc: float = 0.0


class WalkForwardClassifier:
    def __init__(
        self,
        config: WalkForwardConfig,
        label_strategy: Literal["binary", "multiclass", "raw"] = "binary",
    ):
        if label_strategy not in ("binary", "multiclass", "raw"):
            raise ValueError(
                "label_strategy must be 'binary', 'multiclass', or 'raw', "
                f"got '{label_strategy}'"
            )
        self.config = config
        self.label_strategy = label_strategy
        self._trainer = WalkForwardTrainer(config=config)

    def run(
        self,
        df: pd.DataFrame,
        models: dict[str, Any],
        features: list[str],
        label: str | None = None,
        date_col: str = "trade_date",
    ) -> dict[str, list[ClassificationFoldResult]]:
        if not models:
            msg = "models cannot be empty"
            raise ValueError(msg)

        df_labeled, clf_label = self._make_label(df, label)

        results: dict[str, list[ClassificationFoldResult]] = {}
        for model_name, model in models.items():
            logger.info("Evaluating classifier: %s", model_name)

            def _build_model_fn(_m=model):
                return _clone(_m)

            fold_results = self._trainer.run(
                df=df_labeled,
                model_factory=_build_model_fn,
                features=features,
                label=clf_label,
                date_col=date_col,
            )

            clf_results: list[ClassificationFoldResult] = []
            for fr in fold_results:
                if fr.preds is None:
                    continue
                acc, f1, auc = self._classify_metrics(
                    df_labeled.loc[fr.preds.index], clf_label, fr.preds
                )
                clf_results.append(
                    ClassificationFoldResult(
                        fold_id=fr.fold_id,
                        train_start=fr.train_start,
                        train_end=fr.train_end,
                        test_start=fr.test_start,
                        test_end=fr.test_end,
                        model=fr.model,
                        ic_series=fr.ic_series,
                        preds=fr.preds,
                        metrics=fr.metrics,
                        accuracy=acc,
                        f1=f1,
                        auc=auc,
                    )
                )
            results[model_name] = clf_results

        return results

    def _make_label(
        self, df: pd.DataFrame, label: str | None
    ) -> tuple[pd.DataFrame, str]:
        if self.label_strategy == "raw":
            if label is None or label not in df.columns:
                msg = "label_strategy='raw' but label column not provided/found"
                raise ValueError(
                    msg
                )
            return df, label

        if label is None or label not in df.columns:
            msg = "label column required for binary/multiclass label_strategy"
            raise ValueError(
                msg
            )

        df = df.copy()
        if self.label_strategy == "binary":
            new_col = "_clf_label_binary"
            threshold = df[label].median()
            df[new_col] = (df[label] > threshold).astype(int)
        else:
            new_col = "_clf_label_multiclass"
            df[new_col] = pd.qcut(
                df[label], q=5, labels=False, duplicates="drop"
            ).astype(float)
        return df, new_col

    @staticmethod
    def _classify_metrics(
        pred_df: pd.DataFrame,
        label_col: str,
        preds: pd.Series,
    ) -> tuple[float, float, float]:
        if label_col not in pred_df.columns:
            return 0.0, 0.0, 0.0
        y_true = pred_df[label_col].values
        y_pred = preds.values
        valid = ~(np.isnan(y_true) | np.isnan(y_pred))
        if valid.sum() < 5:
            return 0.0, 0.0, 0.0
        y_true_v = y_true[valid]
        y_pred_v = y_pred[valid]

        acc = 0.0
        f1 = 0.0
        auc = 0.0
        try:
            acc = float(accuracy_score(y_true_v, y_pred_v))
        except Exception:
            pass
        try:
            f1 = float(f1_score(y_true_v, y_pred_v, average="weighted"))
        except Exception:
            pass
        try:
            n_classes = len(np.unique(y_true_v))
            if n_classes == 2 and len(np.unique(y_pred_v)) == 2:
                auc = float(roc_auc_score(y_true_v, y_pred_v))
        except Exception:
            pass
        return acc, f1, auc


def _clone(model: Any) -> Any:
    try:
        return sk_clone(model)
    except Exception:
        return model
