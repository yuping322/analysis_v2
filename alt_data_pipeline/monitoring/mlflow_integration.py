"""
MLflow Integration - Core Algorithm Layer

Provides MLflow integration for:
- Experiment tracking and parameter tuning
- Feature importance analysis
- Version management and comparison
- Model lifecycle management
"""

from datetime import datetime, date
from typing import Dict, List, Optional, Any, Tuple, Union
import pandas as pd
import numpy as np
import logging
from dataclasses import dataclass, field
import mlflow
import mlflow.sklearn
import mlflow.pyfunc
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

@dataclass
class ExperimentConfig:
    """Configuration for MLflow experiment"""
    experiment_name: str
    tracking_uri: str = "file:./mlruns"
    artifact_location: Optional[str] = None
    tags: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ModelMetadata:
    """Metadata for tracked models"""
    model_name: str
    version: str
    algorithm: str
    features_used: List[str]
    hyperparameters: Dict[str, Any]
    metrics: Dict[str, float]
    created_at: datetime = field(default_factory=datetime.now)

class MLflowExperimentTracker:
    """MLflow experiment tracking and management"""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        mlflow.set_tracking_uri(config.tracking_uri)

        # Create or get experiment
        try:
            experiment = mlflow.get_experiment_by_name(config.experiment_name)
            if experiment:
                self.experiment_id = experiment.experiment_id
            else:
                self.experiment_id = mlflow.create_experiment(
                    config.experiment_name,
                    artifact_location=config.artifact_location
                )
        except Exception as e:
            logger.warning(f"Failed to create/get experiment: {e}")
            self.experiment_id = None

    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict[str, Any]] = None):
        """Start a new MLflow run"""
        run_tags = {**self.config.tags}
        if tags:
            run_tags.update(tags)

        self.run = mlflow.start_run(
            experiment_id=self.experiment_id,
            run_name=run_name,
            tags=run_tags
        )
        return self.run

    def log_parameters(self, params: Dict[str, Any]):
        """Log parameters to current run"""
        for key, value in params.items():
            mlflow.log_param(key, value)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics to current run"""
        for key, value in metrics.items():
            mlflow.log_metric(key, value, step=step)

    def log_feature_importance(self, feature_names: List[str], importance_scores: np.ndarray):
        """Log feature importance plot"""
        plt.figure(figsize=(10, 6))
        sorted_idx = np.argsort(importance_scores)
        plt.barh(range(len(feature_names)), importance_scores[sorted_idx])
        plt.yticks(range(len(feature_names)), [feature_names[i] for i in sorted_idx])
        plt.xlabel('Feature Importance')
        plt.title('Feature Importance Analysis')
        plt.tight_layout()

        # Save plot to MLflow
        plt.savefig("feature_importance.png")
        mlflow.log_artifact("feature_importance.png")
        plt.close()

    def log_model(self, model, model_name: str, signature: Optional[Any] = None):
        """Log model to MLflow"""
        mlflow.sklearn.log_model(model, model_name, signature=signature)

    def end_run(self):
        """End current run"""
        mlflow.end_run()

class ParameterTuner:
    """Hyperparameter tuning with MLflow tracking"""

    def __init__(self, tracker: MLflowExperimentTracker):
        self.tracker = tracker

    def grid_search(
        self,
        model_class,
        param_grid: Dict[str, List[Any]],
        X: pd.DataFrame,
        y: pd.Series,
        cv_splits: int = 5,
        scoring: str = 'neg_mean_squared_error',
        time_series: bool = True
    ) -> Tuple[Any, Dict[str, Any], float]:
        """
        Perform grid search with MLflow tracking

        Returns:
            Tuple of (best_model, best_params, best_score)
        """
        from sklearn.model_selection import GridSearchCV

        # Use TimeSeriesSplit for time series data
        if time_series:
            cv = TimeSeriesSplit(n_splits=cv_splits)
        else:
            cv = cv_splits

        best_score = -np.inf
        best_params = None
        best_model = None

        # Manual grid search to log each run
        from itertools import product
        param_combinations = list(product(*param_grid.values()))
        param_names = list(param_grid.keys())

        for combo in param_combinations:
            params = dict(zip(param_names, combo))

            # Start MLflow run
            self.tracker.start_run(run_name=f"param_tune_{str(params)}")

            try:
                # Create and fit model
                model = model_class(**params)
                scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)

                mean_score = scores.mean()
                std_score = scores.std()

                # Log parameters and metrics
                self.tracker.log_parameters(params)
                self.tracker.log_metrics({
                    'mean_cv_score': mean_score,
                    'std_cv_score': std_score,
                    'cv_folds': len(scores)
                })

                # Check if best
                if mean_score > best_score:
                    best_score = mean_score
                    best_params = params
                    best_model = model_class(**params)
                    best_model.fit(X, y)

                # Log best model so far
                if best_model:
                    self.tracker.log_model(best_model, "best_model_so_far")

            except Exception as e:
                logger.error(f"Failed parameter combination {params}: {e}")
                self.tracker.log_metrics({'error': 1})
            finally:
                self.tracker.end_run()

        return best_model, best_params, best_score

class FeatureImportanceAnalyzer:
    """Feature importance analysis and visualization"""

    def __init__(self, tracker: MLflowExperimentTracker):
        self.tracker = tracker

    def analyze_tree_importance(self, model, feature_names: List[str]):
        """Analyze feature importance for tree-based models"""
        if hasattr(model, 'feature_importances_'):
            importance_scores = model.feature_importances_

            # Log to MLflow
            self.tracker.log_feature_importance(feature_names, importance_scores)

            # Create importance DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance_scores
            }).sort_values('importance', ascending=False)

            # Log as CSV artifact
            importance_df.to_csv("feature_importance.csv", index=False)
            mlflow.log_artifact("feature_importance.csv")

            return importance_df
        else:
            logger.warning("Model does not have feature_importances_ attribute")
            return None

    def analyze_permutation_importance(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        n_repeats: int = 5
    ):
        """Analyze permutation feature importance"""
        from sklearn.inspection import permutation_importance

        # Calculate permutation importance
        perm_importance = permutation_importance(
            model, X, y,
            n_repeats=n_repeats,
            random_state=42
        )

        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance_mean': perm_importance.importances_mean,
            'importance_std': perm_importance.importances_std
        }).sort_values('importance_mean', ascending=False)

        # Log plot
        plt.figure(figsize=(12, 8))
        plt.barh(
            range(len(importance_df)),
            importance_df['importance_mean'],
            xerr=importance_df['importance_std']
        )
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Permutation Importance')
        plt.title('Permutation Feature Importance Analysis')
        plt.tight_layout()

        plt.savefig("permutation_importance.png")
        mlflow.log_artifact("permutation_importance.png")
        plt.close()

        # Log CSV
        importance_df.to_csv("permutation_importance.csv", index=False)
        mlflow.log_artifact("permutation_importance.csv")

        return importance_df

    def analyze_shap_values(self, model, X: pd.DataFrame, max_evals: int = 100):
        """Analyze SHAP values for model interpretability"""
        try:
            import shap

            # Sample data for SHAP
            X_sample = X.sample(min(max_evals, len(X)), random_state=42)

            # Create explainer
            if hasattr(model, 'predict_proba'):
                explainer = shap.Explainer(model.predict_proba, X_sample)
            else:
                explainer = shap.Explainer(model.predict, X_sample)

            # Calculate SHAP values
            shap_values = explainer(X_sample)

            # Summary plot
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_sample, show=False)
            plt.savefig("shap_summary.png", bbox_inches='tight')
            mlflow.log_artifact("shap_summary.png")
            plt.close()

            # Bar plot of mean absolute SHAP values
            plt.figure(figsize=(10, 6))
            shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
            plt.savefig("shap_bar.png", bbox_inches='tight')
            mlflow.log_artifact("shap_bar.png")
            plt.close()

            # Log SHAP values as CSV
            shap_df = pd.DataFrame(
                shap_values.values,
                columns=[f"shap_{col}" for col in X_sample.columns]
            )
            shap_df.to_csv("shap_values.csv", index=False)
            mlflow.log_artifact("shap_values.csv")

            return shap_values

        except ImportError:
            logger.warning("SHAP not available for feature importance analysis")
            return None

class ModelVersionManager:
    """Model version management and comparison"""

    def __init__(self, tracker: MLflowExperimentTracker):
        self.tracker = tracker
        self.models = {}

    def register_model_version(
        self,
        model,
        model_name: str,
        metadata: ModelMetadata
    ):
        """Register a new model version"""
        try:
            # Log model to MLflow Model Registry
            mlflow.sklearn.log_model(
                model,
                model_name,
                registered_model_name=model_name
            )

            # Store metadata
            self.models[model_name] = metadata

            # Create version info
            version_info = {
                'model_name': model_name,
                'version': metadata.version,
                'algorithm': metadata.algorithm,
                'features': metadata.features_used,
                'hyperparameters': metadata.hyperparameters,
                'metrics': metadata.metrics,
                'created_at': metadata.created_at.isoformat()
            }

            # Log version info as artifact
            pd.DataFrame([version_info]).to_json(f"{model_name}_version.json", orient='records')
            mlflow.log_artifact(f"{model_name}_version.json")

        except Exception as e:
            logger.error(f"Failed to register model version: {e}")

    def compare_models(
        self,
        model_names: List[str],
        X_test: pd.DataFrame,
        y_test: pd.Series,
        metrics: List[str] = ['mse', 'r2']
    ) -> pd.DataFrame:
        """Compare multiple model versions"""
        comparison_results = []

        for model_name in model_names:
            try:
                # Load latest version of model
                model = mlflow.sklearn.load_model(f"models:/{model_name}/latest")

                # Make predictions
                y_pred = model.predict(X_test)

                # Calculate metrics
                result = {'model': model_name}
                if 'mse' in metrics:
                    result['mse'] = mean_squared_error(y_test, y_pred)
                if 'r2' in metrics:
                    result['r2'] = r2_score(y_test, y_pred)
                if 'rmse' in metrics:
                    result['rmse'] = np.sqrt(mean_squared_error(y_test, y_pred))

                # Add metadata
                if model_name in self.models:
                    meta = self.models[model_name]
                    result['algorithm'] = meta.algorithm
                    result['version'] = meta.version
                    result['features_count'] = len(meta.features_used)

                comparison_results.append(result)

            except Exception as e:
                logger.error(f"Failed to evaluate {model_name}: {e}")
                comparison_results.append({
                    'model': model_name,
                    'error': str(e)
                })

        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_results)

        # Log comparison results
        comparison_df.to_csv("model_comparison.csv", index=False)
        mlflow.log_artifact("model_comparison.csv")

        # Create comparison plot
        if len(comparison_df) > 1 and 'mse' in comparison_df.columns:
            plt.figure(figsize=(10, 6))
            plt.bar(comparison_df['model'], comparison_df['mse'])
            plt.ylabel('Mean Squared Error')
            plt.title('Model Comparison - MSE')
            plt.xticks(rotation=45)
            plt.tight_layout()

            plt.savefig("model_comparison_mse.png")
            mlflow.log_artifact("model_comparison_mse.png")
            plt.close()

        return comparison_df

    def get_model_history(self, model_name: str) -> pd.DataFrame:
        """Get version history for a model"""
        try:
            client = mlflow.tracking.MlflowClient()
            versions = client.get_latest_versions(model_name)

            history = []
            for version in versions:
                history.append({
                    'version': version.version,
                    'stage': version.current_stage,
                    'created_at': version.creation_timestamp,
                    'run_id': version.run_id
                })

            return pd.DataFrame(history)
        except Exception as e:
            logger.error(f"Failed to get model history: {e}")
            return pd.DataFrame()

class MLflowPipeline:
    """Complete MLflow integration pipeline"""

    def __init__(self, experiment_config: ExperimentConfig):
        self.tracker = MLflowExperimentTracker(experiment_config)
        self.tuner = ParameterTuner(self.tracker)
        self.analyzer = FeatureImportanceAnalyzer(self.tracker)
        self.version_manager = ModelVersionManager(self.tracker)

    def run_experiment(
        self,
        model_class,
        param_grid: Dict[str, List[Any]],
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        feature_names: List[str],
        experiment_name: str = "model_training"
    ) -> Dict[str, Any]:
        """Run complete experiment with tuning, training, and analysis"""
        results = {}

        # Parameter tuning
        self.tracker.start_run(run_name=f"{experiment_name}_tuning")
        best_model, best_params, best_score = self.tuner.grid_search(
            model_class, param_grid, X_train, y_train
        )
        self.tracker.end_run()

        results['best_params'] = best_params
        results['best_cv_score'] = best_score

        # Train final model
        self.tracker.start_run(run_name=f"{experiment_name}_final")
        final_model = model_class(**best_params)
        final_model.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = final_model.predict(X_test)
        test_metrics = {
            'test_mse': mean_squared_error(y_test, y_pred),
            'test_r2': r2_score(y_test, y_pred),
            'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred))
        }

        # Log everything
        self.tracker.log_parameters(best_params)
        self.tracker.log_metrics(test_metrics)
        self.tracker.log_model(final_model, "final_model")

        # Feature importance analysis
        if hasattr(final_model, 'feature_importances_'):
            importance_df = self.analyzer.analyze_tree_importance(final_model, feature_names)
            results['feature_importance'] = importance_df

        # SHAP analysis (if available)
        shap_values = self.analyzer.analyze_shap_values(final_model, X_test)
        if shap_values is not None:
            results['shap_analysis'] = True

        # Register model version
        metadata = ModelMetadata(
            model_name=f"{experiment_name}_model",
            version="1.0",
            algorithm=model_class.__name__,
            features_used=feature_names,
            hyperparameters=best_params,
            metrics=test_metrics
        )
        self.version_manager.register_model_version(final_model, metadata.model_name, metadata)

        self.tracker.end_run()

        results['final_model'] = final_model
        results['test_metrics'] = test_metrics
        results['model_metadata'] = metadata

        return results

# Default experiment configuration
DEFAULT_EXPERIMENT_CONFIG = ExperimentConfig(
    experiment_name="analysis_v2_core_algorithms",
    tracking_uri="file:./mlruns",
    tags={
        "project": "analysis_v2",
        "module": "core_algorithms"
    }
)