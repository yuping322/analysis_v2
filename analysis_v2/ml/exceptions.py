"""Typed failures for the ML factor pipeline."""


class MLDataUnavailableError(RuntimeError):
    """Requested factors, prices, or labels are unavailable."""


class MLDataLeakageError(RuntimeError):
    """A split or transform violates the causal data contract."""


class MLFeatureSchemaError(RuntimeError):
    """Inference data does not match the model feature schema."""


class MLInsufficientSamplesError(RuntimeError):
    """There are not enough valid rows or dates for the requested run."""


class MLFoldConstructionError(RuntimeError):
    """Chronological folds cannot be constructed."""


class MLTrainingError(RuntimeError):
    """An estimator or fold failed; failures are never silently skipped."""


class MLArtifactIntegrityError(RuntimeError):
    """A saved artifact failed checksum or schema validation."""


class MLPromotionRejected(RuntimeError):
    """A candidate did not satisfy promotion gates."""
