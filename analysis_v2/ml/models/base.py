"""Small estimator protocol for the ML mainline."""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Estimator(Protocol):
    def fit(self, x: np.ndarray, y: np.ndarray) -> Estimator: ...

    def predict(self, x: np.ndarray) -> np.ndarray: ...
