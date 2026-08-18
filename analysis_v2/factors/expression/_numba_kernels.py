"""Optional numba kernels for rolling operators."""

from __future__ import annotations

import numpy as np

try:
    import numba

    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    numba = None  # type: ignore[assignment]


if HAS_NUMBA:

    @numba.njit(cache=True)
    def decay_linear_roll(arr: np.ndarray, window: int) -> np.ndarray:
        n = len(arr)
        out = np.empty(n, dtype=np.float64)
        out[:] = np.nan
        for i in range(n):
            start = max(0, i - window + 1)
            seg = arr[start : i + 1]
            valid = seg[~np.isnan(seg)]
            m = len(valid)
            if m == 0:
                continue
            w_sum = m * (m + 1) / 2.0
            acc = 0.0
            for j in range(m):
                acc += valid[j] * (j + 1)
            out[i] = acc / w_sum
        return out

else:

    def decay_linear_roll(arr: np.ndarray, window: int) -> np.ndarray:
        msg = "numba not installed"
        raise RuntimeError(msg)
