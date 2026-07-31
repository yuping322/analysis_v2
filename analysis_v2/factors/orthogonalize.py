"""因子正交化工具 — 把 N 个因子面板转成 N 个线性无关的因子面板。

组合前必跑：高度相关的因子在加权时会"重复计算"同一类信号，
正交化后每个因子独立贡献 alpha，权重才有可解释性。

公开 API:
    orthogonalize(panels, method="pca") -> dict[name, DataFrame]

三种方法:
  - pca:         截面 PCA，按方差降序产出 pc_1..pc_n（无监督、不偏袒任何因子）
  - gram_schmidt: 顺序正交化，先到的因子"赢"，其余因子扣除它的投影（顺序敏感）
  - cholesky:    白化 — 产出协方差为单位阵的因子（适用于等权组合前的归一）

每个方法都是截面操作：每天单独做一次，跨天无信息泄露（避免前视偏差）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping

Method = Literal["pca", "gram_schmidt", "cholesky"]


def orthogonalize(
    panels: Mapping[str, pd.DataFrame],
    method: Method = "pca",
    min_periods: int = 30,
) -> dict[str, pd.DataFrame]:
    """正交化 N 个因子面板（date x symbol）。

    Args:
        panels: 因子名 -> DataFrame(date x symbol)。所有 panel 必须共享 (date, symbol) 索引。
        method: pca | gram_schmidt | cholesky
        min_periods: 某日有效股票数 < min_periods 时该日返回 NaN 行（避免噪声污染协方差）

    Returns:
        dict[name, DataFrame(date x symbol)]。键名:
          - pca: pc_1, pc_2, ..., pc_n（按解释方差降序）
          - gram_schmidt: orth_<原名>（输入顺序）
          - cholesky: white_<原名>（输入顺序）

    Raises:
        ValueError: panels 为空、method 未知、或面板 index 对不齐。
    """
    if not panels:
        empty_msg = "panels is empty"
        raise ValueError(empty_msg)
    if method not in {"pca", "gram_schmidt", "cholesky"}:
        unknown_msg = f"unknown method: {method!r}"
        raise ValueError(unknown_msg)

    names = list(panels.keys())
    ref = panels[names[0]]
    for name, df in panels.items():
        if not df.index.equals(ref.index):
            mismatch_msg = (
                f"panel {name!r} index mismatch; "
                f"all panels must share the same (date, symbol) index"
            )
            raise ValueError(mismatch_msg)

    if method == "pca":
        return _pca(ref, panels, names, min_periods)
    if method == "gram_schmidt":
        return _gram_schmidt(ref, panels, names, min_periods)
    return _cholesky(ref, panels, names, min_periods)


# ── 公共: 把 N 个面板按日期堆叠成 [T_dates, N_stocks, N_factors] tensor ──


def _stack_per_date(
    panels: Mapping[str, pd.DataFrame],
    names: list[str],
    min_periods: int,
) -> dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]]:
    """Return {date: (values [n_valid, n_factors], valid_index)}.

    values 行 = 该日有效（无 NaN）的股票；valid_index = 对应的 symbol 标签。
    有效股票不足 min_periods 的日期直接跳过。
    """
    stacked: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]] = {}
    for date in panels[names[0]].index:
        cols = np.stack(
            [panels[n].loc[date].to_numpy(dtype=float) for n in names], axis=1
        )
        valid_mask = np.isfinite(cols).all(axis=1)
        n_valid = int(valid_mask.sum())
        if n_valid < min_periods:
            continue
        valid_idx = panels[names[0]].loc[date].index[valid_mask]
        stacked[date] = (cols[valid_mask], np.asarray(valid_idx))
    return stacked


# ── PCA ──────────────────────────────────────────────────────────────


def _pca(
    ref: pd.DataFrame,
    panels: Mapping[str, pd.DataFrame],
    names: list[str],
    min_periods: int,
) -> dict[str, pd.DataFrame]:
    n = len(names)
    out = {
        f"pc_{i + 1}": pd.DataFrame(np.nan, index=ref.index, columns=ref.columns)
        for i in range(n)
    }
    stacked = _stack_per_date(panels, names, min_periods)
    for date, (x, valid_idx) in stacked.items():
        x_std = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0, ddof=1), 1e-12)
        cov = np.cov(x_std, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order]
        scores = x_std @ eigvecs  # [n_valid, n]
        for i in range(n):
            out[f"pc_{i + 1}"].loc[date, valid_idx] = scores[:, i]
    return out


# ── Gram-Schmidt ──────────────────────────────────────────────────────


def _gram_schmidt(
    ref: pd.DataFrame,
    panels: Mapping[str, pd.DataFrame],
    names: list[str],
    min_periods: int,
) -> dict[str, pd.DataFrame]:
    n = len(names)
    out = {
        f"orth_{name}": pd.DataFrame(np.nan, index=ref.index, columns=ref.columns)
        for name in names
    }
    stacked = _stack_per_date(panels, names, min_periods)
    for date, (x, valid_idx) in stacked.items():
        # 标准化输入（避免量纲干扰）
        x_std = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0, ddof=1), 1e-12)
        basis: list[np.ndarray] = []
        for i in range(n):
            v = x_std[:, i].copy()
            for b in basis:
                v = v - (v @ b) * b
            norm = float(np.linalg.norm(v))
            if norm < 1e-12:
                # 与已正交基线性相关，输出 NaN（保留占位）
                out[f"orth_{names[i]}"].loc[date, valid_idx] = np.nan
                continue
            v = v / norm
            basis.append(v)
            out[f"orth_{names[i]}"].loc[date, valid_idx] = v * np.sqrt(len(valid_idx))
    return out


# ── Cholesky 白化 ─────────────────────────────────────────────────────


def _cholesky(
    ref: pd.DataFrame,
    panels: Mapping[str, pd.DataFrame],
    names: list[str],
    min_periods: int,
) -> dict[str, pd.DataFrame]:
    n = len(names)
    out = {
        f"white_{name}": pd.DataFrame(np.nan, index=ref.index, columns=ref.columns)
        for name in names
    }
    stacked = _stack_per_date(panels, names, min_periods)
    for date, (x, valid_idx) in stacked.items():
        x_std = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0, ddof=1), 1e-12)
        cov = np.cov(x_std, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        # reg 一下避免 singular
        cov = cov + np.eye(n) * 1e-8
        try:
            l_chol = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            # fallback: 用 eigvals 强制 PD
            w, eig_vecs = np.linalg.eigh(cov)
            w = np.maximum(w, 1e-8)
            l_chol = np.linalg.cholesky(eig_vecs @ np.diag(w) @ eig_vecs.T)
        whitened = np.linalg.solve(l_chol, x_std.T).T  # [n_valid, n]
        for i, name in enumerate(names):
            out[f"white_{name}"].loc[date, valid_idx] = whitened[:, i]
    return out


__all__ = ["Method", "orthogonalize"]
