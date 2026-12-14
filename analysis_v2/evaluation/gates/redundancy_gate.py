"""RedundancyGate — 批量相关性聚类去重门控（scope="batch"）。

在 evaluate_batch() 中对所有候选因子按截面秩相关性 |rho| > max_corr (0.70) 进行聚类，
避免将 10 个本质同源的低波动/量价变体误判为 10 个独立 Alpha。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.evaluation.gates.base import Gate

if TYPE_CHECKING:
    from analysis_v2.evaluation.unified_types import GateContext, GateResult


class RedundancyGate(Gate):
    """批量截面相关性聚类去重（|rho| <= max_corr）。"""

    scope = "batch"
    severity = "advisory"

    def __init__(self, max_corr: float = 0.70, sample_step: int = 5, **config: Any):
        self._max_corr = max_corr
        self._sample_step = max(int(sample_step), 1)
        self._config = config

    @property
    def name(self) -> str:
        return "redundancy"

    def evaluate(self, ctx: GateContext) -> GateResult:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        return GR(
            gate_name=self.name,
            passed=True,
            status="SKIPPED",
            score=1.0,
            evidence={},
            warnings=["redundancy 是 batch-scope Gate，请通过 evaluate_batch() 调用"],
        )

    def evaluate_batch(self, contexts: list[GateContext]) -> list[GateResult]:
        from analysis_v2.evaluation.unified_types import GateResult as GR

        ranked_panels: list[pd.DataFrame | None] = []
        for ctx in contexts:
            fp = ctx.factor_panel
            if fp is None or fp.empty:
                ranked_panels.append(None)
            else:
                ranked_panels.append(fp.iloc[:: self._sample_step].rank(axis=1, method="average"))

        def _pair_corr(a: pd.DataFrame | None, b: pd.DataFrame | None) -> float:
            if a is None or b is None:
                return 0.0
            common_d = a.index.intersection(b.index)
            common_c = a.columns.intersection(b.columns)
            if len(common_d) < 10 or len(common_c) < 20:
                return 0.0
            xa = a.loc[common_d, common_c].to_numpy(dtype=float)
            xb = b.loc[common_d, common_c].to_numpy(dtype=float)
            m = np.isfinite(xa) & np.isfinite(xb)
            cnt = m.sum(axis=1)
            x0 = np.where(m, xa, 0.0)
            y0 = np.where(m, xb, 0.0)
            cs = np.maximum(cnt, 1)[:, None]
            dx = np.where(m, xa - x0.sum(axis=1, keepdims=True) / cs, 0.0)
            dy = np.where(m, xb - y0.sum(axis=1, keepdims=True) / cs, 0.0)
            num = (dx * dy).sum(axis=1)
            den = np.sqrt((dx * dx).sum(axis=1) * (dy * dy).sum(axis=1))
            r = np.where((cnt >= 20) & (den > 1e-12), num / np.maximum(den, 1e-12), np.nan)
            return float(np.nanmean(r)) if np.isfinite(r).any() else 0.0

        clusters: list[tuple[int, str, list[str]]] = []
        results: list[GateResult] = []

        for idx, ctx in enumerate(contexts):
            fname = ctx.factor_name or f"factor_{idx}"
            best_cid = None
            best_rep = None
            best_c = 0.0
            for cid, (rep_idx, rep_name, _) in enumerate(clusters, start=1):
                c = abs(_pair_corr(ranked_panels[idx], ranked_panels[rep_idx]))
                if c > best_c:
                    best_c = c
                if c > self._max_corr and best_cid is None:
                    best_cid = cid
                    best_rep = rep_name

            if best_cid is not None:
                clusters[best_cid - 1][2].append(fname)
                is_rep = False
                cid_str = f"C{best_cid:02d}"
                passed = False
                warns = [f"与簇代表 {best_rep} 高度共线 (|rho|={best_c:.3f} > {self._max_corr})"]
            else:
                cid = len(clusters) + 1
                clusters.append((idx, fname, [fname]))
                is_rep = True
                cid_str = f"C{cid:02d}"
                passed = True
                warns = []

            results.append(
                GR(
                    gate_name=self.name,
                    passed=passed,
                    score=float(1.0 - best_c),
                    evidence={
                        "cluster_id": cid_str,
                        "is_cluster_rep": is_rep,
                        "max_corr_to_rep": round(float(best_c), 3),
                        "max_corr_threshold": self._max_corr,
                    },
                    warnings=warns,
                )
            )
        return results
