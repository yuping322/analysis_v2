"""Walk-forward v2 — 命名窗口 + 跨策略聚合。

扩展 walk_forward.py 以支持:
  1. RegimeWindow: 具名窗口 (2022crash, 2022bear, ...)
  2. WalkForwardRunnerV2: 跨策略矩阵聚合
  3. BetaAlphaStrategy: 双层 ETF↔股票回测
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.run_context import get_run_context

logger = logging.getLogger(__name__)


@dataclass
class RegimeWindow:
    """具名回测窗口，替代 walk_forward.py 的等分窗口。"""
    name: str
    train_start: str
    train_end: str
    test_start: str
    test_end: str

    @classmethod
    def from_preset(cls, name: str = "8_regime") -> list[RegimeWindow]:
        """预置 8 个具名窗口（覆盖不同市场状态）。"""
        presets = {
            "8_regime": [
                RegimeWindow("w1_2022crash",  "2020-06-01", "2021-12-31", "2022-01-01", "2022-12-31"),
                RegimeWindow("w2_2022bear",   "2021-01-01", "2022-06-30", "2022-07-01", "2023-06-30"),
                RegimeWindow("w3_2023bottom", "2021-06-01", "2022-12-31", "2023-01-01", "2023-12-31"),
                RegimeWindow("w4_2024recovery","2022-06-01", "2023-12-31", "2024-01-01", "2024-12-31"),
                RegimeWindow("w5_2024rally",  "2022-12-01", "2024-06-30", "2024-07-01", "2025-06-30"),
                RegimeWindow("w6_2025",       "2023-06-01", "2024-12-31", "2025-01-01", "2025-12-31"),
                RegimeWindow("w7_2025-2026",  "2024-01-01", "2025-06-30", "2025-07-01", "2026-06-30"),
                RegimeWindow("w8_latest",     "2024-06-01", "2025-12-31", "2026-01-01", "2026-12-31"),
            ],
        }
        return presets.get(name, [])


@dataclass
class WalkForwardResultV2:
    """增强版 walkforward 结果，支持多策略矩阵。"""
    per_strategy: dict[str, list[dict]] = field(default_factory=dict)
    cross_strategy_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    run_id: str = ""
    output_dir: str = ""


class WalkForwardRunnerV2:
    """Walkforward v2: 命名窗口 + 跨策略聚合。

    用法:
        runner = WalkForwardRunnerV2()
        result = runner.run(
            backtest_fn=my_backtest,
            strategies={"beta": cfg1, "alpha": cfg2, "full": cfg3},
            windows=RegimeWindow.from_preset("8_regime"),
        )
    """

    def run(
        self,
        backtest_fn,
        strategies: dict[str, Any],
        windows: list[RegimeWindow],
        **kwargs,
    ) -> WalkForwardResultV2:
        ctx = get_run_context()
        run_id = f"walkforward_v2_{len(windows)}w_{len(strategies)}s"
        out_dir = ctx.output_dir(TEMP_DIR / "research") / run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        per_strategy: dict[str, list[dict]] = {}
        matrix_rows: list[dict] = []

        for strat_name, strat_cfg in strategies.items():
            window_results = []
            for w in windows:
                try:
                    tr = backtest_fn(
                        window=w, config=strat_cfg, **kwargs
                    )
                    result = {
                        "window": w.name,
                        "train_start": w.train_start,
                        "train_end": w.train_end,
                        "test_start": w.test_start,
                        "test_end": w.test_end,
                        "oos_sharpe": getattr(tr, "sharpe_ratio", 0),
                        "oos_return": getattr(tr, "annual_return", 0),
                        "oos_mdd": getattr(tr, "max_drawdown", 0),
                    }
                    window_results.append(result)
                except Exception as e:
                    logger.warning("Window %s failed for %s: %s", w.name, strat_name, e)
                    continue

            per_strategy[strat_name] = window_results

            oos_sharpes = [r["oos_sharpe"] for r in window_results if r["oos_sharpe"] is not None]
            oos_returns = [r["oos_return"] for r in window_results if r["oos_return"] is not None]

            matrix_rows.append({
                "strategy": strat_name,
                "avg_oos_sharpe": float(np.mean(oos_sharpes)) if oos_sharpes else 0.0,
                "std_oos_sharpe": float(np.std(oos_sharpes)) if len(oos_sharpes) > 1 else 0.0,
                "avg_oos_return": float(np.mean(oos_returns)) if oos_returns else 0.0,
                "win_rate": sum(1 for s in oos_sharpes if s > 0) / max(len(oos_sharpes), 1),
                "n_windows": len(window_results),
            })

        matrix = pd.DataFrame(matrix_rows) if matrix_rows else pd.DataFrame()
        self._save(out_dir, run_id, per_strategy, matrix)
        return WalkForwardResultV2(
            per_strategy=per_strategy,
            cross_strategy_matrix=matrix,
            run_id=run_id,
            output_dir=str(out_dir),
        )

    @staticmethod
    def _save(
        out_dir: Path,
        run_id: str,
        per_strategy: dict,
        matrix: pd.DataFrame,
    ) -> None:
        summary = {
            "run_id": run_id,
            "n_strategies": len(per_strategy),
            "strategies": list(per_strategy.keys()),
        }
        (out_dir / "result.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not matrix.empty:
            matrix.to_parquet(out_dir / "cross_strategy_matrix.parquet", index=False)

        report = [f"# Walk-Forward V2 Report", "", f"**Run ID:** {run_id}", ""]
        report.append("## 跨策略汇总")
        if not matrix.empty:
            report.append(matrix.to_markdown(index=False))
        (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
