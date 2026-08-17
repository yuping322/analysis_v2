"""QuarterlyFactorRefresh — 每季滚动窗口重新评估因子集。

设计目标：
  用滚动窗口代替固定全样本，每季度重新评估候选因子池，
  淘汰 IC 衰减 / 方向反转因子，纳入或加权新有效因子。

数据流：
  FactorCache (因子面板) -> 每个因子独立评估 (滚动窗口 IC/IR)
  -> 最近 N 个窗口的表现排序 -> 输出推荐因子集 + 权重

用法:
    from analysis_v2.evaluation.statistics.quarterly_reeval import QuarterlyFactorRefresh

    refresh = QuarterlyFactorRefresh(
        candidate_factors=["pb_ratio", "pe_ratio", "dim_quality", ...],
        train_window=252,
        step=63,
        n_windows=8,
        top_k=10,
    )
    result = refresh.run(start="2020-01-01", end="2026-07-01")
    # result.scores:    {factor_name: WindowedScore}
    # result.rankings:  [(factor, score), ...]
    # result.selected:  [factor_name, ...]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)

DEFAULT_CANDIDATES = [
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
    "dim_quality",
    "defense_quality_raw",
    "yoy_roe",
    "roe_ttm",
    "liquidity_amihud",
    "defense_price_stability",
    "beta",
    "factor_momentum",
    "momentum_6m",
    "volatility_20d",
    "volume_amplitude_20d",
    "market_cap",
    "turnover_20d",
]

DEFAULT_QUARTER_WINDOW = 63
DEFAULT_TRAIN_WINDOW = 252
DEFAULT_TOP_K = 10


@dataclass
class WindowScore:
    window_id: int
    train_start: str
    train_end: str
    mean_ic: float
    ic_std: float
    ic_ir: float
    ic_pos_rate: float
    ls_sharpe: float | None
    n_days: int


@dataclass
class WindowedScore:
    factor_name: str
    window_scores: list[WindowScore] = field(default_factory=list)
    avg_ic: float = 0.0
    avg_ic_ir: float = 0.0
    avg_ls_sharpe: float = 0.0
    ic_consistency: float = 0.0
    ic_decay: float = 0.0
    sharpe_decay: float = 0.0
    composite_score: float = 0.0
    n_windows: int = 0
    status: str = "active"

    @property
    def stable(self) -> bool:
        if self.n_windows < 2:
            return False
        return (
            self.ic_consistency >= 0.6
            and self.avg_ls_sharpe > 0.3
            and self.sharpe_decay > -0.5
        )

    @property
    def decayed(self) -> bool:
        if self.n_windows < 2:
            return False
        return self.sharpe_decay < -1.0

    @property
    def reversed(self) -> bool:
        if self.n_windows < 2 or len(self.window_scores) < 2:
            return False
        if self.window_scores[0].ls_sharpe is None:
            return False
        mid = max(len(self.window_scores) // 2, 1)
        early = np.mean(
            [s.ls_sharpe for s in self.window_scores[:mid] if s.ls_sharpe is not None]
        )
        late = np.mean(
            [s.ls_sharpe for s in self.window_scores[mid:] if s.ls_sharpe is not None]
        )
        if np.isnan(early) or np.isnan(late):
            return False
        return early > 0.3 and late < -0.3


@dataclass
class QuarterlyResult:
    candidates: list[str]
    scores: dict[str, WindowedScore] = field(default_factory=dict)
    rankings: list[tuple[str, float]] = field(default_factory=list)
    selected: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=dict)
    n_windows: int = 0
    window_labels: list[str] = field(default_factory=list)
    total_stable: int = 0
    total_decayed: int = 0
    total_reversed: int = 0


class QuarterlyFactorRefresh:
    """每季滚动窗口重新评估因子集。"""

    def __init__(self, *, min_stocks: int = 30, **kwargs: Any):
        self.candidates = kwargs.get("candidate_factors") or list(DEFAULT_CANDIDATES)
        self.train_window = kwargs.get("train_window", DEFAULT_TRAIN_WINDOW)
        self.step = kwargs.get("step", DEFAULT_QUARTER_WINDOW)
        self.n_windows = kwargs.get("n_windows")
        self.top_k = kwargs.get("top_k", DEFAULT_TOP_K)
        self.min_stocks = min_stocks
        self.min_train_days = kwargs.get("min_train_days", 20)

    @staticmethod
    def _fmt_date(d) -> str:
        return d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)

    @staticmethod
    def _make_window_labels(scores: dict[str, WindowedScore]) -> list[str]:
        labels = []
        for s in scores.values():
            if s.window_scores:
                parts = s.window_scores[0].train_start.split("-")
                q_num = (int(parts[1]) + 2) // 3
                labels.append(f"{parts[0]}Q{q_num}")
            else:
                labels.append("")
        return labels

    @staticmethod
    def _compute_window_ls(
        fp: pd.DataFrame,
        ret: pd.DataFrame,
        train_dates: list,
        min_stocks: int,
    ) -> float | None:
        dt_slice = train_dates[: min(len(train_dates) - 1, 120)]
        daily_ls = []
        for j in range(len(dt_slice) - 1):
            t = dt_slice[j]
            t1 = dt_slice[j + 1]
            factor_row = fp.loc[t].dropna()
            ret_row = ret.loc[t1].dropna()
            both = factor_row.index.intersection(ret_row.index)
            if len(both) < min_stocks:
                continue
            frr, rr = factor_row.loc[both], ret_row.loc[both]
            n_top = max(1, int(len(frr) * 0.2))
            top = frr.nlargest(n_top).index
            bottom = frr.nsmallest(n_top).index
            daily_ls.append(float(rr.loc[top].mean() - rr.loc[bottom].mean()))
        if len(daily_ls) < 5:
            return None
        arr = np.array(daily_ls)
        if arr.std() <= 0:
            return 0.0
        return float(arr.mean() / arr.std() * np.sqrt(252))

    def _eval_one_factor(
        self,
        fp: pd.DataFrame,
        ret: pd.DataFrame,
        all_dates: list,
    ) -> list[WindowScore]:
        max_start = max(0, len(all_dates) - self.train_window)
        actual_n_windows = self.n_windows or 1
        wins: list[WindowScore] = []
        win_count = 0

        for start_idx in range(0, max_start, self.step):
            if win_count >= actual_n_windows:
                break
            train_end_i = start_idx + self.train_window
            if train_end_i > len(all_dates):
                break
            train_dates = all_dates[start_idx:train_end_i]
            if len(train_dates) < self.min_train_days:
                continue

            train_returns = ret.reindex(index=train_dates)
            train_factor = fp.reindex(index=train_dates)
            ic_series = cross_sectional_ic(
                train_factor,
                train_returns,
                min_stocks=self.min_stocks,
            ).dropna()
            if len(ic_series) < self.min_train_days:
                continue

            ic_arr = ic_series.values
            mean_ic = float(np.mean(ic_arr))
            std_ic = float(np.std(ic_arr))
            ic_ir_val = mean_ic / std_ic if std_ic > 0 else 0.0
            pos_rate = float((ic_arr > 0).mean())

            ls_sh = self._compute_window_ls(fp, ret, train_dates, self.min_stocks)

            wins.append(
                WindowScore(
                    window_id=win_count + 1,
                    train_start=self._fmt_date(train_dates[0]),
                    train_end=self._fmt_date(train_dates[-1]),
                    mean_ic=round(mean_ic, 6),
                    ic_std=round(std_ic, 6),
                    ic_ir=round(ic_ir_val, 4),
                    ic_pos_rate=round(pos_rate, 4),
                    ls_sharpe=ls_sh,
                    n_days=len(ic_series),
                )
            )
            win_count += 1
        return wins

    def run(
        self,
        start: str,
        end: str,
        returns: pd.DataFrame | None = None,
    ) -> QuarterlyResult:
        """运行季度滚动因子评估。"""
        cache = FactorCache()
        done = cache.with_returns(self.candidates, start, end)
        panels, ret = done

        scores: dict[str, WindowedScore] = {}
        all_dates = sorted(
            set.difference(
                set.intersection(
                    *[set(panels[n].index) for n in self.candidates if n in panels],
                    set(ret.index),
                ),
                {min(ret.index)},
            )
        )

        for factor_name in self.candidates:
            if factor_name not in panels:
                continue
            wins = self._eval_one_factor(panels[factor_name], ret, all_dates)
            if not wins:
                continue

            avg_ic = float(np.mean([w.mean_ic for w in wins]))
            avg_ic_ir = float(np.mean([w.ic_ir for w in wins if not np.isnan(w.ic_ir)]))
            avg_ls_sharpe = float(
                np.mean([w.ls_sharpe for w in wins if w.ls_sharpe is not None])
            )
            ic_consistency = float(np.mean([w.ic_pos_rate for w in wins]))
            valid_sharpes = [w.ls_sharpe for w in wins if w.ls_sharpe is not None]
            ic_decay_val = wins[-1].mean_ic - wins[0].mean_ic if len(wins) >= 2 else 0.0
            sharpe_decay_val = (
                (valid_sharpes[-1] - valid_sharpes[0])
                if len(valid_sharpes) >= 2
                else 0.0
            )

            composite = round(
                0.4 * min(abs(avg_ic_ir), 3.0) / 3.0
                + 0.2 * (avg_ic * 20 if not np.isnan(avg_ic) else 0.0)
                + 0.2 * max(0, min(avg_ls_sharpe, 3.0)) / 3.0
                + 0.2 * max(0, ic_consistency),
                4,
            )

            wd = WindowedScore(
                factor_name=factor_name,
                window_scores=wins,
                avg_ic=round(float(avg_ic), 6),
                avg_ic_ir=round(float(avg_ic_ir), 4),
                avg_ls_sharpe=round(float(avg_ls_sharpe), 4),
                ic_consistency=round(float(ic_consistency), 4),
                ic_decay=round(float(ic_decay_val), 6),
                sharpe_decay=round(float(sharpe_decay_val), 4),
                composite_score=composite,
                n_windows=len(wins),
            )
            wd.status = (
                "decayed" if wd.decayed else ("reversed" if wd.reversed else "active")
            )
            scores[factor_name] = wd

        rankings = sorted(
            [(n, s.composite_score) for n, s in scores.items()],
            key=lambda x: -x[1],
        )

        selected = [n for n, _ in rankings[: self.top_k]]
        excluded = [
            n
            for n in scores
            if (
                scores[n].status in ("decayed", "reversed")
                or scores[n].composite_score <= 0
            )
        ]
        weights = self._calc_weights(scores, selected)

        return QuarterlyResult(
            candidates=self.candidates,
            scores=scores,
            rankings=rankings,
            selected=selected,
            excluded=excluded,
            weights=weights,
            n_windows=max((len(s.window_scores) for s in scores.values()), default=0),
            window_labels=self._make_window_labels(scores),
            total_stable=sum(1 for s in scores.values() if s.stable),
            total_decayed=sum(1 for s in scores.values() if s.decayed),
            total_reversed=sum(1 for s in scores.values() if s.reversed),
        )

    @staticmethod
    def _calc_weights(
        scores: dict[str, WindowedScore],
        selected: list[str],
    ) -> dict[str, float]:
        filtered = [(n, scores[n].composite_score) for n in selected if n in scores]
        if not filtered:
            return {}
        total = sum(s for _, s in filtered)
        if total <= 0:
            n = len(filtered)
            return {n: round(1.0 / n, 4) for n, _ in filtered}
        w = {n: round(max(s, 0) / total, 4) for n, s in filtered}
        total_w = sum(w.values())
        if total_w > 0:
            w = {k: round(v / total_w, 4) for k, v in w.items()}
        return w


def compute_quarterly_refresh(
    candidates: list[str] | None = None,
    start: str = "2020-01-01",
    end: str | None = None,
    **kwargs: Any,
) -> QuarterlyResult:
    """便捷函数：单次季度因子滚动评估。"""
    if end is None:
        end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    refresh = QuarterlyFactorRefresh(candidate_factors=candidates, **kwargs)
    return refresh.run(start=start, end=end)


def report(result: QuarterlyResult) -> str:
    """生成人类可读的评估报告。"""
    if not result.scores:
        return "## 季度滚动评估结果\n\n无有效因子数据。"

    lines = [
        "## 季度滚动因子评估报告",
        "",
        f"候选因子: {len(result.candidates)} | "
        f"滚动窗口: {result.n_windows} 个 | "
        f"step: {DEFAULT_QUARTER_WINDOW}d",
        "",
        "| 状态 | 数量 |",
        "|---|---|",
        f"| 稳定 (active) | {result.total_stable} |",
        f"| 衰减 (decayed) | {result.total_decayed} |",
        f"| 反转 (reversed) | {result.total_reversed} |",
        f"| 排除 (excluded) | {len(result.excluded)} |",
        "",
        "### 入选因子排名",
        "",
        "| 排名 | 因子 | 总分 | avg_IC | avg_IC_IR | avg_LS_Sharpe | IC一致性 | IC衰减 | 状态 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for rank, (name, _) in enumerate(result.rankings, 1):
        s = result.scores.get(name)
        if s is None:
            continue
        status_mark = {"active": "Y", "decayed": "D", "reversed": "R"}.get(
            s.status, "?"
        )
        lines.append(
            f"| {rank} | `{name}` | {s.composite_score:.4f} | "
            f"{s.avg_ic:+.4f} | {s.avg_ic_ir:+.2f} | "
            f"{s.avg_ls_sharpe:+.2f} | {s.ic_consistency:.0%} | "
            f"{s.ic_decay:+.4f} | {status_mark} |"
        )

    if result.weights:
        lines.extend(["", "### 推荐权重"])
        for name, w in sorted(result.weights.items(), key=lambda x: -x[1]):
            lines.append(f"- `{name}`: {w:.1%}")

    return "\n".join(lines)
