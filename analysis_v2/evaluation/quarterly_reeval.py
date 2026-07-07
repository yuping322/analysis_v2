"""QuarterlyFactorRefresh — 每季滚动窗口重新评估因子集。

设计目标：
  用滚动窗口代替固定全样本，每季度重新评估候选因子池，
  淘汰 IC 衰减 / 方向反转因子，纳入或加权新有效因子。

数据流：
  FactorCache (因子面板) → 每个因子独立评估 (滚动窗口 IC/IR)
  → 最近 N 个窗口的表现排序 → 输出推荐因子集 + 权重

用法:
    from analysis_v2.evaluation.quarterly_reeval import QuarterlyFactorRefresh

    refresh = QuarterlyFactorRefresh(
        candidate_factors=["pb_ratio", "pe_ratio", "dim_quality", ...],
        train_window=252,        # 每个滚动窗口训练天数 (~1年交易日)
        step=63,                 # 滚动步长 (~1季度)
        n_windows=8,             # 评估最近 N 个窗口
        top_k=10,                # 保留前 K 个因子
    )
    result = refresh.run(start="2020-01-01", end="2026-07-01")
    # result.scores:    {factor_name: WindowedScore}
    # result.rankings:  [(factor, score), ...]  (按总分降序)
    # result.selected:  [factor_name, ...]       (按权重筛选保留)

CLI 命令:
    analysis-v2 eval quarterly-refresh --help
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)

# ── 默认候选因子（已注册的有数据的常用因子） ──────────────
DEFAULT_CANDIDATES = [
    # 估值
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    # 质量
    "dim_quality", "defense_quality_raw", "yoy_roe", "roe_ttm",
    # 低波
    "liquidity_amihud", "defense_price_stability", "beta",
    # 动量
    "factor_momentum", "momentum_6m",
    # 量价
    "volatility_20d", "volume_amplitude_20d",
    # 流动
    "market_cap", "turnover_20d",
]

DEFAULT_QUARTER_WINDOW = 63   # ~1 季度交易日
DEFAULT_TRAIN_WINDOW = 252     # ~1 年交易日
DEFAULT_N_WINDOWS = 8          # 评估最近 8 个窗口 (=2年)
DEFAULT_TOP_K = 10            # 保留前 10 个因子


@dataclass
class WindowScore:
    """单个窗口的因子评估结果。"""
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
    """因子跨窗口的综合得分。"""
    factor_name: str
    window_scores: list[WindowScore] = field(default_factory=list)
    avg_ic: float = 0.0
    avg_ic_ir: float = 0.0
    avg_ls_sharpe: float = 0.0
    ic_consistency: float = 0.0   # IC 方向一致性（正天数占比）
    ic_decay: float = 0.0         # 最近窗口 vs 最早窗口 IC 差
    sharpe_decay: float = 0.0     # LS Sharpe 衰减
    composite_score: float = 0.0  # 合成总分
    n_windows: int = 0
    status: str = "active"        # active / decayed / reversed

    @property
    def stable(self) -> bool:
        """IC 方向稳定 + 无严重衰减；LS Sharpe 正值。"""
        if self.n_windows < 2:
            return False
        return (
            self.ic_consistency >= 0.6
            and self.avg_ls_sharpe > 0.3
            and self.sharpe_decay > -0.5
        )

    @property
    def decayed(self) -> bool:
        """最近窗口表现显著差于早期窗口。"""
        if self.n_windows < 2:
            return False
        return self.sharpe_decay < -1.0

    @property
    def reversed(self) -> bool:
        """方向反转：早期为正，近期为负。"""
        if self.n_windows < 2:
            return False
        if self.window_scores[0].ls_sharpe is None:
            return False
        # 后半窗口平均 vs 前半窗口平均
        mid = max(len(self.window_scores) // 2, 1)
        early = np.mean([s.ls_sharpe for s in self.window_scores[:mid] if s.ls_sharpe is not None])
        late = np.mean([s.ls_sharpe for s in self.window_scores[mid:] if s.ls_sharpe is not None])
        if np.isnan(early) or np.isnan(late):
            return False
        return early > 0.3 and late < -0.3


@dataclass
class QuarterlyResult:
    """季度滚动评估结果。"""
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
    """每季滚动窗口重新评估因子集。

    Args:
        candidate_factors: 候选因子列表，默认 DEFAULT_CANDIDATES
        train_window: 每个滚动窗口的训练天数
        step: 滚动步长（天），默认 63（~1季度）
        n_windows: 评估最近 N 个窗口
        top_k: 保留前 K 个因子
    """

    def __init__(
        self,
        candidate_factors: list[str] | None = None,
        train_window: int = DEFAULT_TRAIN_WINDOW,
        step: int = DEFAULT_QUARTER_WINDOW,
        n_windows: int | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_stocks: int = 30,
        min_train_days: int = 20,
    ):
        self.candidates = candidate_factors or list(DEFAULT_CANDIDATES)
        self.train_window = train_window
        self.step = step
        self.n_windows = n_windows
        self.top_k = top_k
        self.min_stocks = min_stocks
        self.min_train_days = min_train_days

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

    def run(
        self,
        start: str,
        end: str,
        returns: pd.DataFrame | None = None,
    ) -> QuarterlyResult:
        """运行季度滚动因子评估。

        Args:
            start: 数据起始日期
            end: 数据截止日期
            returns: 可选，预加载的 returns 面板。不传则自动从 FactorCache 加载。

        Returns:
            QuarterlyResult
        """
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
                {min(ret.index)},  # 去掉第一天（shift -1 无收益）
            )
        )

        actual_n_windows = self.n_windows or 1
        max_start = max(0, len(all_dates) - self.train_window)
        labels = []

        for factor_name in self.candidates:
            if factor_name not in panels:
                logger.debug("跳过缺失因子 %s", factor_name)
                continue

            fp = panels[factor_name]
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
                    train_factor, train_returns,
                    min_stocks=self.min_stocks,
                ).dropna()

                if len(ic_series) < self.min_train_days:
                    continue

                ic_arr = ic_series.values
                mean_ic = float(np.mean(ic_arr))
                std_ic = float(np.std(ic_arr))
                ic_ir_val = mean_ic / std_ic if std_ic > 0 else 0.0
                pos_rate = float((ic_arr > 0).mean())

                ws = WindowScore(
                    window_id=win_count + 1,
                    train_start=str(train_dates[0].strftime("%Y-%m-%d") if hasattr(train_dates[0], "strftime") else train_dates[0]),
                    train_end=str(train_dates[-1].strftime("%Y-%m-%d") if hasattr(train_dates[-1], "strftime") else train_dates[-1]),
                    mean_ic=round(mean_ic, 6),
                    ic_std=round(std_ic, 6),
                    ic_ir=round(ic_ir_val, 4),
                    ic_pos_rate=round(pos_rate, 4),
                    ls_sharpe=None,
                    n_days=len(ic_series),
                )
                wins.append(ws)
                win_count += 1

            if not wins:
                continue

            # LS Sharpe: 用多空模拟
            ls_sharpes = []
            for ws_i in wins:
                train_dates_i = all_dates[
                    max(0, (ws_i.window_id - 1) * self.step):
                    max(0, (ws_i.window_id - 1) * self.step) + self.train_window
                ]
                if len(train_dates_i) < 5:
                    ls_sharpes.append(None)
                    continue
                train_ret_i = ret.reindex(index=train_dates_i)
                train_fp_i = fp.reindex(index=train_dates_i)
                daily_ls = []
                for j in range(min(len(train_dates_i) - 1, 120)):
                    t = train_dates_i[j]
                    t1 = train_dates_i[j + 1]
                    factor_row = train_fp_i.loc[t].dropna()
                    ret_row = train_ret_i.loc[t1].dropna()
                    both = factor_row.index.intersection(ret_row.index)
                    if len(both) < self.min_stocks:
                        continue
                    fr, rr = factor_row.loc[both], ret_row.loc[both]
                    n = max(1, int(len(fr) * 0.2))
                    top = fr.nlargest(n).index
                    bottom = fr.nsmallest(n).index
                    daily_ls.append(float(rr.loc[top].mean() - rr.loc[bottom].mean()))

                if len(daily_ls) >= 5:
                    ls_arr = np.array(daily_ls)
                    sharpe = float(ls_arr.mean() / ls_arr.std() * np.sqrt(252)) if ls_arr.std() > 0 else 0.0
                    ls_sharpes.append(sharpe)
                else:
                    ls_sharpes.append(None)

            for ws_i, sh in zip(wins, ls_sharpes):
                ws_i.ls_sharpe = sh

            # 汇总指标
            avg_ic = np.mean([w.mean_ic for w in wins])
            avg_ic_ir = np.mean([w.ic_ir for w in wins if not np.isnan(w.ic_ir)])
            avg_ls_sharpe = np.mean([w.ls_sharpe for w in wins if w.ls_sharpe is not None])
            ic_consistency = np.mean([w.ic_pos_rate for w in wins])

            valid_sharpes = [w.ls_sharpe for w in wins if w.ls_sharpe is not None]
            ic_decay_val = wins[-1].mean_ic - wins[0].mean_ic if len(wins) >= 2 else 0.0
            sharpe_decay_val = (valid_sharpes[-1] - valid_sharpes[0]) if len(valid_sharpes) >= 2 else 0.0

            # 合成分数：IC_IR 稳定性 + LS Sharpe + 方向一致性
            # 权重: IC_IR 0.4 + avg_ic 0.2 + LS sharpe 0.2 + consistency 0.2
            composite = (
                0.4 * min(abs(avg_ic_ir), 3.0) / 3.0
                + 0.2 * (avg_ic * 20 if not np.isnan(avg_ic) else 0.0)
                + 0.2 * max(0, min(avg_ls_sharpe, 3.0)) / 3.0
                + 0.2 * max(0, ic_consistency)
            )
            composite = round(composite, 4)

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
            wd.status = "decayed" if wd.decayed else ("reversed" if wd.reversed else "active")
            scores[factor_name] = wd

        if labels:
            self.window_labels = labels

        rankings = sorted(
            [(n, s.composite_score) for n, s in scores.items()],
            key=lambda x: -x[1],
        )

        selected = [n for n, _ in rankings[:self.top_k]]
        excluded = [n for n in scores if (
            scores[n].status in ("decayed", "reversed") or scores[n].composite_score <= 0
        )]

        weights = self._calc_weights(scores, selected)

        total_stable = sum(1 for s in scores.values() if s.stable)
        total_decayed = sum(1 for s in scores.values() if s.decayed)
        total_reversed = sum(1 for s in scores.values() if s.reversed)

        return QuarterlyResult(
            candidates=self.candidates,
            scores=scores,
            rankings=rankings,
            selected=selected,
            excluded=excluded,
            weights=weights,
            n_windows=max((len(s.window_scores) for s in scores.values()), default=0),
            window_labels=[s.window_scores[0].train_start.split("-")[0] + f"Q{(int(s.window_scores[0].train_start.split(\"-\")[1])+2)//3}" if s.window_scores else "" for s in scores.values()],
            total_stable=total_stable,
            total_decayed=total_decayed,
            total_reversed=total_reversed,
        )

    @staticmethod
    def _calc_weights(
        scores: dict[str, WindowedScore],
        selected: list[str],
    ) -> dict[str, float]:
        """按 composite_score 比例分配权重。"""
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
    """便捷函数：单次季度因子滚动评估。

    Args:
        candidates: 候选因子列表
        start: 起始日期
        end: 截止日期（默认今天）
        **kwargs: 传给 QuarterlyFactorRefresh 的参数

    Returns:
        QuarterlyResult
    """
    if end is None:
        from datetime import datetime

        end = datetime.now().strftime("%Y-%m-%d")

    refresh = QuarterlyFactorRefresh(candidate_factors=candidates, **kwargs)
    return refresh.run(start=start, end=end)


def report(result: QuarterlyResult) -> str:
    """生成人类可读的评估报告。"""
    if not result.scores:
        return "## 季度滚动评估结果\n\n无有效因子数据。"

    lines = [f"## 季度滚动因子评估报告"]
    lines.append(f"")
    lines.append(f"候选因子: {len(result.candidates)} | "
                  f"滚动窗口: {result.n_windows} 个 | "
                  f"step: {DEFAULT_QUARTER_WINDOW}d")
    lines.append(f"")
    lines.append(f"| 状态 | 数量 |")
    lines.append(f"|---|---|")
    lines.append(f"| 稳定 (active) | {result.total_stable} |")
    lines.append(f"| 衰减 (decayed) | {result.total_decayed} |")
    lines.append(f"| 反转 (reversed) | {result.total_reversed} |")
    lines.append(f"| 排除 (excluded) | {len(result.excluded)} |")
    lines.append(f"")
    lines.append(f"### 入选因子排名")
    lines.append(f"")
    lines.append(f"| 排名 | 因子 | 总分 | avg_IC | avg_IC_IR | avg_LS_Sharpe | IC一致性 | IC衰减 | 状态 |")
    lines.append(f"|---|---|---|---|---|---|---|---|---|")

    for rank, (name, _) in enumerate(result.rankings, 1):
        s = result.scores.get(name)
        if s is None:
            continue
        status_mark = {"active": "✅", "decayed": "⚠️", "reversed": "❌"}.get(s.status, "—")
        lines.append(
            f"| {rank} | `{name}` | {s.composite_score:.4f} | "
            f"{s.avg_ic:+.4f} | {s.avg_ic_ir:+.2f} | "
            f"{s.avg_ls_sharpe:+.2f} | {s.ic_consistency:.0%} | "
            f"{s.ic_decay:+.4f} | {status_mark} |"
        )

    if result.weights:
        lines.append(f"")
        lines.append(f"### 推荐权重")
        for name, w in sorted(result.weights.items(), key=lambda x: -x[1]):
            lines.append(f"- `{name}`: {w:.1%}")

    return "\n".join(lines)
