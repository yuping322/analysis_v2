"""Research report charts — score bars, grade distribution, Sharpe comparison, strategy status.
Supports both Plotly (default) and Matplotlib backends via the engine parameter.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # 同 factor_ic.py：可选依赖运行时懒加载，标注需要名字可解析。
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go

_GRADE_COLORS = {
    "A": "#10b981",
    "B": "#2563eb",
    "C": "#f59e0b",
    "D": "#ef4444",
}

_COLOR_PALETTE = [
    "#2563eb",
    "#10b981",
    "#f59e0b",
    "#ef4444",
    "#8b5cf6",
    "#06b6d4",
    "#ec4899",
    "#84cc16",
    "#f97316",
    "#6366f1",
    "#14b8a6",
    "#e11d48",
    "#a855f7",
]

_BG_COLOR = "#ffffff"
_GRID_COLOR = "#f1f5f9"
_TEXT_COLOR = "#334155"
_MUTED_COLOR = "#94a3b8"

_PASS_COLOR = "#10b981"
_WARN_COLOR = "#f59e0b"
_FAIL_COLOR = "#ef4444"
_NA_COLOR = "#94a3b8"


def _empty_figure(
    engine: str = "plotly", message: str = "No data available"
) -> go.Figure | plt.Figure:
    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
        )
        fig.update_layout(template="plotly_white")
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    return fig


def _apply_layout_plotly(fig, title="", width=None, height=None):
    from analysis_v2.visualization.theme import (
        FONT_AXIS_TITLE_SIZE,
        FONT_FAMILY,
        FONT_LEGEND_SIZE,
        FONT_TICK_SIZE,
        FONT_TITLE_SIZE,
        MARGIN,
        TEMPLATE,
    )

    fig.update_layout(
        title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
        font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
        margin=MARGIN,
        template=TEMPLATE,
        width=width,
        height=height,
        legend={"font": {"size": FONT_LEGEND_SIZE}},
    )
    fig.update_xaxes(
        title_font={"size": FONT_AXIS_TITLE_SIZE},
        tickfont={"size": FONT_TICK_SIZE},
    )
    fig.update_yaxes(
        title_font={"size": FONT_AXIS_TITLE_SIZE},
        tickfont={"size": FONT_TICK_SIZE},
    )
    return fig


def _style_mpl_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(_BG_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_GRID_COLOR)
    ax.spines["bottom"].set_color(_GRID_COLOR)
    ax.tick_params(colors=_TEXT_COLOR, labelsize=9)
    if title:
        ax.set_title(
            title, fontsize=13, fontweight="600", color="#1e293b", pad=12, loc="left"
        )
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=_MUTED_COLOR)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=_MUTED_COLOR)
    ax.grid(axis="y", color=_GRID_COLOR, linewidth=0.8, alpha=0.7)


def _get_grade_color(grade: str) -> str:
    g = re.sub(r"\*", "", grade)
    for key, color in _GRADE_COLORS.items():
        if key in g:
            return color
    return _GRADE_COLORS["D"]


# ---------------------------------------------------------------------------
# 1. plot_score_bar — Horizontal bar chart of factor scores by grade
# ---------------------------------------------------------------------------


def plot_score_bar(
    factors: list[dict],
    engine: str = "plotly",
    title: str = "因子评分排行",
    figsize: tuple = (7, 3.5),
) -> go.Figure | plt.Figure:
    if not factors:
        return _empty_figure(engine, "No factor data")

    factors = sorted(factors, key=lambda f: f["score"])
    names = [f["name"] for f in factors]
    scores = [f["score"] for f in factors]
    grade_colors = [_get_grade_color(f.get("grade", "")) for f in factors]
    grade_labels = [re.sub(r"\*", "", f.get("grade", "")) for f in factors]

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=scores,
                y=names,
                orientation="h",
                marker_color=grade_colors,
                text=[
                    f"{s:.0f} ({g})" if g else f"{s:.0f}"
                    for s, g in zip(scores, grade_labels, strict=False)
                ],
                textposition="outside",
            )
        )
        fig.update_xaxes(range=[0, 100], title_text="综合评分 (0-100)")
        fig.update_yaxes(title_text="")

        for g, color in _GRADE_COLORS.items():
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    marker={"color": color, "size": 10},
                    name=f"{g} 级",
                    showlegend=True,
                )
            )

        _apply_layout_plotly(fig, title=title)
        fig.update_layout(
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
            },
            barmode="overlay",
        )
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(figsize[0], max(figsize[1], len(factors) * 0.38)))
    fig.set_facecolor(_BG_COLOR)

    bars = ax.barh(
        range(len(names)), scores, color=grade_colors, height=0.65, edgecolor="none"
    )
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10, color=_TEXT_COLOR)
    ax.set_xlim(0, 100)

    for bar, score, grade in zip(bars, scores, grade_labels, strict=False):
        ax.text(
            score + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.0f} ({grade})" if grade else f"{score:.0f}",
            va="center",
            fontsize=9,
            color=_TEXT_COLOR,
            fontweight="500",
        )

    _style_mpl_ax(ax, title, xlabel="综合评分 (0-100)")
    ax.set_xlabel("综合评分 (0-100)", fontsize=9, color=_MUTED_COLOR)

    legend_items = [
        Patch(facecolor=color, label=f"{g} 级") for g, color in _GRADE_COLORS.items()
    ]
    ax.legend(
        handles=legend_items, loc="lower right", fontsize=8, frameon=False, ncol=4
    )

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. plot_grade_pie — Pie/donut chart of factor category distribution
# ---------------------------------------------------------------------------


def plot_grade_pie(
    factors: list[dict],
    engine: str = "plotly",
    title: str = "因子类别分布",
    figsize: tuple = (4.5, 3.5),
) -> go.Figure | plt.Figure:
    if not factors:
        return _empty_figure(engine, "No factor data")

    cats: dict[str, int] = {}
    for f in factors:
        c = f.get("category", "其他")
        cats[c] = cats.get(c, 0) + 1

    labels = list(cats.keys())
    sizes = list(cats.values())
    colors = _COLOR_PALETTE[: len(labels)]

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure(
            go.Pie(
                labels=labels,
                values=sizes,
                hole=0.4,
                marker={"colors": colors},
                textinfo="label+percent",
                textposition="outside",
                hovertemplate="%{label}: %{value} (%{percent})",
            )
        )
        _apply_layout_plotly(fig, title=title)
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    fig.set_facecolor(_BG_COLOR)

    _wedges, _texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct="%1.0f%%",
        startangle=90,
        pctdistance=0.75,
        textprops={"fontsize": 10, "color": _TEXT_COLOR},
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_color("#fff")
        t.set_fontweight("600")

    ax.set_title(title, fontsize=13, fontweight="600", color="#1e293b", pad=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. plot_grade_summary — Grouped bar chart of A/B/C/D grade distribution
# ---------------------------------------------------------------------------


def plot_grade_summary(
    factors: list[dict],
    engine: str = "plotly",
    title: str = "因子等级分布",
    figsize: tuple = (6, 4),
) -> go.Figure | plt.Figure:
    if not factors:
        return _empty_figure(engine, "No factor data")

    grades_count: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0}
    for f in factors:
        g = re.sub(r"\*", "", f.get("grade", ""))
        if g in grades_count:
            grades_count[g] += 1

    grade_labels = list(grades_count.keys())
    counts = list(grades_count.values())
    bar_colors = [_GRADE_COLORS[g] for g in grade_labels]

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=grade_labels,
                y=counts,
                marker_color=bar_colors,
                text=counts,
                textposition="outside",
                hovertemplate="等级 %{x}: %{y} 个因子",
            )
        )
        _apply_layout_plotly(fig, title=title)
        fig.update_xaxes(title_text="等级")
        fig.update_yaxes(title_text="因子数量", dtick=1)
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    fig.set_facecolor(_BG_COLOR)

    bars = ax.bar(grade_labels, counts, color=bar_colors, width=0.55, edgecolor="none")

    for bar, count in zip(bars, counts, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.1,
            str(count),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="600",
            color=_TEXT_COLOR,
        )

    _style_mpl_ax(ax, title, xlabel="等级", ylabel="因子数量")
    ax.set_xlabel("等级", fontsize=9, color=_MUTED_COLOR)
    ax.set_ylabel("因子数量", fontsize=9, color=_MUTED_COLOR)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. plot_sharpe_comparison — Horizontal bar of Sharpe ratios with ref overlay
# ---------------------------------------------------------------------------


def plot_sharpe_comparison(
    strategies: list[dict],
    engine: str = "plotly",
    title: str = "各策略 Sharpe 对比",
    figsize: tuple = (8, 10),
) -> go.Figure | plt.Figure:
    if not strategies:
        return _empty_figure(engine, "No strategy data")

    valid = [s for s in strategies if s.get("actual_sharpe") is not None]
    if not valid:
        return _empty_figure(engine, "No strategies with actual Sharpe data")

    valid = sorted(
        valid, key=lambda s: s["actual_sharpe"]
    )  # ascending for horizontal (bottom=lowest)
    names = [s["name"] for s in valid]
    actual = [s["actual_sharpe"] for s in valid]
    ref = []
    for s in valid:
        r = s.get("ref_sharpe")
        if isinstance(r, (int, float)):
            ref.append(r)
        else:
            ref.append(None)

    y_pos = list(range(len(names)))

    def _sharpe_color(val):
        if val >= 2:
            return "#f59e0b"
        if val > 0:
            return "#2563eb"
        return "#ef4444"

    bar_colors = [_sharpe_color(v) for v in actual]

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=actual,
                y=names,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:+.3f}" for v in actual],
                textposition="outside",
                name="实测 Sharpe",
            )
        )

        ref_x = [r if r is not None else None for r in ref]
        fig.add_trace(
            go.Scatter(
                x=ref_x,
                y=y_pos,
                mode="markers",
                marker={"symbol": "diamond", "size": 10, "color": "#1e293b"},
                name="参考 Sharpe",
            )
        )

        _apply_layout_plotly(fig, title=title)
        fig.update_xaxes(title_text="Sharpe Ratio")
        fig.update_yaxes(title_text="")
        fig.update_layout(
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "right",
                "x": 1,
            }
        )
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    fig.set_facecolor(_BG_COLOR)

    bars = ax.barh(y_pos, actual, color=bar_colors, height=0.65, edgecolor="none")

    ref_y = [y for y, r in zip(y_pos, ref, strict=False) if r is not None]
    ref_x = [r for r in ref if r is not None]
    if ref_x:
        ax.scatter(
            ref_x,
            ref_y,
            marker="D",
            s=50,
            color="#1e293b",
            zorder=5,
            label="参考 Sharpe",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9, color=_TEXT_COLOR)

    for bar, val in zip(bars, actual, strict=False):
        ax.text(
            bar.get_width() + (0.02 if val >= 0 else -0.15),
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            fontsize=8,
            color=_TEXT_COLOR,
            fontweight="500",
        )

    ax.axvline(x=0, color=_GRID_COLOR, linewidth=0.8)
    _style_mpl_ax(ax, title, xlabel="Sharpe Ratio")
    ax.set_xlabel("Sharpe Ratio", fontsize=9, color=_MUTED_COLOR)
    ax.set_ylabel("")
    if ref_x:
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 5. plot_ref_vs_actual — Scatter: reference Sharpe vs actual Sharpe
# ---------------------------------------------------------------------------


def plot_ref_vs_actual(
    strategies: list[dict],
    engine: str = "plotly",
    title: str = "实测 vs 参考 Sharpe",
    figsize: tuple = (8, 6),
) -> go.Figure | plt.Figure:
    if not strategies:
        return _empty_figure(engine, "No strategy data")

    valid = [
        s
        for s in strategies
        if s.get("actual_sharpe") is not None
        and isinstance(s.get("ref_sharpe"), (int, float))
    ]
    if not valid:
        return _empty_figure(engine, "No strategies with both ref and actual Sharpe")

    ref_vals = [s["ref_sharpe"] for s in valid]
    act_vals = [s["actual_sharpe"] for s in valid]
    names = [s["name"] for s in valid]

    def _match_color(match):
        if match == "✅":
            return _PASS_COLOR
        if match == "⚠️":
            return _WARN_COLOR
        if match == "❌":
            return _FAIL_COLOR
        return _NA_COLOR

    scatter_colors = [_match_color(s.get("match", "")) for s in valid]

    all_vals = ref_vals + act_vals
    min_val = min(all_vals) - 0.1
    max_val = max(all_vals) + 0.1
    line_vals = [min_val, max_val]

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=ref_vals,
                y=act_vals,
                mode="markers",
                marker={
                    "color": scatter_colors,
                    "size": 8,
                    "line": {"width": 1, "color": "#fff"},
                },
                text=names,
                hovertemplate="%{text}<br>参考: %{x:.3f}<br>实测: %{y:.3f}",
                name="策略",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=line_vals,
                y=line_vals,
                mode="lines",
                line={"color": _MUTED_COLOR, "width": 1, "dash": "dash"},
                name="y=x",
                showlegend=True,
            )
        )

        _apply_layout_plotly(fig, title=title)
        fig.update_xaxes(title_text="参考 Sharpe")
        fig.update_yaxes(title_text="实测 Sharpe")
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    fig.set_facecolor(_BG_COLOR)

    ax.scatter(
        ref_vals,
        act_vals,
        c=scatter_colors,
        s=50,
        edgecolors="#fff",
        linewidths=0.5,
        zorder=3,
    )

    ax.plot(
        line_vals,
        line_vals,
        color=_MUTED_COLOR,
        linestyle="--",
        linewidth=1,
        label="y=x",
    )

    for name, rx, axv in zip(names, ref_vals, act_vals, strict=False):
        ax.annotate(
            name,
            (rx, axv),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=7,
            color=_TEXT_COLOR,
            alpha=0.8,
        )

    ax.set_xlabel("参考 Sharpe", fontsize=9, color=_MUTED_COLOR)
    ax.set_ylabel("实测 Sharpe", fontsize=9, color=_MUTED_COLOR)
    _style_mpl_ax(ax, title, xlabel="参考 Sharpe", ylabel="实测 Sharpe")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 6. plot_category_pie — Donut chart of verification distribution
# ---------------------------------------------------------------------------


def plot_category_pie(
    strategies: list[dict],
    engine: str = "plotly",
    title: str = "策略验证分布",
    figsize: tuple = (5, 4),
) -> go.Figure | plt.Figure:
    if not strategies:
        return _empty_figure(engine, "No strategy data")

    counts: dict[str, int] = {"✅": 0, "⚠️": 0, "❌": 0, "—": 0}
    for s in strategies:
        m = s.get("match", "—")
        if m in counts:
            counts[m] += 1
        else:
            counts["—"] += 1

    label_map = {"✅": "通过", "⚠️": "部分", "❌": "不符", "—": "N/A"}
    color_map = {"✅": _PASS_COLOR, "⚠️": _WARN_COLOR, "❌": _FAIL_COLOR, "—": _NA_COLOR}

    labels = [f"{label_map[k]} ({v})" for k, v in counts.items() if v > 0]
    sizes = [v for v in counts.values() if v > 0]
    colors = [color_map[k] for k, v in counts.items() if v > 0]

    if not sizes:
        return _empty_figure(engine, "No verification data")

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure(
            go.Pie(
                labels=labels,
                values=sizes,
                hole=0.4,
                marker={"colors": colors},
                textinfo="label+percent",
                textposition="outside",
                hovertemplate="%{label}: %{value} (%{percent})",
            )
        )
        _apply_layout_plotly(fig, title=title)
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    fig.set_facecolor(_BG_COLOR)

    _wedges, _texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct="%1.0f%%",
        startangle=90,
        pctdistance=0.75,
        textprops={"fontsize": 9, "color": _TEXT_COLOR},
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_color("#fff")
        t.set_fontweight("600")

    ax.set_title(title, fontsize=13, fontweight="600", color="#1e293b", pad=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 7. plot_category_cards — Grouped bar of pass/warn/fail/na counts per category
# ---------------------------------------------------------------------------


def plot_category_cards(
    strategies: list[dict],
    engine: str = "plotly",
    title: str = "各类别验证结果分布",
    figsize: tuple = (10, 6),
) -> go.Figure | plt.Figure:
    if not strategies:
        return _empty_figure(engine, "No strategy data")

    cat_data: dict[str, dict[str, int]] = {}
    for s in strategies:
        cid = s.get("cat_id", "CX")
        if cid not in cat_data:
            cat_data[cid] = {"pass": 0, "warn": 0, "fail": 0, "na": 0}
        m = s.get("match", "—")
        if m == "✅":
            cat_data[cid]["pass"] += 1
        elif m == "⚠️":
            cat_data[cid]["warn"] += 1
        elif m == "❌":
            cat_data[cid]["fail"] += 1
        else:
            cat_data[cid]["na"] += 1

    cat_names = {
        "C1": "市场异象",
        "C2": "因子投资",
        "C3": "基本面量化",
        "C4": "组合轮动",
        "C5": "跨市场",
        "C6": "另类数据",
        "C7": "特殊情境",
    }

    sorted_cids = sorted(cat_data.keys())
    labels = [f"{cid}\n{cat_names.get(cid, '')}" for cid in sorted_cids]
    pass_counts = [cat_data[cid]["pass"] for cid in sorted_cids]
    warn_counts = [cat_data[cid]["warn"] for cid in sorted_cids]
    fail_counts = [cat_data[cid]["fail"] for cid in sorted_cids]
    na_counts = [cat_data[cid]["na"] for cid in sorted_cids]

    bar_colors = [_PASS_COLOR, _WARN_COLOR, _FAIL_COLOR, _NA_COLOR]
    bar_labels = ["通过 (✅)", "部分 (⚠️)", "不符 (❌)", "N/A (—)"]

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        for values, color, blabel in zip(
            [pass_counts, warn_counts, fail_counts, na_counts],
            bar_colors,
            bar_labels, strict=False,
        ):
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=values,
                    name=blabel,
                    marker_color=color,
                    text=values,
                    textposition="inside",
                )
            )

        fig.update_layout(barmode="group")
        _apply_layout_plotly(fig, title=title)
        fig.update_xaxes(title_text="类别")
        fig.update_yaxes(title_text="策略数量", dtick=1)
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=figsize)
    fig.set_facecolor(_BG_COLOR)

    x = np.arange(len(sorted_cids))
    width = 0.2

    for idx, (values, color, blabel) in enumerate(
        zip(
            [pass_counts, warn_counts, fail_counts, na_counts],
            bar_colors,
            bar_labels, strict=False,
        )
    ):
        offset = (idx - 1.5) * width
        bars = ax.bar(
            x + offset, values, width, label=blabel, color=color, edgecolor="none"
        )
        for bar, val in zip(bars, values, strict=False):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    str(val),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=_TEXT_COLOR,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color=_TEXT_COLOR)
    _style_mpl_ax(ax, title, xlabel="类别", ylabel="策略数量")
    ax.set_xlabel("类别", fontsize=9, color=_MUTED_COLOR)
    ax.set_ylabel("策略数量", fontsize=9, color=_MUTED_COLOR)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 8. plot_strategy_status — Status summary (gauges or bars)
# ---------------------------------------------------------------------------


def plot_strategy_status(
    strategies: list[dict],
    engine: str = "plotly",
    title: str = "策略验证总览",
    figsize: tuple = (10, 4),
) -> go.Figure | plt.Figure:
    if not strategies:
        return _empty_figure(engine, "No strategy data")

    total = len(strategies)
    pass_count = sum(1 for s in strategies if s.get("match") == "✅")
    warn_count = sum(1 for s in strategies if s.get("match") == "⚠️")
    fail_count = sum(1 for s in strategies if s.get("match") == "❌")
    na_count = sum(1 for s in strategies if s.get("match") not in ("✅", "⚠️", "❌"))
    eval_count = total - na_count
    match_rate = (pass_count + warn_count) / eval_count * 100 if eval_count > 0 else 0.0

    if engine == "plotly":
        import plotly.graph_objects as go

        fig = go.Figure()
        metrics = [
            {"label": "策略总数", "value": total, "color": "#6366f1", "suffix": ""},
            {
                "label": "验证通过",
                "value": pass_count,
                "color": _PASS_COLOR,
                "suffix": "",
            },
            {
                "label": "部分验证",
                "value": warn_count,
                "color": _WARN_COLOR,
                "suffix": "",
            },
            {
                "label": "未通过",
                "value": fail_count,
                "color": _FAIL_COLOR,
                "suffix": "",
            },
            {
                "label": "需外部数据",
                "value": na_count,
                "color": _NA_COLOR,
                "suffix": "",
            },
            {
                "label": "匹配率",
                "value": round(match_rate, 1),
                "color": "#6366f1",
                "suffix": "%",
            },
        ]

        for i, m in enumerate(metrics):
            fig.add_trace(
                go.Indicator(
                    mode="number+gauge",
                    value=m["value"],
                    title={"text": m["label"], "font": {"size": 14}},
                    number={
                        "suffix": m["suffix"],
                        "font": {"size": 24, "color": m["color"]},
                    },
                    gauge={
                        "axis": {"visible": False},
                        "bar": {"color": m["color"]},
                        "bgcolor": "rgba(0,0,0,0)",
                        "threshold": {
                            "line": {"color": m["color"], "width": 2},
                            "thickness": 0.5,
                            "value": m["value"],
                        },
                    },
                    domain={"row": 0, "column": i},
                )
            )

        fig.update_layout(
            grid={"rows": 1, "columns": len(metrics), "pattern": "independent"},
            title={"text": title, "x": 0.5},
            height=300,
            margin={"t": 80, "b": 40, "l": 40, "r": 40},
        )
        return fig
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    fig.set_facecolor(_BG_COLOR)

    metric_labels = [
        "策略总数",
        "验证通过",
        "部分验证",
        "未通过",
        "需外部数据",
        "匹配率",
    ]
    metric_values = [
        total,
        pass_count,
        warn_count,
        fail_count,
        na_count,
        round(match_rate, 1),
    ]
    metric_colors = [
        "#6366f1",
        _PASS_COLOR,
        _WARN_COLOR,
        _FAIL_COLOR,
        _NA_COLOR,
        "#6366f1",
    ]
    suffixes = ["", "", "", "", "", "%"]

    y_pos = list(range(len(metric_labels)))

    bars = ax.barh(
        y_pos, metric_values, color=metric_colors, height=0.6, edgecolor="none"
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(metric_labels, fontsize=10, color=_TEXT_COLOR)

    for bar, val, suffix in zip(bars, metric_values, suffixes, strict=False):
        label = f"{val}{suffix}"
        ax.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=10,
            fontweight="600",
            color=_TEXT_COLOR,
        )

    _style_mpl_ax(ax, title)
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelbottom=False)
    fig.tight_layout()
    return fig
