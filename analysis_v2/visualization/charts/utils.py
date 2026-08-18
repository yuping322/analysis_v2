"""Shared utilities for chart submodules — empty figure, CJK font setup, styling."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt


def empty_figure(
    engine: str = "plotly",
    message: str = "No data available",
    width: int = 6,
    height: int = 4,
):
    """Return an empty figure with a message when no data is available."""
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
            font={"size": 16, "color": "#94a3b8"},
        )
        fig.update_layout(
            template="plotly_white",
            xaxis={"visible": False},
            yaxis={"visible": False},
        )
        return fig
    fig, ax = plt.subplots(figsize=(width, height))
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=14,
        color="#94a3b8",
    )
    ax.set_frame_on(False)
    ax.set_xticks([])
    ax.set_yticks([])
    return fig


_FONT_CANDIDATES = [
    "Noto Sans CJK SC",
    "PingFang SC",
    "Heiti TC",
    "STHeiti",
    "Arial Unicode MS",
    "SimHei",
    "Microsoft YaHei",
    "WenQuanYi Micro Hei",
]


def setup_cjk_font() -> str | None:
    """Find and configure a CJK font for matplotlib. Returns font name or None."""
    available = {f.name for f in fm.fontManager.ttflist}
    for name in _FONT_CANDIDATES:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return name
    return None


# Run once at import time
_CJK_FONT = setup_cjk_font()


# Brand color palette (from QuantGPT weekly_report.py)
COLORS = [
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
BG_COLOR = "#ffffff"
GRID_COLOR = "#f1f5f9"
TEXT_COLOR = "#334155"
MUTED_COLOR = "#94a3b8"

# Grade colors
GRADE_COLORS = {
    "A": "#10b981",
    "A+": "#059669",
    "B": "#2563eb",
    "C": "#f59e0b",
    "D": "#ef4444",
}


def style_chart_axis(ax, title: str = "", ylabel: str = ""):
    """Apply consistent styling to matplotlib chart axes."""
    ax.set_facecolor(BG_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    if title:
        ax.set_title(
            title, fontsize=13, fontweight="600", color="#1e293b", pad=12, loc="left"
        )
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, alpha=0.7)


def apply_plotly_layout(fig, title: str = ""):
    """Apply consistent styling to plotly figures."""
    from analysis_v2.visualization.theme import (
        FONT_FAMILY,
        FONT_LEGEND_SIZE,
        FONT_TITLE_SIZE,
        MARGIN,
    )

    fig.update_layout(
        title={"text": title, "font": {"size": FONT_TITLE_SIZE, "family": FONT_FAMILY}},
        font={"family": FONT_FAMILY, "size": FONT_LEGEND_SIZE},
        margin=MARGIN,
        template="plotly_white",
        hovermode="x unified",
        legend={"font": {"size": FONT_LEGEND_SIZE}},
    )
