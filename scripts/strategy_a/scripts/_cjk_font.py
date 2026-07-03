"""
CJK font setup helper for matplotlib — used by all strategy_a scripts.

Picks the first available CJK-capable font from a list of known fonts.
Call setup_cjk() once before any plt.savefig() in a script.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Order matters — first available wins
_CJK_CANDIDATES = [
    "Heiti SC",                 # macOS system default
    "Hiragino Sans GB",         # macOS alternate
    "STHeiti",                  # macOS alternate name
    "PingFang SC",              # macOS alternate
    "Songti SC",                # serif fallback
    "Microsoft YaHei",          # Windows
    "SimHei",                   # Windows
    "SimSun",                   # Windows
    "WenQuanYi Micro Hei",      # Linux
    "WenQuanYi Zen Hei",        # Linux
    "Noto Sans CJK SC",         # cross-platform
    "Source Han Sans SC",       # cross-platform
    "Source Han Sans CN",       # cross-platform
    "Arial Unicode MS",         # last-resort (renders CJK)
]


def _available_cjk() -> list[str]:
    """Return the candidates that matplotlib can resolve."""
    try:
        from matplotlib.font_manager import fontManager
    except Exception:
        return []
    have = {f.name for f in fontManager.ttflist}
    return [c for c in _CJK_CANDIDATES if c in have]


def setup_cjk() -> str:
    """Configure matplotlib globals for CJK rendering. Returns the chosen font."""
    cjk = _available_cjk()
    chosen = cjk[0] if cjk else "sans-serif"
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update({
        "font.size": 13,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 18,
    })
    return chosen


def savefig(fig, path, *, dpi: int = 150) -> None:
    """Save figure with bbox_inches='tight' (avoids label clipping)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
