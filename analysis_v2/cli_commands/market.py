"""Market domain — market state, assessment, 4D dimensions, news, scoring.

Aggregates commands from:
  - market_state.py (state report, state run)
  - market_assessment.py (assess)
  - market_4d.py (dims)
  - news.py (discover-concepts, sector-rank, concept-heat)
  - score.py (etf, fund, portfolio, crowding)
"""

from __future__ import annotations

import argparse
import logging

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    from .market_state import register as _register_state
    from .market_assessment import register as _register_assess
    from .market_4d import register as _register_dims
    from .news import register as _register_news
    from .score import register as _register_score

    p = subparsers.add_parser("market", help="市场分析：状态/评估/维度/新闻/评分")
    sub = p.add_subparsers(dest="action", required=True)

    _register_state(sub)
    _register_assess(sub)
    _register_dims(sub)
    _register_news(sub)
    _register_score(sub)
