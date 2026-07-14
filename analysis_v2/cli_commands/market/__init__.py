"""Market domain — market state, assessment, 4D dimensions, news, scoring.

Aggregates commands from:
  - market_state.py (state report, state run)
  - market_assessment.py (assess)
  - market_4d.py (dims)
  - news.py (discover-concepts, sector-rank, concept-heat)
  - score.py (etf, fund, portfolio, crowding)
  - market/sentiment.py (sentiment collect/verify/s1/s2/cross-section/real-data/tushare)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    from analysis_v2.cli_commands.assess_run import register as _register_run_all
    from analysis_v2.cli_commands.market.sentiment import (
        register as _register_sentiment,
    )
    from analysis_v2.cli_commands.market_4d import register as _register_dims
    from analysis_v2.cli_commands.market_assessment import register as _register_assess
    from analysis_v2.cli_commands.market_state import register as _register_state
    from analysis_v2.cli_commands.news import register as _register_news
    from analysis_v2.cli_commands.score import register as _register_score

    p = subparsers.add_parser("market", help="市场分析：状态/评估/维度/新闻/评分/情绪周期/涨停池验证/数据采集")
    sub = p.add_subparsers(dest="action", required=True)

    _register_state(sub)
    _register_assess(sub)
    _register_dims(sub)
    _register_news(sub)
    _register_score(sub)
    _register_sentiment(sub)
    _register_run_all(sub)
