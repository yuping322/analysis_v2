"""Market domain — market state, assessment, 4D dimensions, news, scoring.

Aggregates commands from:
  - market_state.py (state report, state run)
  - market_assessment.py (assess)
  - market_4d.py (dims)
  - news.py (discover-concepts, sector-rank, concept-heat)
  - score.py (etf, fund, portfolio, crowding)
  - sentiment_cycle_cli.py (sentiment)
  - sentiment_cycle_real_cli.py (sentiment-real)
  - sentiment_cycle_s1_cli.py (sentiment-s1)
  - sentiment_cycle_verify_cli.py (sentiment-verify)
  - sentiment_collect_cli.py (sentiment-collect)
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
    from .sentiment_cycle_cli import register as _register_sentiment
    from .sentiment_cycle_real_cli import register as _register_sentiment_real
    from .sentiment_cycle_s1_cli import register as _register_sentiment_s1
    from .sentiment_cycle_tushare_cli import register as _register_sentiment_tushare
    from .sentiment_cycle_s2_cli import register as _register_sentiment_s2
    from .sentiment_cycle_verify_cli import register as _register_sentiment_verify
    from .sentiment_collect_cli import register as _register_sentiment_collect
    from .market_run_all import register as _register_run_all

    p = subparsers.add_parser("market", help="市场分析：状态/评估/维度/新闻/评分/情绪周期/涨停池验证/数据采集")
    sub = p.add_subparsers(dest="action", required=True)

    _register_state(sub)
    _register_assess(sub)
    _register_dims(sub)
    _register_news(sub)
    _register_score(sub)
    _register_sentiment(sub)
    _register_sentiment_real(sub)
    _register_sentiment_s1(sub)
    _register_sentiment_tushare(sub)
    _register_sentiment_s2(sub)
    _register_sentiment_verify(sub)
    _register_sentiment_collect(sub)
    _register_run_all(sub)
