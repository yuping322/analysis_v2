"""CLI domain modules — each exposes a `register(subparsers)` function."""

from . import factor, signal, backtest, mining, portfolio, data, viz

DOMAINS = [factor, signal, backtest, mining, portfolio, data, viz]

__all__ = ["DOMAINS", "factor", "signal", "backtest", "mining", "portfolio", "data", "viz"]
