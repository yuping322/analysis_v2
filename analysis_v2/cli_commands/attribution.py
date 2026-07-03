"""CLI registration for attribution domain — record/verify/report"""

from __future__ import annotations

import argparse
import logging

from analysis_v2.attribution.cli import register as _register_inner

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    """Register attribution subcommands.

    Delegates to analysis_v2.attribution.cli.register which provides
    record / verify / report commands.
    """
    _register_inner(subparsers)
