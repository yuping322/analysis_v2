"""task — generate scripts from docs/tasks/ templates.

Usage:
    analysis-v2 task create backtest --factor <F> --pool HS300
    analysis-v2 task create factor_eval --factor <F>
    analysis-v2 task create factor_mining
    analysis-v2 task create ml_train
    analysis-v2 task create report
    analysis-v2 task create data_sync
    analysis-v2 task list                        # list available templates
"""

from __future__ import annotations

import argparse  # noqa: TC003 — CLI framework convention in this repo
from datetime import datetime, timezone
from pathlib import Path

from analysis_v2.core.console import err, out

TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "docs" / "tasks"
SCRIPTS_DIR = Path(__file__).resolve().parent.parent.parent / "scripts" / "generated"


AVAILABLE_TEMPLATES: list[str] = [
    "backtest",
    "factor_eval",
    "factor_mining",
    "ml_train",
    "report",
    "data_sync",
]

TEMPLATE_ALIASES: dict[str, str] = {
    "eval": "factor_eval",
    "mining": "factor_mining",
    "ml": "ml_train",
    "sync": "data_sync",
}


def _resolve_template(name: str) -> str | None:
    if name in AVAILABLE_TEMPLATES:
        return name
    resolved = TEMPLATE_ALIASES.get(name)
    return resolved if resolved in AVAILABLE_TEMPLATES else None


def _default_help(template_name: str) -> str:
    help_lines = {
        "backtest": "Backtest script",
        "factor_eval": "Factor evaluation script",
        "factor_mining": "Factor mining script",
        "ml_train": "ML training script",
        "report": "Report generation script",
        "data_sync": "Data sync script",
    }
    return help_lines.get(template_name, template_name)


def _generate_using_api(template_name: str, kwargs: dict[str, str]) -> str:
    factor = kwargs.get("factor", "qlib_alpha158_MA5")
    start = kwargs.get("start", "2026-01-01")
    end = kwargs.get("end", "2026-07-01")

    api_snippets = {
        "backtest": f"""from analysis_v2.api import do

do("load_factors", dims=None, start="{start}", end="{end}")
do("load_market_data", start="{start}", end="{end}")
do("eval_ic", factors=["{factor}"], start="{start}", end="{end}")
""",
        "factor_eval": f"""from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics import FactorEval

cache = FactorCache()
factor = cache.get("{factor}", "{start}", "{end}")
ohlcv = cache.load_market_panel("{start}", "{end}")
close = ohlcv["close"]

eval = FactorEval()
ic = eval.ic(factor, close.pct_change(fill_method=None).shift(-1))
summary = eval.ic_summary(ic)
print(summary)
""",
        "factor_mining": """from analysis_v2.api import do

do("compute_factors", categories=["technical", "volatility", "momentum"])
""",
        "ml_train": f"""from analysis_v2.core import FactorCache
from analysis_v2.api import do

cache = FactorCache()
factor = cache.get("{factor}", "{start}", "{end}")
market_returns = cache.daily_returns("{start}", "{end}")
""",
        "report": f"""from analysis_v2.api import do

avail = do("factor_availability", start="{start}", end="{end}")
print(avail)
""",
        "data_sync": """from analysis_v2.api import do

do("compute_factors", categories=["technical", "valuation"])
""",
    }

    code = api_snippets.get(template_name, "")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return f'''#!/usr/bin/env python3
"""
Generated script: {_default_help(template_name)}

Template: {template_name}
Generated: {now}
"""

from __future__ import annotations


def main():
{code}


if __name__ == "__main__":
    main()
'''


def _cmd_task_create(args: argparse.Namespace) -> int:
    template_name = _resolve_template(args.template)
    if template_name is None:
        err(f"Unknown template: {args.template!r}")
        err(f"Available: {', '.join(AVAILABLE_TEMPLATES)}")
        return 1

    kwargs = {
        "factor": getattr(args, "factor", "qlib_alpha158_MA5"),
        "pool": getattr(args, "pool", "HS300"),
        "start": getattr(args, "start", "2026-01-01"),
        "end": getattr(args, "end", "2026-07-01"),
    }

    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    factor_slug = kwargs["factor"].replace(".", "_")
    filename = f"{template_name}_{factor_slug}_{timestamp}.py"
    out_path = SCRIPTS_DIR / filename

    code = _generate_using_api(template_name, kwargs)
    out_path.write_text(code, encoding="utf-8")

    out(f"Generated: {out_path}")
    return 0


def _cmd_task_list(_args: argparse.Namespace) -> int:
    out("Available templates:\n")
    for name in AVAILABLE_TEMPLATES:
        aliases = [k for k, v in TEMPLATE_ALIASES.items() if v == name]
        alias_str = f" (aliases: {', '.join(aliases)})" if aliases else ""
        out(f"  {name:<20} {_default_help(name)}{alias_str}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("task", help="Generate scripts from task templates")

    sub = parser.add_subparsers(dest="task_subcommand", required=True)

    create_parser = sub.add_parser("create", help="Generate a script from a template")
    create_parser.add_argument("template", type=str, choices=AVAILABLE_TEMPLATES,
                               help="Template name")
    create_parser.add_argument("--factor", type=str, default="qlib_alpha158_MA5",
                               help="Factor name (default: qlib_alpha158_MA5)")
    create_parser.add_argument("--pool", type=str, default="HS300",
                               help="Stock pool (default: HS300)")
    create_parser.add_argument("--start", type=str, default="2026-01-01",
                               help="Start date (default: 2026-01-01)")
    create_parser.add_argument("--end", type=str, default="2026-07-01",
                               help="End date (default: 2026-07-01)")
    create_parser.set_defaults(handler=_cmd_task_create)

    list_parser = sub.add_parser("list", help="List available templates")
    list_parser.set_defaults(handler=_cmd_task_list)


__all__ = ["register"]
