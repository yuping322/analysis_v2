"""Patch theme.py to add momentum signal support."""
import re

with open("analysis_v2/cli_commands/theme.py") as f:
    content = f.read()

# 1. Function signature
content = content.replace(
    'def _stage_attribution(judgment_date: str = "2025-01-01", limit: int = 200,\n                       output_dir: str | None = None) -> dict:',
    'def _stage_attribution(judgment_date: str = "2025-01-01", limit: int = 200,\n                       output_dir: str | None = None, momentum_signal: bool = False) -> dict:'
)

# 2. Call site
content = content.replace(
    'results["attribution"] = _stage_attribution(\n            judgment_date=args.judgment_date, limit=args.limit,\n            output_dir=str(output_dir),\n        )',
    'results["attribution"] = _stage_attribution(\n            judgment_date=args.judgment_date, limit=args.limit,\n            output_dir=str(output_dir),\n            momentum_signal=getattr(args, "momentum_signal", False),\n        )'
)

# 3. CLI arg
content = content.replace(
    'v.add_argument("--json", action="store_true",\n                   help="JSON 格式输出")\n    v.set_defaults(handler=_cmd_verify)',
    'v.add_argument("--json", action="store_true",\n                   help="JSON 格式输出")\n    v.add_argument("--momentum-signal", action="store_true",\n                   help="Use momentum breakout signal instead of yoy_eps")\n    v.set_defaults(handler=_cmd_verify)'
)

with open("analysis_v2/cli_commands/theme.py", "w") as f:
    f.write(content)

print("Step 1-3 done")
