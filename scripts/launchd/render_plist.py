"""Render a portable launchd template without changing the checkout."""

from __future__ import annotations

import plistlib
import sys
from pathlib import Path


def render(template: Path, project_root: Path) -> bytes:
    root = project_root.resolve()
    config = plistlib.loads(template.read_bytes())

    def resolve(value: str) -> str:
        relative = Path(value).relative_to("__PROJECT_ROOT__")
        resolved = (root / relative).resolve()
        resolved.relative_to(root)
        return str(resolved)

    args = config["ProgramArguments"]
    args[1] = resolve(args[1])
    for key in ("StandardOutPath", "StandardErrorPath"):
        config[key] = resolve(config[key])
    return plistlib.dumps(config, sort_keys=False)


if __name__ == "__main__":
    sys.stdout.buffer.write(render(Path(sys.argv[1]), Path(sys.argv[2])))
