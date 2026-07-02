"""EvalProtocol 加载器。"""

from __future__ import annotations

from pathlib import Path

import yaml


def load_protocol(version: str = "v1") -> dict:
    """加载指定版本的协议配置。"""
    path = Path(__file__).resolve().parent / f"{version}.yaml"
    if not path.exists():
        msg = f"Protocol version '{version}' not found at {path}"
        raise FileNotFoundError(msg)
    with open(path) as f:
        return yaml.safe_load(f)
