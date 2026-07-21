"""EvalProtocol — 评估协议契约。

load_protocol() 加载阈值/口径配置（v1.yaml）；package.py 是该协议的
序列化打包格式（CandidatePackage/CertificatePackage/PackageIO，原
reporting/package_protocol.py 迁入）。
"""

from __future__ import annotations

from pathlib import Path

import yaml

from .package import (
    CandidatePackage,
    CandidatePackageManifest,
    CertificatePackage,
    PackageIO,
)


def load_protocol(version: str = "v1") -> dict:
    """加载指定版本的协议配置。"""
    path = Path(__file__).resolve().parent / f"{version}.yaml"
    if not path.exists():
        msg = f"Protocol version '{version}' not found at {path}"
        raise FileNotFoundError(msg)
    with open(path) as f:
        return yaml.safe_load(f)


__all__ = [
    "CandidatePackage",
    "CandidatePackageManifest",
    "CertificatePackage",
    "PackageIO",
    "load_protocol",
]
