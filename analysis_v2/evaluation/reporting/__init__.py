"""
reporting — 因子报告与证书（Layer 1→2 桥梁）

可以 import backtesting（因子回测报告、OOS 证书、策略比较）。
"""

from __future__ import annotations

# ── 报告数据协议（见 evaluation/protocol/ 子包） ────────────
from ..protocol import (
    CandidatePackage,
    CandidatePackageManifest,
    CertificatePackage,
    PackageIO,
)

# ── 多维度评价系统 ──────────────────────────────────────────
from .eight_dimensions import add_eight_dim_composites
from .factor_report import FactorReport

# ── 报告核心 ────────────────────────────────────────────────
from .oos_certificate import (
    OOSCertificate,
    OOSGateConfig,
    OOSValidationConfig,
    generate_oos_certificate,
)
from .unified import UnifiedEvaluator

__all__ = [
    "CandidatePackage",
    "CandidatePackageManifest",
    "CertificatePackage",
    "FactorReport",
    "OOSCertificate",
    "OOSGateConfig",
    "OOSValidationConfig",
    "PackageIO",
    "UnifiedEvaluator",
    "add_eight_dim_composites",
    "generate_oos_certificate",
]
