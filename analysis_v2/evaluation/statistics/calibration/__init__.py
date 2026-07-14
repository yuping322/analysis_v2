"""statistics.calibration — 校准主题包。

Local→Cloud IC/IR 校准（core.py，原 statistics/calibration.py）与
校准健康度漂移监控（drift.py，原 statistics/calibration_drift.py）。

evaluation.statistics.calibration 这个路径本身不变（原 calibration.py 的内容
现在就是这个包的 core.py，通过这里重新导出）。
"""

from __future__ import annotations

from .core import calibrate_ic, calibrate_ir, cloud_pass_predicted
from .drift import check_calibration_health, load_latest_snapshot, save_snapshot

__all__ = [
    "calibrate_ic",
    "calibrate_ir",
    "check_calibration_health",
    "cloud_pass_predicted",
    "load_latest_snapshot",
    "save_snapshot",
]
