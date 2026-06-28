import logging

from .importer import ImportReport, register_external_factors
from .panel_factor import PanelExpressionFactor
from .stored_factor import StoredValueFactor

logger = logging.getLogger(__name__)

__all__ = [
    "ImportReport",
    "PanelExpressionFactor",
    "StoredValueFactor",
    "register_external_factors",
]


def _auto_import() -> None:
    """模块加载时自动从默认路径导入外部因子（如已配置）。"""
    from analysis_v2.core.config import EXTERNAL_FACTORS_DEFAULT_PATH

    path = EXTERNAL_FACTORS_DEFAULT_PATH
    if not path:
        return

    import os

    if not os.path.isfile(path):
        logger.debug("External factors default path not found: %s", path)
        return

    try:
        report = register_external_factors(path)
        if report.registered:
            logger.info(
                "Auto-imported %d external factors from %s (%s)",
                report.registered,
                path,
                report.summary,
            )
        elif report.errors:
            logger.warning(
                "Auto-import from %s completed with errors: %s",
                path,
                report.summary,
            )
        else:
            logger.info("Auto-import from %s: %s", path, report.summary)
    except Exception as e:
        logger.error("Auto-import from %s failed: %s", path, e)


_auto_import()
