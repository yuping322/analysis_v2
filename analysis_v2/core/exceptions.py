"""Analysis V2 共享异常基类"""


class AnalysisV2Error(Exception):
    """所有 analysis_v2 自定义异常的基类"""


class DataSourceError(AnalysisV2Error):
    """数据源错误"""


class DataSourceUnavailableError(DataSourceError):
    """数据源不可用"""


class FactorError(AnalysisV2Error):
    """因子计算错误"""


class CacheError(AnalysisV2Error):
    """缓存错误"""


class LockTimeoutError(CacheError):
    """文件锁超时"""


class ModelBackendUnavailable(AnalysisV2Error):  # noqa: N818 — 名称由 T8 任务规格固定
    """请求的模型后端所需的可选依赖未安装。

    例如未装 torch 时请求 NN 模型：必须抛出本异常，不得静默换成其他模型
    （见 docs/plans/backend_tasks/T8_deep_learning.md §3.1）。
    """
