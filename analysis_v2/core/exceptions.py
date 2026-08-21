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


# 命名故意不带 Error 后缀（N818）：对齐 T1_solver_dependency.md §3.2 的既定
# 契约名 SolverUnavailable/SolverFailed/InfeasibleConstraints，调用方与未来
# 任务（T2/T4）按这三个名字直接 import。
class SolverUnavailable(RuntimeError):  # noqa: N818
    """求解器未安装或不可用。"""


class SolverFailed(RuntimeError):  # noqa: N818
    """求解器返回非最优状态。附带 problem status 与约束诊断。"""


class InfeasibleConstraints(SolverFailed):
    """约束集互斥，无可行解。"""
