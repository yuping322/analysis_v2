"""Analysis V2 共享异常基类"""


class AnalysisV2Error(Exception):
    """所有 analysis_v2 自定义异常的基类"""


class DataSourceError(AnalysisV2Error):
    """数据源错误"""


class DataSourceUnavailableError(DataSourceError):
    """数据源不可用"""


class ProviderDataMissing(DataSourceError):  # noqa: N818 -- 名称由任务文档
    # docs/plans/backend_tasks/T5_pit_providers.md §3.2 明确指定，测试与
    # Provider 实现里到处按这个精确名字引用，不改名。
    """PIT Provider 查询超出数据覆盖范围，或请求的 scheme/universe/排除项
    未接入真实数据源。

    这是 PIT Provider（`analysis_v2/data/providers/`）"缺失即失败"规则的
    唯一合法失败出口——查询超出数据范围时必须抛出本异常且不返回任何值，
    不允许用 ffill/fillna/取最近一条等方式静默兜底（那正是幸存者偏差的
    主要来源）。见 docs/plans/backend_tasks/T5_pit_providers.md §3.2。
    """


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
    """约束集互斥，无可行解。

    ``diagnostics`` 可选携带 T4
    （``portfolio_lab/portfolio/diagnostics.py::ConstraintDiagnostics``）产出的
    逐条约束诊断——哪些约束组单独松弛后能恢复可行，从而定位具体互斥的约束
    对。不传时行为与普通 ``SolverFailed`` 完全一致（向后兼容既有的
    ``raise InfeasibleConstraints(message)`` 调用点）。
    """

    def __init__(self, message: str, diagnostics: object | None = None) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


class ModelBackendUnavailable(AnalysisV2Error):  # noqa: N818 — 名称由 T8 任务规格固定
    """请求的模型后端所需的可选依赖未安装。

    例如未装 torch 时请求 NN 模型：必须抛出本异常，不得静默换成其他模型
    （见 docs/plans/backend_tasks/T8_deep_learning.md §3.1）。
    """
