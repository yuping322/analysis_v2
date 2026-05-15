"""因子批量计算的数据类定义"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BatchConfig:
    """批量计算配置"""

    # ── 必需 ──
    symbols: list[str]  # 股票池
    start_date: str  # "2024-01-01"
    end_date: str  # "2024-12-31" (相同=单日)

    # ── 可选 ──
    factors: list[str] | None = None  # None = 全量因子
    categories: list[str] | None = None  # 按 category 过滤
    data_dir: str | None = None  # OHLCV 目录, 默认 MARKET_DATA_DIR
    output_dir: str | None = None  # 因子输出目录, 默认 FACTOR_CACHE_DIR
    adjust: str = "qfq"  # 复权类型
    lookback_days: int = 365  # 回溯天数
    workers: int = 4  # Path B 并发度 (ThreadPool)
    force: bool = False  # 覆盖已有
    postprocess: dict | None = None  # {"winsorize": True, "neutralize": True, ...}
    retries: int = 0  # 每日失败重试
    exclude_categories: tuple[str, ...] = ("intraday",)  # 默认排除的类别
    isolate: bool = False  # 子进程隔离模式（防内存泄漏）
    background: bool = False  # 后台运行


@dataclass
class BatchResult:
    """批量计算结果"""

    status: str = "ok"  # "ok" | "partial" | "error"
    dates_total: int = 0
    dates_processed: int = 0
    dates_skipped: int = 0  # 已有完整数据
    dates_failed: int = 0
    factors_total: int = 0
    factors_batch: int = 0  # 路径 A
    factors_individual: int = 0  # 路径 B
    factors_raw: int = 0  # raw_ 展开列数
    factors_expr: int = 0  # 表达式因子数
    rows_written: int = 0
    peak_memory_mb: float = 0.0
    elapsed_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)

    # 按阶段耗时
    phase_timings: dict[str, float] = field(default_factory=dict)

    # 按类别明细 (路径 B)
    category_results: list[dict] = field(default_factory=list)


# 因子组: (组名, 函数引用, 可用因子列表)
FactorGroup = tuple[str, callable, list[str]]
