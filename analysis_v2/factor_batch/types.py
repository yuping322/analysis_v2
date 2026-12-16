"""因子批量计算的数据类定义"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from .config import (
    DEFAULT_ADJUST,
    DEFAULT_BACKGROUND,
    DEFAULT_CHUNK_DAYS,
    DEFAULT_EXCLUDE_CATEGORIES,
    DEFAULT_FACTOR_BATCH_SIZE,
    DEFAULT_FACTOR_WORKERS,
    DEFAULT_ISOLATE,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_MODE,
    DEFAULT_RETRIES,
    DEFAULT_WORKERS,
)


@dataclass
class BatchConfig:
    """批量计算配置"""

    # ── 必需 ──
    start_date: str  # "2024-01-01"
    end_date: str  # "2024-12-31" (相同=单日)

    # ── 可选 ──
    symbols: list[str] | None = None  # None = 从 all_symbols.txt 加载
    factors: list[str] | None = None  # None = 全量因子
    categories: list[str] | None = None  # 按 category 过滤
    data_dir: str | None = None  # OHLCV 目录, 默认 MARKET_DATA_DIR
    output_dir: str | None = None  # 因子输出目录, 默认 FACTOR_CACHE_DIR
    adjust: str = DEFAULT_ADJUST  # 复权类型
    lookback_days: int = DEFAULT_LOOKBACK_DAYS  # 回溯交易日数
    workers: int = DEFAULT_WORKERS  # Path B 并发度
    mode: str = DEFAULT_MODE  # "full" | "incremental"
    postprocess: dict | None = None  # {"winsorize": True, "neutralize": True, ...}
    retries: int = DEFAULT_RETRIES  # 每日失败重试
    chunk_days: int = DEFAULT_CHUNK_DAYS  # Phase1 分块交易日窗口；<=0 表示不分块
    exclude_categories: tuple[str, ...] = DEFAULT_EXCLUDE_CATEGORIES  # 默认排除的类别
    isolate: bool = DEFAULT_ISOLATE  # 子进程隔离模式（防内存泄漏）
    background: bool = DEFAULT_BACKGROUND  # 后台运行
    ohlcv_source: Literal["auto", "parquet", "session"] = "auto"
    skip_batch: bool = False  # True: 跳过 Phase1 向量化（仅路径 B）
    factor_batch_size: int = DEFAULT_FACTOR_BATCH_SIZE  # 因子分批；≤0 不分批
    factor_workers: int = (
        DEFAULT_FACTOR_WORKERS  # 因子间并行度（compute_factors_batch 的 max_workers）
    )
    normalize_method: Literal["none", "zscore", "rank"] = "none"  # 横截面归一化方法
    skip_factors: set[str] | None = None  # 跳过指定的因子列表
    exclude_factors: list[str] | None = None  # 要排除的具体因子名列表
    force: bool = False  # 强制重算，即使缓存存在
    use_factor_compute: bool = True  # 纯化因子路由至 factor-compute 引擎
    rank_ema_span: int | None = None  # 可选严格因果横截面秩 EMA 平滑窗口


@dataclass
class BatchResult:
    """批量计算结果"""

    status: str = ""  # "" | "ok" | "partial" | "error"
    dates_total: int = 0
    dates_processed: int = 0
    dates_skipped: int = 0  # 已有完整数据
    dates_nan_refilled: int = 0  # 全 NaN 列数（已在 Phase 0 标记重算）
    dates_failed: int = 0
    factors_total: int = 0
    factors_batch: int = 0  # 路径 A
    factors_individual: int = 0  # 路径 B
    factors_raw: int = 0  # raw_ 展开列数
    factors_expr: int = 0  # 表达式因子数
    rows_written: int = 0
    peak_memory_mb: float = 0.0
    elapsed_seconds: float = 0.0
    factors_failed: int = 0
    factors_written_cols: int = 0
    written_factor_cols: set[str] = field(default_factory=set)
    failed_factor_names: set[str] = field(default_factory=set)
    missing_batch_factors: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    # 按阶段耗时
    phase_timings: dict[str, float] = field(default_factory=dict)

    # 按类别明细 (路径 B)
    category_results: list[dict] = field(default_factory=list)


# 因子组: (组名, 函数引用, 可用因子列表)
FactorGroup = tuple[str, Callable, list[str]]
