from __future__ import annotations

from dataclasses import dataclass, field

from analysis_v2.core.config import (
    ML_FACTORS_ALL_DIR,
    TEMP_EVALUATION_DIR,
)


@dataclass
class ClusterConfig:
    """Stock clustering configuration.

    Output goes to ``data_cache/temp/evaluation/`` by default.
    After manual review, copy to ``data_cache/evaluation/`` for stable use.
    """

    n_clusters: int = 4
    pool_name: str | None = None
    date: str | None = None
    factor_dir: str = str(ML_FACTORS_ALL_DIR)
    output_dir: str = str(TEMP_EVALUATION_DIR / "stock_clusters")
    stable_output_dir: str = "data_cache/evaluation/stock_clusters"
    overlap_ratio: float = 0.10
    random_state: int = 42
    min_stocks_per_cluster: int = 30

    cluster_features: list[str] = field(default_factory=lambda: [
        # 规模
        "natural_log_of_market_cap", "circulating_market_cap",
        # 估值
        "book_to_price_ratio", "earnings_yield", "sales_to_price_ratio",
        # 盈利质量
        "roe_ttm", "roa_ttm",
        # 成长
        "DEGM", "earnings_growth", "sales_growth",
        # 波动
        "daily_standard_deviation", "residual_volatility",
        "Variance60", "Variance120",
        # 换手
        "average_share_turnover_annual", "share_turnover_monthly",
        # 动量
        "momentum", "beta",
        # 杠杆
        "book_leverage", "debt_to_equity_ratio",
        "long_debt_to_asset_ratio",
    ])
