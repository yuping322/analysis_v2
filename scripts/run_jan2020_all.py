"""逐日计算 2020年1月 全量因子（排除默认过滤类别，包含全量）。"""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime

from analysis_v2.core.config import ALL_SYMBOLS_FILE
from analysis_v2.core.logging_config import setup_logging
from analysis_v2.data import _ensure_initialized, get_trading_calendar
from analysis_v2.factor_batch.pipeline import run
from analysis_v2.factor_batch.types import BatchConfig

# 跳过的慢因子列表（已跑过或预计很慢的财务因子 + market 慢因子）
SKIP_SLOW_FACTORS = {
    # === TTM 类（极慢，>90分钟）===
    "OperateNetIncome",
    "accounts_payable_turnover_days",
    "administration_expense_ttm",
    "asset_impairment_loss_ttm",
    "cashflow_per_share_ttm",
    "eps_ttm",
    "financial_expense_ttm",
    "financing_cash_growth_rate",
    "goods_sale_and_service_render_cash_ttm",
    "gross_profit_ttm",
    "interest_carry_current_liability",
    "interest_free_current_liability",
    "long_term_predicted_earnings_growth",
    "net_finance_cash_flow_ttm",
    "net_invest_cash_flow_ttm",
    "net_operate_cash_flow_ttm",
    "net_operate_cashflow_growth_rate",
    "net_profit_ttm",
    "net_working_capital",
    "non_operating_net_profit_ttm",
    "np_parent_company_owners_ttm",
    "ocf_to_op_profit",
    "ocf_to_revenue",
    "operating_cost_ttm",
    "operating_liability",
    "operating_profit_per_share_ttm",
    "operating_profit_ttm",
    "operating_revenue_per_share_ttm",
    "operating_revenue_ttm",
    "predicted_earnings_to_price_ratio",
    "roa_ttm",
    "sale_expense_ttm",
    "short_term_predicted_earnings_growth",
    "total_operating_cost_per_share",
    "total_operating_cost_ttm",
    "total_operating_revenue_per_share_ttm",
    "total_operating_revenue_ttm",
    "total_profit_growth_rate",
    # === 其他财务慢因子 ===
    "roe",
    "total_profit_ttm",
    "value_change_profit_ttm",
    "ACCA",
    # === Barra 风格因子（慢）===
    "cumulative_range",
    "historical_sigma",
    "liquidity_barra",
    "momentum",
    "residual_volatility",
    "beta",
    # === Market 组慢因子（每个 2-6 小时）===
    "raw_beta",
    "sharpe_ratio_20",
    "sharpe_ratio_60",
    "sharpe_ratio_120",
    "variance_20",
    "variance_60",
    "variance_120",
    "skewness_20",
    "skewness_60",
    "skewness_120",
    "kurtosis_20",
    "kurtosis_60",
    "kurtosis_120",
    "maximum_margin",
    "gold_beta",
    "oil_beta",
    "fx_beta",
    "rate_beta",
    "liquidity_beta",
    "shibor_beta",
}

logger = logging.getLogger("run_jan2020")


def _load_symbols() -> list[str]:
    """加载全量股票列表。"""
    if os.path.exists(ALL_SYMBOLS_FILE):
        with open(ALL_SYMBOLS_FILE) as f:
            return [line.strip() for line in f if line.strip()]
    return ["000001.SZ", "002415.SZ", "002594.SZ"]


def main() -> None:
    start_ts = time.time()
    log_name = f"jan2020_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    setup_logging(log_dir="logs/factor_batch", single_file=log_name, level="INFO")
    logger.info("=== 2020年1月 全量因子计算 ===")

    symbols = _load_symbols()
    logger.info("Loaded %d symbols", len(symbols))

    _ensure_initialized()
    cal = get_trading_calendar(start_date="2020-01-01", end_date="2020-01-31")
    dates = sorted({str(d.date()) for d in cal})
    logger.info("Trading days: %s", dates)

    for i, date in enumerate(dates, 1):
        t0 = time.time()
        logger.info("=" * 60)
        logger.info("[%d/%d] Computing %s ...", i, len(dates), date)

        config = BatchConfig(
            start_date=date,
            end_date=date,
            symbols=symbols,
            exclude_categories=(),
            exclude_factors=list(SKIP_SLOW_FACTORS),
        )

        try:
            result = run(config)
            elapsed = time.time() - t0
            logger.info(
                "[%d/%d] %s done: status=%s, batch=%d, individual=%d, "
                "dates=%d/%d, rows=%d, errors=%d, %.1fs",
                i,
                len(dates),
                date,
                result.status,
                result.factors_batch,
                result.factors_individual,
                result.dates_processed,
                result.dates_total,
                result.rows_written,
                len(result.errors),
                elapsed,
            )
            for err in result.errors[:10]:
                logger.warning("  error: %s", err)
            for cat in result.category_results:
                logger.info(
                    "  %s: %d/%d ok, %d fail (%.1fs)",
                    cat["category"],
                    cat["ok"],
                    cat["dates"],
                    cat["fail"],
                    cat["elapsed"],
                )
        except Exception as e:
            logger.exception("[%d/%d] %s FAILED: %s", i, len(dates), date, e)

    total = time.time() - start_ts
    logger.info("=" * 60)
    logger.info("All done! Total time: %.1fs (%.1f min)", total, total / 60)


if __name__ == "__main__":
    main()
