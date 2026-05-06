#!/usr/bin/env python3
"""
完整分析流程示例 - 使用系统 API
==================================

展示使用 analysis_v2 内置能力的完整量化研究工作流程：
1. 数据获取与准备 → get_stock_daily
2. 因子计算 → FactorAPI
3. 因子评估 → Evaluator
4. 回测 → single_factor_backtest
5. 组合优化 → mean_variance_optimization / risk_parity_optimization
6. 风控分析 → compute_drawdown
7. 可视化报告 → plot_equity_curve / MarkdownReportGenerator

使用方式：
    python examples/complete_workflow.py

依赖数据源配置：
    export ANALYSIS_DATA_SOURCE=eastmoney   # 或 akshare, baostock 等
"""

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("complete_workflow")

# ── 系统 API ──────────────────────────────────────────────────────────
from analysis_v2 import get_stock_daily, get_index_daily
from analysis_v2.factors import FactorAPI
from analysis_v2.evaluation import Evaluator
from analysis_v2.backtesting import (
    single_factor_backtest,
    mean_variance_optimization, risk_parity_optimization,
    compute_drawdown,
)
from analysis_v2.visualization import plot_equity_curve, MarkdownReportGenerator

# For persistent caching
from analysis_v2.data_fetch.fetcher import DataFetcher
from analysis_v2.core.store import StoreManager
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data_fetch.schemas import TABLES


def _to_multiindex(stock_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """{symbol: DataFrame} → MultiIndex (date, symbol) 格式."""
    frames = []
    for symbol, df in stock_data.items():
        if df is None or df.empty:
            continue
        d = df.reset_index()
        date_col = df.index.name or 'date'
        d = d.rename(columns={date_col: 'date'})
        d['symbol'] = symbol
        frames.append(d)
    combined = pd.concat(frames, ignore_index=True)
    combined['date'] = pd.to_datetime(combined['date'])
    return combined.set_index(['date', 'symbol']).sort_index()


OUTPUT_DIR = Path("demo_output")


# ==============================================================================
# 阶段 1: 数据获取与准备
# ==============================================================================
def stage_1_data_preparation(symbols: list[str], start_date: str, end_date: str):
    logger.info("=" * 60)
    logger.info("阶段 1: 数据获取与准备 — 使用持久化缓存")
    logger.info("=" * 60)

    # 初始化数据获取器和存储管理器
    fetcher = DataFetcher()
    manager = StoreManager(str(CACHE_DIR / "market_data"), table_registry=TABLES)

    # 辅助函数
    def _norm_symbol(sym: str) -> str:
        return sym.split(".")[0].zfill(6) if "." in sym else sym.zfill(6)

    def _symbol_where(sym: str) -> list[str]:
        norm = _norm_symbol(sym)
        return [sym, norm] if sym != norm else [norm]

    def _read_stock_daily(sym: str, start: str, end: str) -> pd.DataFrame:
        where = {"symbol": _symbol_where(sym)}
        if end:
            where["date"] = (None, end)
        if start:
            where["date"] = (start, end) if end else (start, None)
        cols = ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]
        df = manager.read("stock_daily", where=where, columns=cols, order_by=["date DESC"])
        if df.empty:
            return df
        df = df.sort_values("date")
        return df.set_index(pd.to_datetime(df["date"]))

    # 确保股票数据已缓存（如果不存在则下载）
    logger.info(f"检查并获取 {len(symbols)} 只股票数据...")
    fetcher.fetch(
        symbols=symbols,
        start_date=start_date,
        end_date=end_date,
        tables=['stock_daily'],
        force=False  # 不强制刷新，使用缓存
    )

    # 从持久化存储读取股票数据
    stock_data = {}
    for symbol in symbols:
        try:
            df = _read_stock_daily(symbol, start_date, end_date)
            if df is not None and not df.empty:
                stock_data[symbol] = df
        except Exception as e:
            logger.warning(f"读取 {symbol} 数据失败: {e}")

    valid = {k: v for k, v in stock_data.items() if v is not None and not v.empty}
    if not valid:
        logger.error("未获取到任何数据，请检查数据源配置和网络连接")
        return None

    missing = set(symbols) - set(valid)
    if missing:
        logger.warning("以下股票无数据: %s", missing)

    ohlcv = _to_multiindex(valid)
    n_stocks = ohlcv.index.get_level_values('symbol').nunique()
    logger.info("获取到 %d 条行情数据，共 %d 只股票", len(ohlcv), n_stocks)

    # 确保基准指数数据已缓存
    logger.info("检查并获取基准指数...")
    fetcher.fetch(
        symbols=['000300.SH'],
        start_date=start_date,
        end_date=end_date,
        tables=['index_daily'],
        force=False
    )

    # 从持久化存储读取基准数据
    def _read_index_daily(index_code: str, start: str, end: str) -> pd.DataFrame:
        where = {"index_code": index_code}
        if end:
            where["date"] = (None, end)
        if start:
            where["date"] = (start, end) if end else (start, None)
        df = manager.read("index_daily", where=where, order_by=["date DESC"])
        if df.empty:
            return df
        df = df.sort_values("date").drop_duplicates(subset="date", keep="last")
        return df.set_index(pd.to_datetime(df["date"]))

    benchmark_raw = _read_index_daily('000300.SH', start_date, end_date)
    benchmark = benchmark_raw['close'].copy() if benchmark_raw is not None and not benchmark_raw.empty else None
    if benchmark is not None:
        logger.info("获取到 %d 条基准数据 (沪深300)", len(benchmark))

    close_wide = ohlcv['close'].unstack(level='symbol')
    return {'ohlcv': ohlcv, 'benchmark': benchmark, 'close_wide': close_wide}


# ==============================================================================
# 阶段 2: 因子计算 (FactorAPI)
# ==============================================================================
def stage_2_factor_computation(symbols: list[str], start_date: str, end_date: str):
    logger.info("\n" + "=" * 60)
    logger.info("阶段 2: 因子计算 — FactorAPI")
    logger.info("=" * 60)

    api = FactorAPI()
    logger.info("可用因子类别: %s", api.list_categories())

    candidates = ['ma_5', 'ma_20', 'rsi_14', 'macd', 'macd_signal',
                  'volume_ratio', 'turnover_rate', 'amplitude']
    available = [f for f in candidates if f in api.list_factors()]
    if not available:
        logger.warning("无可用因子")
        return None

    logger.info("计算因子: %s", available)
    result = (
        api.query()
        .securities(*symbols)
        .factors(*available)
        .date_range(start_date, end_date)
        .winsorize()
        .standardize()
        .run()
    )

    logger.info("完成: %d 因子 × %d 股票 × %d 交易日",
                len(result.factors), len(result.securities), len(result.dates))
    for f in result.factors:
        df = result.get(f)
        if df is not None:
            logger.info("  %s: shape=%s, null=%.1f%%", f, df.shape, df.isna().mean().mean() * 100)
    return result


# ==============================================================================
# 阶段 3: 因子评估 (Evaluator)
# ==============================================================================
def stage_3_factor_evaluation(factor_result, close_wide: pd.DataFrame):
    logger.info("\n" + "=" * 60)
    logger.info("阶段 3: 因子评估 — Evaluator")
    logger.info("=" * 60)

    evaluator = Evaluator(output_dir="demo_output/evaluation")
    results = []

    for factor_name in factor_result.factors:
        factor_panel = factor_result.get(factor_name)
        if factor_panel is None or factor_panel.empty:
            continue
        try:
            eval_result = evaluator.evaluate(factor_panel, close_wide, factor_name=factor_name)
            results.append(eval_result)
            ic = eval_result.ic
            logger.info("  %s: IC=%.4f, IC_IR=%.4f, 正IC占比=%.1f%%",
                        factor_name, ic.ic_mean, ic.ic_ir, ic.ic_positive_ratio * 100)
        except Exception as e:
            logger.warning("  %s 评估失败: %s", factor_name, e)

    logger.info("评估完成: %d 个因子", len(results))
    return {'results': results, 'evaluator': evaluator}


# ==============================================================================
# 阶段 4: 回测 (single_factor_backtest)
# ==============================================================================
def stage_4_backtesting(ohlcv: pd.DataFrame, factor_result, benchmark):
    logger.info("\n" + "=" * 60)
    logger.info("阶段 4: 回测 — single_factor_backtest")
    logger.info("=" * 60)

    factor_name = factor_result.factors[0]
    factor_panel = factor_result.get(factor_name)
    logger.info("回测因子: %s", factor_name)

    result = single_factor_backtest(
        ohlcv=ohlcv,
        factor=factor_panel,
        factor_name=factor_name,
        initial_capital=1_000_000,
        commission=0.0003,
        n_quantiles=5,
        direction='long',
        size=0.1,
        benchmark=benchmark,
    )

    logger.info("总收益=%.2f%%  夏普=%.2f  最大回撤=%.2f%%",
                result.total_return * 100, result.sharpe_ratio, result.max_drawdown * 100)
    if result.benchmark_returns:
        logger.info("Alpha=%.4f  Beta=%.3f  信息比=%.3f",
                    result.alpha, result.beta, result.information_ratio)
    return result


# ==============================================================================
# 阶段 5: 组合优化 (mean_variance / risk_parity)
# ==============================================================================
def stage_5_portfolio_optimization(close_wide: pd.DataFrame):
    logger.info("\n" + "=" * 60)
    logger.info("阶段 5: 组合优化")
    logger.info("=" * 60)

    returns = close_wide.pct_change().dropna(how='all')
    logger.info("资产数量: %d, 交易日数: %d", returns.shape[1], returns.shape[0])

    mvo = mean_variance_optimization(returns, risk_aversion=1.0)
    rp = risk_parity_optimization(returns)

    logger.info("均值方差: 预期收益=%.2f%%, 预期波动=%.2f%%, 夏普=%.2f",
                mvo.expected_return * 100, mvo.expected_volatility * 100, mvo.sharpe_ratio)
    logger.info("风险平价: 预期收益=%.2f%%, 预期波动=%.2f%%, 夏普=%.2f",
                rp.expected_return * 100, rp.expected_volatility * 100, rp.sharpe_ratio)

    return {'mvo': mvo, 'risk_parity': rp, 'returns': returns}


# ==============================================================================
# 阶段 6: 风控分析
# ==============================================================================
def stage_6_risk_analysis(bt_result):
    logger.info("\n" + "=" * 60)
    logger.info("阶段 6: 风控分析")
    logger.info("=" * 60)

    equity = pd.Series(bt_result.equity_curve, index=pd.to_datetime(bt_result.equity_dates))
    returns = equity.pct_change().dropna()

    dd_series = compute_drawdown(equity)
    max_dd = dd_series.max()

    var_95 = float(returns.quantile(0.05))
    var_99 = float(returns.quantile(0.01))
    cvar_95 = float(returns[returns <= var_95].mean()) if len(returns[returns <= var_95]) > 0 else var_95

    tail_ratio = float(returns.quantile(0.99) / abs(returns.quantile(0.01))) if returns.quantile(0.01) != 0 else 0.0
    downside_std = float(returns[returns < 0].std() * np.sqrt(252)) if len(returns[returns < 0]) > 0 else 0.0

    logger.info("最大回撤: %.2f%%", max_dd * 100)
    logger.info("VaR 95%%: %.2f%%  CVaR 95%%: %.2f%%", var_95 * 100, cvar_95 * 100)
    logger.info("下行波动率: %.2f%%", downside_std * 100)

    return {
        'max_drawdown': float(max_dd),
        'var_95': var_95,
        'var_99': var_99,
        'cvar_95': cvar_95,
        'annual_volatility': bt_result.volatility,
        'tail_ratio': tail_ratio,
        'downside_deviation': downside_std,
    }


# ==============================================================================
# 阶段 7: 可视化与报告
# ==============================================================================
def stage_7_visualization(bt_result, risk: dict):
    logger.info("\n" + "=" * 60)
    logger.info("阶段 7: 可视化与报告")
    logger.info("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    equity = pd.Series(bt_result.equity_curve, index=pd.to_datetime(bt_result.equity_dates))

    fig = plot_equity_curve(equity, title="策略净值曲线")
    fig.savefig(OUTPUT_DIR / 'equity_curve.png', dpi=150, bbox_inches='tight')
    logger.info("净值曲线 → equity_curve.png")

    report = (
        MarkdownReportGenerator(bt_result)
        .add_overview()
        .add_benchmark_comparison()
        .add_period_breakdown()
        .add_risk_metrics()
        .add_var_metrics(risk['var_95'], risk['cvar_95'])
    )
    report.save(str(OUTPUT_DIR / 'report.md'))
    logger.info("报告 → report.md")

    bt_result.save(str(OUTPUT_DIR / 'backtest_result.json'))
    with open(OUTPUT_DIR / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'total_return': bt_result.total_return,
            'annual_return': bt_result.annual_return,
            'sharpe_ratio': bt_result.sharpe_ratio,
            'max_drawdown': bt_result.max_drawdown,
            'volatility': bt_result.volatility,
            'alpha': bt_result.alpha,
            'beta': bt_result.beta,
            'information_ratio': bt_result.information_ratio,
            'var_95': risk['var_95'],
            'cvar_95': risk['cvar_95'],
        }, f, indent=2, ensure_ascii=False)
    logger.info("摘要 → summary.json")

    logger.info("输出目录: %s", OUTPUT_DIR.resolve())


# ==============================================================================
# 主函数
# ==============================================================================
def main():
    logger.info("=" * 60)
    logger.info("完整分析流程 (使用 system API)")
    logger.info("=" * 60)

    symbols = [
        "000001.SZ", "000002.SZ", "600000.SH", "600036.SH", "600519.SH",
        "000858.SZ", "002415.SZ", "300015.SZ", "300059.SZ", "601318.SH",
    ]
    end_date = datetime.now().strftime('%Y-%m-%d')
    start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')  # 缩短为30天用于测试缓存

    logger.info("分析期间: %s 至 %s", start_date, end_date)
    logger.info("股票池: %d 只股票", len(symbols))

    data = stage_1_data_preparation(symbols, start_date, end_date)
    if data is None:
        return

    factor_result = stage_2_factor_computation(symbols, start_date, end_date)
    if factor_result is None or not factor_result.factors:
        logger.warning("因子计算无结果，跳过后续阶段")
        return

    stage_3_factor_evaluation(factor_result, data['close_wide'])
    bt_result = stage_4_backtesting(data['ohlcv'], factor_result, data['benchmark'])
    stage_5_portfolio_optimization(data['close_wide'])
    risk = stage_6_risk_analysis(bt_result)
    stage_7_visualization(bt_result, risk)

    logger.info("\n" + "=" * 60)
    logger.info("完整流程运行完成!")
    logger.info("=" * 60)

    print(f"\n回测指标:")
    print(f"  总收益:     {bt_result.total_return:.2%}")
    print(f"  年化收益:   {bt_result.annual_return:.2%}")
    print(f"  波动率:     {bt_result.volatility:.2%}")
    print(f"  夏普比率:   {bt_result.sharpe_ratio:.2f}")
    print(f"  最大回撤:   {bt_result.max_drawdown:.2%}")
    if bt_result.benchmark_returns:
        print(f"  Alpha:      {bt_result.alpha:.4f}")
        print(f"  Beta:       {bt_result.beta:.3f}")
        print(f"  信息比率:   {bt_result.information_ratio:.3f}")
    print(f"\n输出文件位于: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
