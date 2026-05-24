"""
示例：使用 analysis_v2 BacktestFramework 进行回购信号回测
"""

from pathlib import Path

import pandas as pd

from analysis_v2.backtesting import BacktestFramework
from analysis_v2.core.config import TEMP_BACKTEST_DIR


def load_ohlcv_cached(cache_dir: Path) -> pd.DataFrame:
    """加载缓存的 OHLCV 数据"""
    all_ohlcv = []

    for f in sorted(cache_dir.glob("*.parquet")):
        df = pd.read_parquet(f)
        if len(df) > 0:
            sym = f.stem
            col_map = {
                "日期": "date",
                "开盘": "open",
                "最高": "high",
                "最低": "low",
                "收盘": "close",
                "成交量": "volume",
                "成交额": "amount",
            }
            df = df.rename(
                columns={k: v for k, v in col_map.items() if k in df.columns}
            )
            if "date" not in df.columns:
                df = df.reset_index()
            df["date"] = pd.to_datetime(df["date"])
            df["symbol"] = sym
            all_ohlcv.append(df)

    if not all_ohlcv:
        raise ValueError(f"未找到缓存数据: {cache_dir}")

    ohlcv = pd.concat(all_ohlcv, ignore_index=True)
    ohlcv = ohlcv.set_index(["date", "symbol"]).sort_index()
    return ohlcv


def main():
    print("=" * 70)
    print("  Analysis_v2 BacktestFramework - 回购信号示例")
    print("=" * 70)

    ROOT = Path(__file__).parent.parent
    signal_dir = ROOT / "data_cache" / "repurchase" / "30d"
    cache_dir = ROOT / "data_cache" / "repurchase" / "ohlcv_cache"
    output_dir = TEMP_BACKTEST_DIR / "repurchase_demo"

    print(f"\n信号目录: {signal_dir}")
    print(f"数据缓存: {cache_dir}")
    print(f"输出目录: {output_dir}")

    print("\n1. 加载 OHLCV 数据...")
    ohlcv = load_ohlcv_cached(cache_dir)
    close = ohlcv["close"].unstack().dropna(how="all", axis=1)
    print(f"   股票: {close.shape[1]} 只, 交易日: {close.shape[0]} 天")

    print("\n2. 单组参数回测 (持仓5天)...")
    framework = BacktestFramework(
        signal_dir=str(signal_dir),
        close_prices=close,
        holding_days=5,
        entry_offset=0,
        initial_capital=1_000_000,
        commission_rate=0.0003,
        stamp_tax_rate=0.001,
        symbol_col="股票代码",
    )

    framework.run()
    framework.print_summary()

    print("\n3. 网格搜索 (多组参数对比)...")
    framework_grid = BacktestFramework(
        signal_dir=str(signal_dir),
        close_prices=close,
        holding_days=5,
        symbol_col="股票代码",
    )

    framework_grid.run_grid(
        holding_days_list=[3, 5, 10],
        entry_offsets=[0, 1],
    )
    framework_grid.print_summary()

    print("\n4. 生成报告...")
    files = framework_grid.generate_reports(
        output_dir=str(output_dir),
        prefix="repurchase_",
    )

    print("\n生成的文件:")
    for key, path in files.items():
        print(f"  {key}: {path}")

    print(f"\n✅ 完成！输出目录: {output_dir}")


if __name__ == "__main__":
    main()
