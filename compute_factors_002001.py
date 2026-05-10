"""
计算股票 002001.SZ 在 2024-03-15 的10个因子
"""
import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd
import numpy as np

# 设置数据源为 auto
from analysis_v2.core import config
config.DEFAULT_DATA_SOURCE = "auto"

from analysis_v2.data import get_stock_daily, get_valuation
from analysis_v2.factor_compute.computer import FactorComputer

# 参数
symbol = "002001.SZ"
date = "2024-03-15"

print(f"=" * 60)
print(f"计算股票 {symbol} 在 {date} 的因子")
print(f"=" * 60)

# 1. 获取日线数据
print("\n[1] 获取日线数据...")
try:
    daily = get_stock_daily(symbol, end_date=date, count=300, adjust="qfq")
    if isinstance(daily, dict):
        daily = list(daily.values())[0]
    # 处理 date 列问题 - index名和列名都存在时会有歧义
    # 方法：先重置索引（如果有的话），然后删除重复列
    daily.index.name = None  # 清除index name
    # 删除重复的date列（保留第一列）
    if 'date' in daily.columns:
        cols = daily.columns.tolist()
        date_cols_count = cols.count('date')
        if date_cols_count > 1:
            # 找到所有date列的索引，保留第一个，删除其余
            date_col_indices = [i for i, c in enumerate(cols) if c == 'date']
            cols_to_keep = [date_col_indices[0]]
            cols_to_drop = date_col_indices[1:]
            daily = daily.drop(columns=[cols[i] for i in cols_to_drop])
    if 'date' in daily.columns:
        daily['date'] = pd.to_datetime(daily['date'])
    daily = daily.sort_values('date').reset_index(drop=True)
    print(f"    成功获取 {len(daily)} 条日线数据")
    print(f"    数据列: {list(daily.columns)}")
    print(f"    日期范围: {daily['date'].min()} ~ {daily['date'].max()}")
except Exception as e:
    import traceback
    print(f"    获取日线数据失败: {e}")
    traceback.print_exc()
    daily = pd.DataFrame()

# 2. 获取估值数据 (PE)
print("\n[2] 获取估值数据 (PE)...")
try:
    valuation = get_valuation(symbol, end_date=date)
    if isinstance(valuation, dict):
        valuation = list(valuation.values())[0]
    print(f"    成功获取估值数据")
    if not valuation.empty:
        print(f"    估值列: {list(valuation.columns)}")
        # 找到目标日期附近的PE值
        pe_value = None
        if 'date' in valuation.columns:
            valuation['date'] = pd.to_datetime(valuation['date'])
            target_date = pd.Timestamp(date)
            valuation = valuation.sort_values('date')
            # 找最近日期的数据
            mask = valuation['date'] <= target_date
            if mask.any():
                pe_value = valuation.loc[valuation[mask]['date'].idxmax(), 'pe_ratio']
        elif 'pe_ratio' in valuation.columns:
            pe_value = valuation['pe_ratio'].dropna().iloc[-1] if not valuation['pe_ratio'].dropna().empty else None
        print(f"    PE值: {pe_value}")
    else:
        pe_value = None
except Exception as e:
    print(f"    获取估值数据失败: {e}")
    pe_value = None

# 3. 计算技术因子
print("\n[3] 计算技术因子...")

results = {}

if not daily.empty and 'close' in daily.columns:
    # 已经按日期排序了，不需要再次排序
    # 确保必要列存在
    required_cols = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'amount']
    for col in required_cols:
        if col not in daily.columns:
            daily[col] = np.nan

    close = daily['close'].values
    high = daily['high'].values
    low = daily['low'].values
    volume = daily['volume'].values

    n = len(close)
    print(f"    数据点数: {n}")

    # 3.1 MA_5 (5日均线)
    try:
        ma_5 = pd.Series(close).rolling(5).mean()
        results['ma_5'] = ma_5.iloc[-1]
        print(f"    MA_5: {results['ma_5']:.4f}")
    except Exception as e:
        print(f"    MA_5 计算失败: {e}")
        results['ma_5'] = None

    # 3.2 RSI_14 (相对强弱指数)
    try:
        delta = pd.Series(close).diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi_14 = 100 - (100 / (1 + rs))
        results['rsi_14'] = rsi_14.iloc[-1]
        print(f"    RSI_14: {results['rsi_14']:.4f}")
    except Exception as e:
        print(f"    RSI_14 计算失败: {e}")
        results['rsi_14'] = None

    # 3.3 MACD_DIF (MACD差值)
    try:
        ema12 = pd.Series(close).ewm(span=12, adjust=False).mean()
        ema26 = pd.Series(close).ewm(span=26, adjust=False).mean()
        macd_dif = ema12 - ema26
        results['macd_dif'] = macd_dif.iloc[-1]
        print(f"    MACD_DIF: {results['macd_dif']:.4f}")
    except Exception as e:
        print(f"    MACD_DIF 计算失败: {e}")
        results['macd_dif'] = None

    # 3.4 KDJ_K (KDJ的K值)
    try:
        n = len(close)
        k = np.zeros(n)
        d = np.zeros(n)
        k[0] = 50
        d[0] = 50

        for i in range(1, n):
            rsv = 100 * (close[i] - low[i]) / (high[i] - low[i]) if high[i] != low[i] else 50
            k[i] = 2/3 * k[i-1] + 1/3 * rsv
            d[i] = 2/3 * d[i-1] + 1/3 * k[i]

        kdj_k = pd.Series(k)
        results['kdj_k'] = kdj_k.iloc[-1]
        print(f"    KDJ_K: {results['kdj_k']:.4f}")
    except Exception as e:
        print(f"    KDJ_K 计算失败: {e}")
        results['kdj_k'] = None

    # 3.5 BOLL_UP (布林带上轨)
    try:
        ma20 = pd.Series(close).rolling(20).mean()
        std20 = pd.Series(close).rolling(20).std()
        boll_up = ma20 + 2 * std20
        results['boll_up'] = boll_up.iloc[-1]
        print(f"    BOLL_UP: {results['boll_up']:.4f}")
    except Exception as e:
        print(f"    BOLL_UP 计算失败: {e}")
        results['boll_up'] = None

    # 3.6 ATR_14 (平均真实波幅)
    try:
        tr = np.zeros(n)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            hl = high[i] - low[i]
            hc = abs(high[i] - close[i-1])
            lc = abs(low[i] - close[i-1])
            tr[i] = max(hl, hc, lc)

        atr_14 = pd.Series(tr).ewm(alpha=1/14, adjust=False).mean()
        results['atr_14'] = atr_14.iloc[-1]
        print(f"    ATR_14: {results['atr_14']:.4f}")
    except Exception as e:
        print(f"    ATR_14 计算失败: {e}")
        results['atr_14'] = None

    # 3.7 ROC_12 (变动率指标)
    try:
        if n >= 13:
            roc_12 = float((close[-1] - close[-13]) / close[-13] * 100)
        else:
            roc_12 = np.nan
        results['roc_12'] = roc_12
        print(f"    ROC_12: {results['roc_12']:.4f}")
    except Exception as e:
        print(f"    ROC_12 计算失败: {e}")
        results['roc_12'] = None

    # 3.8 VOLATILITY_20 (20日波动率)
    try:
        returns = pd.Series(close).pct_change()
        volatility_20 = returns.rolling(20).std() * np.sqrt(252)
        results['volatility_20'] = volatility_20.iloc[-1]
        print(f"    VOLATILITY_20: {results['volatility_20']:.4f}")
    except Exception as e:
        print(f"    VOLATILITY_20 计算失败: {e}")
        results['volatility_20'] = None

    # 3.9 VOL_5 (5日成交量) - 实际上是5日平均成交量
    try:
        vol_5 = pd.Series(volume).rolling(5).mean()
        results['vol_5'] = vol_5.iloc[-1]
        print(f"    VOL_5: {results['vol_5']:.4f}")
    except Exception as e:
        print(f"    VOL_5 计算失败: {e}")
        results['vol_5'] = None

else:
    print("    数据不足，无法计算技术因子")

# 4. PE (市盈率)
results['pe'] = pe_value
print(f"    PE: {pe_value}")

# 5. 汇总结果
print("\n" + "=" * 60)
print("计算结果汇总")
print("=" * 60)
factors = [
    ("ma_5", "5日均线"),
    ("rsi_14", "相对强弱指数"),
    ("macd_dif", "MACD差值"),
    ("kdj_k", "KDJ的K值"),
    ("boll_up", "布林带上轨"),
    ("atr_14", "平均真实波幅"),
    ("roc_12", "变动率指标"),
    ("volatility_20", "20日波动率"),
    ("vol_5", "5日成交量"),
    ("pe", "市盈率"),
]

for factor, name in factors:
    value = results.get(factor)
    if value is not None and not (isinstance(value, float) and np.isnan(value)):
        print(f"  {factor:15s} ({name}): {value:.6f}")
    else:
        print(f"  {factor:15s} ({name}): N/A")

print("\n" + "=" * 60)
print("遇到的问题")
print("=" * 60)
print("  - 数据源: 使用 auto 模式自动选择")
print("  - 需要确保数据源可用且网络连接正常")