#!/bin/bash
# Stage 0: 获取全量股票列表 + 基础 Meta 数据
set -e
cd "$(dirname "$0")"

echo "=========================================="
echo "Stage 0: 获取全量股票列表 + Meta 数据"
echo "=========================================="

# Step 1: 通过 akshare 获取全量 A 股列表
echo "[1/4] 获取全市场股票列表..."
.venv/bin/python -c "
import pandas as pd
import akshare as ak
df = ak.stock_info_a_code_name()
# 过滤：只保留 A 股主板、创业板、科创板、北交所（code 是 6 位数字）
codes = df[df['code'].str.match(r'^\d{6}$')]['code'].tolist()
print(f'获取股票总数: {len(codes)}')

# 生成标准 symbol 格式
symbols = []
for c in codes:
    if c.startswith('6'):
        symbols.append(f'{c}.SH')
    elif c.startswith('0') or c.startswith('3'):
        symbols.append(f'{c}.SZ')
    elif c.startswith('4') or c.startswith('8'):
        symbols.append(f'{c}.BJ')
    else:
        symbols.append(f'{c}.SZ')

with open('all_symbols.txt', 'w') as f:
    for s in symbols:
        f.write(s + '\n')

print(f'写入 all_symbols.txt: {len(symbols)} 个股票')
print(f'  SH: {sum(1 for s in symbols if s.endswith(\".SH\"))}')
print(f'  SZ: {sum(1 for s in symbols if s.endswith(\".SZ\"))}')
print(f'  BJ: {sum(1 for s in symbols if s.endswith(\".BJ\"))}')
"

echo ""
echo "[2/4] 下载 stock_info 元数据..."
ALL_SYMBOLS=$(head -100 all_symbols.txt | tr '\n' ' ')
.venv/bin/python -m analysis_v2.data_fetch.cli \
  --date 2026-04-30 \
  --symbols $ALL_SYMBOLS \
  --table stock_info \
  --verbose

echo ""
echo "[3/4] 下载 industry 行业分类..."
.venv/bin/python -m analysis_v2.data_fetch.cli \
  --date 2026-04-30 \
  --symbols $ALL_SYMBOLS \
  --table industry \
  --verbose

echo ""
echo "[4/4] 下载 trading_calendar 交易日历..."
.venv/bin/python -m analysis_v2.data_fetch.cli \
  --date 2026-04-30 \
  --symbols 000001.SZ \
  --table trading_calendar \
  --verbose

echo ""
echo "=========================================="
echo "Stage 0 完成！"
echo "  股票列表: all_symbols.txt"
echo "  文件大小: $(wc -l < all_symbols.txt) 只"
echo "=========================================="
