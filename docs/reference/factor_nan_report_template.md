# 因子数据 NaN 统计报告

> Status: living

生成时间: 2026-05-11
数据来源: `data_cache/factors/2025-05-09/factors.parquet`

---

## 一、数据概览

| 指标 | 值 |
|------|-----|
| 总行数 | 200 (股票数) |
| 总列数 | 1322 (含 symbol, date) |
| 纯因子列数 | 1320 |
| 原始数据列 (raw_*) | 614 |
| 技术指标列 (talib_*) | 116+ |

---

## 二、按因子类别 NaN 统计

由于当前环境缺少 parquet 读取库（pyarrow/fastparquet），需要运行分析脚本获取每列的 NaN 数据。

### 分析脚本位置

**路径**: `/tmp/factor_nan_analysis.sh`

**运行方式**:
```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
pip install pyarrow pandas  # 如未安装
bash /tmp/factor_nan_analysis.sh
```

### 分析脚本内容

如果需要手动运行，Python 脚本如下：

```python
import pandas as pd

# 读取因子数据
df = pd.read_parquet('data_cache/factors/2025/2025-05-09/factors.parquet')

# 排除 symbol 和 date
factor_cols = [c for c in df.columns if c not in ['symbol', 'date']]

# 计算每个因子的 NaN 统计
stats = []
for col in factor_cols:
    nan_count = df[col].isna().sum()
    nan_pct = nan_count / len(df) * 100
    stats.append({
        'factor': col,
        'nan_count': nan_count,
        'nan_pct': nan_pct,
        'valid_count': len(df) - nan_count
    })

# 按 NaN 比例排序
stats.sort(key=lambda x: -x['nan_pct'])

# 输出详细表格
for s in stats:
    print(f"{s['factor']:<45} {s['nan_count']:>10} {s['nan_pct']:>11.2f}% {s['valid_count']:>10}")
```

---

## 三、2023-2026 因子数据日期分布

### 2023年
| 月份 | 天数 | 日期范围 |
|------|------|----------|
| 01 | 16 | 01-03 ~ 01-31 |
| 02 | 20 | 02-01 ~ 02-28 |
| 03 | 23 | 03-01 ~ 03-31 |
| 04 | 19 | 04-03 ~ 04-28 |
| 05 | 20 | 05-04 ~ 05-31 |
| 06 | 20 | 06-01 ~ 06-30 |
| 07 | 21 | 07-03 ~ 07-31 |
| 08 | 23 | 08-01 ~ 08-31 |
| 09 | 20 | 09-01 ~ 09-28 |
| 10 | 17 | 10-09 ~ 10-31 |
| 11 | 22 | 11-01 ~ 11-30 |
| 12 | 21 | 12-01 ~ 12-29 |
**总计: 242 天** ✅ 完整

### 2024年
| 月份 | 天数 | 日期范围 |
|------|------|----------|
| 01 | 25 | 01-01 ~ 01-31 |
| 02 | 15 | 02-01 ~ 02-29 |
| 03 | 21 | 03-01 ~ 03-29 |
| 04 | 20 | 04-01 ~ 04-30 |
| 05 | 20 | 05-06 ~ 05-31 |
| 06 | 19 | 06-03 ~ 06-28 |
| 07 | 23 | 07-01 ~ 07-31 |
| 08 | 22 | 08-01 ~ 08-30 |
| 09 | 19 | 09-02 ~ 09-30 |
| 10 | 18 | 10-08 ~ 10-31 |
| 11 | 21 | 11-01 ~ 11-29 |
| 12 | 22 | 12-02 ~ 12-31 |
**总计: 245 天** ✅ 完整

### 2025年
| 月份 | 天数 | 日期范围 | 状态 |
|------|------|----------|------|
| 01 | 18 | 01-02 ~ 01-27 | ✅ |
| 02 | 22 | 02-01 ~ 02-28 | ✅ |
| 03 | 21 | 03-03 ~ 03-31 | ✅ |
| 04 | 21 | 04-01 ~ 04-30 | ✅ |
| 05 | 19 | 05-06 ~ 05-30 | ✅ |
| 06 | 20 | 06-03 ~ 06-30 | ✅ 回填中 |
| 07 | 18 | 07-01 ~ 07-24 | ⚠️ 缺失 7/22-7/31 |
| 08 | 0 | - | ❌ 完全缺失 |
| 09 | 0 | - | ❌ 完全缺失 |
| 10 | 0 | - | ❌ 完全缺失 |
| 11 | 0 | - | ❌ 完全缺失 |
| 12 | 3 | 12-01 ~ 12-31 | ⚠️ 缺失 |
**总计: 139 天** ⚠️ 部分缺失

### 2026年
| 月份 | 天数 | 日期范围 | 状态 |
|------|------|----------|------|
| 01 | 20 | 01-05 ~ 01-30 | ✅ |
| 02 | 14 | 02-02 ~ 02-27 | ✅ |
| 03 | 22 | 03-02 ~ 03-31 | ✅ |
| 04 | 21 | 04-01 ~ 04-30 | ✅ |
| 05 | 3 | 05-06 ~ 05-08 | ⚠️ 待更新 |
**总计: 80 天** ⚠️ 待更新

---

## 四、需要补充的因子数据日期

### 2025年缺失日期
| 月份 | 缺失范围 |
|------|----------|
| 08月 | 全部 (8/1-8/29) |
| 09月 | 全部 (9/1-9/30) |
| 10月 | 全部 (10/8-10/31) |
| 11月 | 全部 (11/1-11/28) |
| 07月 | 7/22-7/31 |
| 12月 | 12/2-12/30 |

### 2026年待更新
| 月份 | 待补充范围 |
|------|-----------|
| 05月 | 5/9-5/31 |

---

## 五、因子列统计 (来自 _meta.json)

从 `factors/2025-05-09/_meta.json` 可知：
- `row_count`: 200
- `factor_count`: 706
- `raw_data_columns`: 614

### 因子分类

| 类别 | 前缀/关键词 | 示例因子 |
|------|-------------|----------|
| 技术指标 | ma_, ema_, rsi_, macd_ | ma_5, ema_12, rsi_14, macd_dif |
| 动量指标 | momentum_, roc_, bias_ | momentum_20, roc_60, bias_10 |
| 成交量 | vol_, vstd_, vroc_, davol_ | vol_20, vstd_10, vroc_6 |
| 财务指标 | roe_, roa_, eps_ | roe_ttm, roa_pct, eps |
| 估值指标 | pe_ratio, pb_ratio | pe_ratio, pb_ratio, ps_ratio |
| Barra 风格 | size, book_to_price, leverage | size, book_to_price, leverage |
| GS 统计 | gs_ | gs_volatility, gs_rolling_sharpe |
| 信号因子 | signal_ | signal_ma_cross, signal_rsi_ob_os |
| 北向资金 | north_ | north_net_inflow, north_momentum |
| Talib 指标 | talib_ | talib_RSI_14, talib_MACD |
| 原始数据 | raw_ | raw_daily_close_lag0-59, raw_valuation_* |

---

## 六、运行完整 NaN 分析

在本地 Mac 上运行以下命令：

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2

# 安装依赖（如需要）
pip install pyarrow pandas

# 运行分析
python3 << 'EOF'
import pandas as pd

# 读取最新数据
df = pd.read_parquet('data_cache/factors/2025/2025-05-09/factors.parquet')

# 排除 symbol 和 date
factor_cols = [c for c in df.columns if c not in ['symbol', 'date']]

# 计算 NaN 统计
stats = []
for col in factor_cols:
    nan_count = df[col].isna().sum()
    nan_pct = nan_count / len(df) * 100
    stats.append({
        'factor': col,
        'nan_count': nan_count,
        'nan_pct': nan_pct,
        'valid_count': len(df) - nan_count
    })

# 按 NaN 比例降序排序
stats.sort(key=lambda x: -x['nan_pct'])

# 输出
print("=" * 90)
print(f"{'因子名':<45} {'NaN数量':>10} {'NaN比例':>12} {'有效数量':>10}")
print("=" * 90)

for s in stats:
    print(f"{s['factor']:<45} {s['nan_count']:>10} {s['nan_pct']:>11.2f}% {s['valid_count']:>10}")

# 汇总统计
print("\n\n" + "=" * 90)
print("NaN 分布汇总")
print("=" * 90)

ranges = [
    ('100% NaN', lambda x: x == 100),
    ('50-100%', lambda x: 50 < x < 100),
    ('10-50%', lambda x: 10 <= x <= 50),
    ('1-10%', lambda x: 1 < x < 10),
    ('<1%', lambda x: 0 < x <= 1),
    ('0%', lambda x: x == 0),
]

for label, fn in ranges:
    count = len([s for s in stats if fn(s['nan_pct'])])
    print(f"  {label}: {count} 个因子")

print(f"\n总因子数: {len(stats)}")
print(f"完全无缺失: {len([s for s in stats if s['nan_pct'] == 0])}")
print(f"有缺失: {len([s for s in stats if s['nan_pct'] > 0])}")
EOF
```

---

## 七、结论

1. **因子列已完整**: 当前数据包含 1320+ 个因子列，覆盖技术、财务、估值、资金流等各类因子

2. **2025年8-11月完全缺失**: 需要回填

3. **NaN 统计需运行脚本**: 由于环境限制，需要在本地运行分析脚本获取每个因子的具体 NaN 比例

4. **回填任务状态**: 从日志可见，回填任务正在运行中（2025-06 部分已完成，07月在进行中）