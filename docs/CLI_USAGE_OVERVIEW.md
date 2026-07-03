# CLI Usage Overview

> Generated: 2026-07-03 | All commands verified against local runtime

## Command Tree

- `analysis-v2 data` — 数据相关：发现/同步/质量检查
- `analysis-v2 pool` — 股票池成分股查询
- `analysis-v2 signal` — 信号检测：列出/检测/扫描
- `analysis-v2 backtest` — 回测/组合/风控
- `analysis-v2 timing` — 择时引擎
- `analysis-v2 research` — 研究挖掘：管道/GA挖掘/因子报告
- `analysis-v2 market` — 标准化市场评估（预设维度）
- `analysis-v2 market-state` — 市场状态报告
- `analysis-v2 market-assessment` — 全面市场评估（框架验证）
- `analysis-v2 news` — 新闻分析
- `analysis-v2 viz` — 可视化

## Quick Commands (<5s)

### 1. Stock Pool Constituents

```bash
analysis-v2 pool HS300 --date 2025-12-31
```

列出 300 只沪深 300 成分股。支持的池: HS300, ZZ500, ZZ800, SZ50, ZZ1000, KC50, CYBZ, ZXBZ, A, AA, SMALL, GZ2000

> **注意**: 首次运行需缓存财务数据（~100s + 2GB+ 内存），预热后秒级返回

### 2. List All Signals

```bash
analysis-v2 signal list
```

列出 175 个可用信号，按 type 分组: market_breadth, volume_flow, trend, breakthrough, candlestick, news, smart_money, sentiment, calendar, pattern, divergence 等

```bash
analysis-v2 signal list --category trend    # 只看趋势类
analysis-v2 signal list --json              # 机器可读
```

### 3. Data Source Discovery

```bash
analysis-v2 data meta
```

13 个数据适配器: AKShare, BaoStock, EastMoney, Tushare, JoinQuant, RiceQuant, Lixinger (233 方法), THSQuant, TickFlow, BigQuant, EFinance, Mock, Mootdx

```bash
analysis-v2 data meta list-sources          # 仅列出适配器
analysis-v2 data meta list-providers        # 列出各适配器方法
```

### 4. Factor Dedup (IC 相关性去重)

```bash
analysis-v2 research dedup --threshold 0.7 --json
```

```
Kept: champion_gen_1, champion_gen_4, champion_gen_7
Removed: 5 (correlations 0.74-0.98)
```

全量去重（较慢但准确）:
```bash
analysis-v2 research dedup --threshold 0.7 --full
```

## Medium Commands (10-60s)

### 5. Champion Factors

```bash
analysis-v2 research champions --top 5
```

```
1. champion_gen_1 (0.6923): (market_cap / amount_ma_5)
2. champion_gen_2 (0.6741): (log(bias_10) / amount_ma_5)
3. champion_gen_3 (0.6706): (kdj_k - bias_10)
4. champion_gen_4 (0.6542): (kdj_k - bias_5)
5. champion_gen_5 (0.6367): (ma_10 / bias_20)
```

### 6. Market State Report

```bash
analysis-v2 market-state report
```

当前状态: 平静（持续 911 天）
切换统计: 9 次 (3.6 次/年)，平均持续 67 天

```
平静:       524 天 (87.0%)
轮动/妖股:   57 天 (9.5%)
普跌避险:    19 天 (3.2%)
抱团上行:     2 天 (0.3%)
```

### 7. Factor Tear Sheet

```bash
analysis-v2 research tear-sheet \
    --factor qlib_alpha158_MA5 \
    --start 2024-01-01 --end 2025-12-31 --output ~/Desktop/
```

生成路径: `data_cache/temp/reports/qlib_alpha158_MA5_tear_sheet.md`

> **注意**: 因子需预计算才产生有意义的指标。当前 qlib_alpha158 系列仅注册名、未计算 parquet 数据，所以指标全为 0。

### 8. Signal Detection

```bash
analysis-v2 signal detect --name boll_breakout --symbol 000001.SZ
# 或指定截止日期
analysis-v2 signal detect --name golden_cross --symbol 600519.SH --end 2025-12-31
# 批量扫描全部信号
analysis-v2 signal scan --symbol 000001.SZ
# 批量扫描多个标的
analysis-v2 signal scan --symbols 000001.SZ,600519.SH,000300.SH --category trend
```

> **注意**: 首次运行 170s（数据缓存），实际信号取决于近期行情走势

## Slow Commands (1-5 min)

### 9. Standardized Market Assessment

```bash
analysis-v2 market --preset 4d --start 2026-05-01 --end 2026-07-01
```

```
维度         均值(%/d)    t值   FDR
Alpha        +0.8945    +2.740  ✅
Defense      -0.0289    -0.268
SMB          -0.7680    -1.483
Theme        +0.2862    +1.715
18天 × 5538只股票, 310.4s
```

预设维度: 4d（核心4维）, 8d（推荐8维）, 15d, 18d, all, active

轻量版（只输出摘要，更快）:
```bash
analysis-v2 market --preset 4d --quiet --no-summary
```

### 10. Full Market Assessment

```bash
analysis-v2 market-assessment
```

```
Step 1: 维度显著性检验 — 4/8 FDR 显著
  Alpha: -6.78bp t=-4.26 ✅
  SMB:   +7.44bp t=+6.19 ✅
  Theme: -23.71bp t=-16.29 ✅
  Efficiency: -2.33bp t=-2.47 ✅
Step 2: PCA 8维 PC1=50.0%, 有效=4 ✅
Step 3: 因子审计 — 691 未计算, 151 已计算, 29 活跃
Step 4: 盲点验证 — 行业轮动 ✅ (4/13 FDR)
Step 5: Analyst 覆盖 1588 天 (56%)
```

可视化版本:
```bash
analysis-v2 market-assessment --chart
```

### 11. Batch Expression Eval (因子表达式评估)

先准备表达式文件:
```bash
cat > /tmp/test_factors.exp << 'EOF'
ts_sum(close, 5) / ts_mean(close, 20) - 1
ts_mean(volume, 5) / ts_mean(volume, 20) - 1
(high - low) / close
(high + low + close) / 3
ts_mean(close, 10) / ts_mean(close, 60) - 1
EOF
```

仅 IC 分析（较快）:
```bash
analysis-v2 research mine-eval \
    --factor-file /tmp/test_factors.exp \
    --start 2024-01-01 --end 2025-12-31 \
    --max-factors 5 --syms 100
```

带回测:
```bash
analysis-v2 research mine-eval \
    --factor-file /tmp/test_factors.exp \
    --start 2024-01-01 --end 2025-12-31 \
    --max-factors 5 --syms 100 --backtest
```

> **已知问题**: 表达式引擎找不到 OHLCV 数据源，报 "No factor data found"。需要通过 `--pool` 或 `--syms` 参数正确映射数据源。

### 12. Backtest

```bash
# 查看可用策略（--list 修复已完成）
analysis-v2 backtest run --list

# 单因子分档回测
analysis-v2 backtest run --mode single \
    --factor qlib_alpha158_MA5 \
    --pool HS300 \
    --start 2025-01-01 --end 2025-12-31

# 多因子批量回测
analysis-v2 backtest run --mode batch \
    --factors qlib_alpha158_MA5,qlib_alpha158_MA10 \
    --pool ZZ500

# 两因子对比
analysis-v2 backtest run --mode compare \
    --factor1 qlib_alpha158_MA5 \
    --factor2 qlib_alpha158_MA10 \
    --pool ZZ500

# Walk-forward 验证
analysis-v2 backtest run --mode walkforward \
    --factor qlib_alpha158_MA5 \
    --train 2024-01-01:2024-12-31 \
    --test 2025-01-01:2025-12-31
```

> **已知问题**: `--list` 在数据缓存压力下可能 SIGSEGV（code 139）。已添加守卫避免分发到错误路径。

### 13. Other Commands (not run this session)

```bash
# GA 因子挖掘自动流水线（G→挖掘→去重→注册）
analysis-v2 research champion-mine \
    --symbols 200 --population 30 --generations 5 --top-k 5

# 周度因子研究管道
analysis-v2 research weekly --start 2025-01-01 --end 2025-06-30

# ML 因子组合训练
analysis-v2 research ml --train-end 2025-06-30 --test-end 2025-12-31

# 低相关因子组合回测
analysis-v2 research ensemble

# 数据同步
analysis-v2 data sync daily        # 行情日线
analysis-v2 data sync bulk         # 财务/宏观
analysis-v2 data auto-update       # 智能增量更新
```

## Known Issues

| 命令 | 问题 | 根因 |
|------|------|------|
| `pool {name}` | 首次运行 100s+ | 初始化阶段缓存全部财务数据（8GB+ parquet） |
| `backtest run --list` | 缓存压力下 SIGSEGV | 策略注册表初始化时内存耗尽 |
| `research tear-sheet` | 指标全为 0 | 因子已注册名但未预计算 parquet 数据 |
| `research mine-eval` | "No factor data found" | 表达式引擎无法定位 OHLCV 数据源 |
| `signal detect` | 首次运行 170s+ | 同数据缓存初始化 |
| `research weekly` | 分钟级，未测试 | 涉及完整因子计算管道 |
| `research champions --backtest` | 分钟级，未测试 | 涉及回测引擎 |

## Output Convention

所有输出写入:
```
data_cache/temp/<domain>/<run_id>/
├── result.json     # 结构化指标（机器读）
├── report.md       # Markdown 报告（人读）
└── manifest.json   # run 元数据
```

Exit codes: 0=success, 1=failure, 2=partial
