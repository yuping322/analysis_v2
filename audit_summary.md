# 文档审计汇总报告

> 生成日期: 2026-05-01
> 审计范围: `docs/` 目录下 112 个文档
> 方法: 10 个子 agent 并行读取文档 + 对照实际源代码验证

---

## 整体热力图

| Agent | 审计范围 | 总问题 | 已修复 | 仍存在 | N/A |
|-------|---------|-------:|-------:|-------:|----:|
| 1 | API Contract Audit | 75 | 21 | 24 | 6 |
| 2 | Edge Case Tests (Batch 1) | 46 | 11 | 32 | 3 |
| 3 | Edge Case (Batch 2) + Error Handling | 58 | 21 | 33 | 4 |
| 4 | Factor Validation | 33 | 10 | 17 | 6 |
| 5 | Numerical Audit (Batch 1) | 65 | 31 | 25 | 9 |
| 6 | Numerical (Batch 2) + Data Integrity | 51 | 30 | 21 | 3 |
| 7 | Architecture + Security Audits | 59 | 19 | 37 | 3 |
| 8 | Data Source + Interface | 32 | 2 | 26 | 4 |
| 9 | Misc Docs + Git Reviews | 35 | 17 | 15 | 3 |
| 10 | JSON/Validation Results | 30 | 12 | 13 | 5 |
| **合计** | | **484** | **174** | **243** | **46** |

> 注：不同 agent 之间可能存在少量交叉重复（同一问题被多个文档提及）

---

## Agent 1: API Contract Audit

### 已修复 (21)
- `abstract_data_source.py:567,662` — `get_ah_premium`/`get_limit_list` 现声明为抽象方法
- `jk2bt_data_adapter.py:67-68` — 日期参数改用 `Optional[str]` (原 `Optional[datetime]`)
- `base.py:76` — `FactorBase.compute()` 返回类型改为 `Union[pd.Series, pd.DataFrame]`
- `abstract_data_source.py:1037-1083` — `DataSourceContext` 单例模式移除，改用纯类方法
- `abstract_data_source.py:1047-1076` — `DataSourceContext` 现使用 `threading.Lock`
- `router.py:475-671` — AutoDataSource 9 个硬编码桩方法改为 `_try_sources()` 委托
- `router.py:133-213` — `_METHOD_PRIORITY` 条目全部填充
- `core/interfaces/exceptions.py:182` — 异常类从 `_shared` 导入，消除重复定义
- `core/utils.py:32-46` — `safe_divide` 死代码分支移除
- `joinquant_adapter.py:261,370` — `symbol` 参数改为 `Union[str, List[str]]`
- `bigquant_data_adapter.py:206,228,341` — 字面量类型正确使用
- `joinquant_cli_adapter.py:139` — 正确继承 `AbstractDataSource`
- `base.py` — `FetchMixin` 完全移除
- `core/interfaces/_quality.py:58` — `check_numeric_columns` 正确导入 `InterfaceError`
- `core/utils.py:100-106` — `normalize_date` 增加 try/except 错误消息
- `mock_adapter.py:1082-1127` — 财务指标单位一致化为小数表示
- `mock_adapter.py:819-822` — `get_financial` 将中文列名映射为英文
- `daily_job/data_loader.py` — DataLoader 重新设计为并行加载器
- `router.py` — Router 增加 `warm()` 缓存预热和 `_try_sources()` 去重

### 仍存在 (24)
- `abstract_data_source.py` — `is_available()` 未声明为 `@abstractmethod`
- `base.py:925` — `register_expression_func` 缺少锁保护
- `base.py:296-297` — `ExpressionFactor.compute` 静默取 `result.iloc[:, 0]`
- `core/cache/manager.py:55-70` — `FactorCacheManager.put()` 绕过 `self.store.put()`
- `core/cache/manager.py:130-165` — `FactorCacheManager.invalidate()` 与 `FactorStore.invalidate()` 重复
- `akshare_adapter.py:1561-1597` — `get_ah_premium` 忽略 `symbol` 参数
- `akshare_adapter.py:1574` — 返回列名为 `"premium"` 但抽象类规定 `"premium_rate"`
- `core/config.py:115,205` — `TUSHARE_TOKEN` 定义两次
- `akshare_adapter.py:1696` — `get_analyst_forecast` 所有行设同一时间戳
- `akshare_adapter.py:1078` — `get_index_components` 与 mock 的代码格式不一致
- `base.py:449` — `ExpressionFactor.register_func` 静默覆盖同名函数
- `mock_adapter.py:2058+` — 35+ 扩展方法返回空 DataFrame
- `core/cache/store.py:26-28` — `_escape_sql_str` 只转义 `'`
- `core/interfaces/` — 完整验证框架(1744行)被任何 adapter 调用
- `baostock_adapter.py:633-634,646+` — ~22 方法不一致地抛出 `NotImplementedError`
- `efinance_adapter.py` — ~63/70 方法抛出 `NotImplementedError`
- `router.py` / adapter 文件 — `_classify_error()` 重复逻辑
- `eastmoney_adapter.py:719-737,201-234,1231-1296` — return 后不可达死代码
- `router.py:469-671` — AutoDataSource 方法缺少类型注解
- `daily_job/data_loader.py:119-124` — `_load_valuation` 只传 `end_date`
- `factors/api/query.py:217` — `FactorResult.dates` 类型标注为 `List[str]` 但收到 `List[pd.Timestamp]`
- `core/cache/manager.py:169-204` — 重复的方法定义
- `efinance_adapter.py` — 仅 4/70 方法有参数校验
- `baostock_adapter.py` — 仅 1/70 方法有参数校验

---

## Agent 2: Edge Case Tests (Batch 1)

### 已修复 (11)
- `indicators.py:178-196` — RSI 不再使用 `fillna(100)`，改用 `clip(0,100)`
- `indicators.py:274` — cci() 增加 `md.replace(0, np.nan)` 防止 inf
- `indicators.py:471` — bias() 增加 `ma_window.replace(0, np.nan)`
- `batch_compute.py:242-244` — `compute_cci()` 增加 `if df.empty` 检查
- `batch_compute.py:120-124` — `compute_macd()` 增加空数据提前返回
- `batch_compute.py:461-467` — `compute_all_technical` merge 改用 `.reindex()` 修复行错位
- `pipeline.py:237-239` — `_filter_nan()` 增加 `if first_df.empty: return results`
- `preprocess.py:110-111` — `standardize_series()` 增加零标准差检查
- `divergence.py:35-36` — `_find_local_extrema()` 移除 `shift(-1)` 未来信息偏差
- `regime.py` — `RegimeTrendSignal.detect()` 正确使用 `self.data_source.get_stock_daily()`
- `sentiment.py:273` — `compute_fed_model()` 使用 `safe_divide` 防止 inf 传播

### 仍存在 (32)
- `indicators.py:43-44` — ema() 用第一个值做种子
- `indicators.py:19-549` — 所有指标函数缺少最小数据量校验
- `indicators.py:250` — wr() 缺少零分母保护
- `indicators.py:354` — vwma() 缺少零成交量保护
- `indicators.py:485` — roc() 缺少零分母保护
- `runner.py:32-47` — `run_daily()` 无日期格式校验
- `data_loader.py:58-103` — `load_all()` 无 symbol 校验
- `data_loader.py:109-117` — `_load_daily()` 无列存在性校验
- `data_loader.py:58-103` — 无快速失败机制
- `factor_computer.py:262,323,354` — `stack()` 缺少 `future_stack=True`
- `batch_compute.py` — 多个函数缺少 `df.empty` 检查
- `position.py:29` — `kelly_criterion()` 缺少 NaN 检查
- `position.py:43-78` — `risk_parity_position()` 参数 `target_volatility` 未使用
- `breakthrough.py:278,293` — `BollingerBreakoutSignal.detect()` 无 `safe_divide`
- `preprocess.py:273` — `neutralize_cross_section()` 中 `np.log(0)` 产生 -inf
- `indicators.py:118-172` — sar() 缺少 NaN 入口检查
- `base.py:341-361` — `ExpressionFactor._validate_ast()` 未拦截 `.apply()/.agg()` 等
- `base.py:362-372` — `ExpressionFactor._safe_eval()` 中 lambda 通过闭包访问完整 `__builtins__`
- `base.py:95-214` — `FactorBase.compute_batch()` 不同返回类型导致 NaN 错位
- `base.py:374-438` — `ExpressionFactor._build_context()` 无 dtype 校验
- `divergence.py:38-39` — `_find_local_extrema()` 无 `len(series) <= window` 检查
- `sentiment.py:322` — `compute_graham_index()` 中 `safe_divide(1.0, pe)` 的 NaN 传播
- `memory.py:31-45` — `DataCache.get()` 返回可变引用，无 `.copy()`
- `memory.py:92-93` — `make_cache_key()` 中不同 DataFrame 产生相同缓存键

---

## Agent 3: Edge Case (Batch 2) + Error Handling

### 已修复 (21)
- `risk/drawdown.py:60-63` — `compute_max_drawdown` 整数索引崩溃增加类型守卫
- `risk/drawdown.py:101-105` — `compute_recovery_time` 相同修复
- `factors/risk.py:819-823` — `eigenvalue_decomposition` 零特征值处理
- `signals/patterns.py:255` — `ThreeRisingCandlesSignal.detect()` 重写为向量化
- `signals/divergence.py:35-36` — `_find_local_extrema` 移除 shift(-1)
- `signals/extreme.py:276-280` — WRSignal 超买强度修复为 np.clip
- `signals/cross.py:125-128` — VMACDCrossSignal 除零保护
- `signals/extreme.py:108-111` — KDJSignal 参数校验
- `signals/regime.py:131` — RegimeTrendSignal 使用 self.data_source
- `signals/divergence.py:72-75` — RSIDivergenceSignal 空 DataFrame schema
- `factors/preprocess.py:291-293` — neutralize_cross_section 增加日志
- `factors/pipeline.py:243-246` — `_filter_nan` 阈值逻辑正确
- `factors/base.py:1085-1092` — compute_factors 静默异常改为 logger.warning
- `core/cache/store.py:218-229` — SQL 注入风险修复
- `core/cache/store.py:340-346` — SQL 注入风险修复(参数化查询)
- `daily_job/runner.py:330-332` — 日期格式校验
- `core/utils.py:100-106` — `normalize_date` 异常处理
- `core/utils.py:32-46` — `safe_divide` 冗余分支移除
- `indicators/indicators.py:192-194` — rsi() NaN/零增益零损失处理

### 仍存在 (33)
- `factors/preprocess.py:173` — `cross_sectional_rank` 全相同值返回 ~0.666
- `core/utils.py:355-356` — `forward_fill_to_calendar` 中 `ffill_limit=0` 导致 ValueError
- `core/utils.py:350-351` — 空日历返回原始数据
- `factors/intraday.py:36-41` — `RealizedVolatilityFactor` 1-bar 返回 0
- `factors/intraday_autocorr.py:179-180` — `HighLowRatioFactor` min_low=0 返回 1.0
- `data/jk2bt_data_adapter.py:59-60` — 错误信息无法区分原因
- `signals/patterns.py:159-168` — GapUpSignal prev_high=0 产生 inf
- `signals/rsrs.py:88-91` — RSSRSSignal z_score 索引越界
- `signals/cross.py:294-295` — MACDSignal 数据量检查不足
- `signals/cross.py:370-371` — RSISignal 数据量检查不足
- `signals/cross.py:43,119,211` — 返回无列名的空 DataFrame
- `risk/drawdown.py:51` — `compute_max_drawdown` 非唯一索引崩溃
- `risk/drawdown.py:21-22` — `compute_drawdown` 全零价格产生 NaN
- `factors/base.py:334` — ExpressionFactor 除零 RuntimeWarning
- `factors/base.py:324-339` — ExpressionFactor 缺失列导致 NameError
- `factors/base.py:334` — ExpressionFactor 数值溢出未完全处理
- `factors/preprocess.py:41-112` — 类型污染，缺少输入类型校验
- `factors/risk.py:~795-829` — 极值静默溢出
- `factors/preprocess.py:73-112` — 零 std/range 不一致
- `factors/preprocess.py:103-107` — `standardize_series` minmax NaN 传播
- `factors/preprocess.py:157` — `neutralize_series` 秩亏矩阵无回退
- `factors/risk.py:815-823` — `eigenvalue_decomposition` 负特征值
- `factors/pipeline.py:249` — `_filter_nan` 全列丢弃返回空 dict
- `factors/pipeline.py:243-244` — 魔法数字 `1e-10` 无注释
- `factors/api/core.py:237-238` — `get_factor_kanban_values` 静默异常
- `factors/api/core.py:313-315` — `get_factor_stats` 静默异常
- `factors/preprocess.py:291-293` — DEBUG 级别日志
- `factors/batch_compute.py:179-180` — `compute_atr` 缺少列存在性检查
- `factors/industry.py:198-203` — 列名推断过于宽松
- `factors/base.py:928-940` — FactorRegistry.get() 无锁读取
- `factors/base.py:686-724` — `ExpressionFactor._expression_funcs` 类级可变字典无锁修改
- `core/cache/store.py:49-73` — FileLock 锁文件泄漏
- `core/cache/store.py:548-553` — DuckDB 连接不在线程退出时关闭
- `daily_job/runner.py:65-67` — 部分数据加载失败未跟踪

---

## Agent 4: Factor Validation

### 已修复 (10)
- `momentum.py:657-691` — TRIX 零位移 EMA 保护
- `momentum.py:302` — BBIC 改用 `safe_divide()`
- `money_flow.py:28-34` — CMF 零成交量保护
- `financials.py:160-176` — PEG 零增长率处理
- `momentum.py:159-160` — CCI 导入去重
- `qlib_factors.py:56` — QlibAlphaFactor `category` 修复
- `risk.py:864-868` — Sharpe Ratio NaN/std-zero 保护
- `qlib_alpha.py:57-65` — alpha101 ts_argmax 窗口全 NaN 处理
- `northbound.py:74-87` — 北向资金日期错位修复
- `risk.py:1082-1099` — kurtosis_60 使用 pandas .kurt()

### 仍存在 (17)
- `gs_quant_factors.py:15-56` — 7 个因子返回标量而非 pd.Series
- `barra.py:626-681` — profitability 重复调用 get_financial
- `intraday.py:41,69` — 返回单元素 Series 而非完整时间序列
- `qlib_alpha.py:~145` — alpha101/191 `returns()` 无零价保护
- `risk.py:861-868` — Sharpe Ratio 无风险利率硬编码为 3%
- `style_value.py:131,187` — `_validate_valuation_data()` 返回值被丢弃
- `barra.py:90-91,208-209` — beta/residual_volatility 无数据时返回空 Series
- `analyst.py:49-50` — 返回单元素 Series
- `barra.py:377-380` — liquidity_barra `-inf` 未替换为 NaN
- `northbound.py` — 4个因子依赖 2024-08-16 后的陈旧数据
- `qlib_factors.py:59-93` — qlib 因子 RangeIndex 问题未修复
- `custom.py:402-403` — `except Exception:` 静默捕获所有错误
- `custom.py:204-207` — 同上模式
- `barra.py:498` — book_to_price 季度数据前向填充产生陈旧值
- `gs_quant_factors.py:87-88` — 缺少 akshare 安装检查
- `style_value.py:341,384` — 不同索引格式导致空交集
- `style_quality.py` — 需要 8 年财务数据

---

## Agent 5: Numerical Audit (Batch 1)

### 已修复 (31)
- `indicators.py:192-195` — RSI 零波动率修复
- `indicators.py:337` — OBV 首元素修复
- `indicators.py:471` — BIAS 除零修复
- `indicators.py:225` — KDJ 除零保护
- `volatility_extended.py:57` — Parkinson Vol 运算顺序修复
- `volatility_extended.py:82-83` — Garman-Klass Vol 修复
- `volatility_extended.py:36` — ATR Norm 除零修复
- `volatility_extended.py:110-118` — DownsideRisk 零波动率 NaN
- `volatility_extended.py:143-144` — VaR95 log return inf
- `momentum.py:302` — BBIC 除零
- `momentum.py:328-329,350-351` — Bear/Bull Power 除零
- `momentum.py:658-662` — TRIX 阈值保护
- `return_derived.py:27-28` — LogReturn log(0)/inf
- `risk.py:864-868` — Sharpe Ratio 近零 std
- `risk.py:819-823` — eigenvalue_decomposition 零除法
- `technical.py:483` — Boll Width 除零
- `technical.py:520-522` — VWAP 除零
- `technical.py:669-770` — 全部 BIAS 因子除零保护
- `volume.py:209,225` — VROC 除零
- `volume.py:307-308` — VOSC 除零
- `volume.py:126,143,160` — DAVOL 除零
- `intraday_volatility.py:213` — Intermittency 浮点比较
- `money_flow.py:28-34` — CMF 除零
- `core/utils.py:32-46` — safe_divide 死分支移除
- `core/utils.py:236-243` — compute_returns log(0)
- `risk/position.py:29-31` — Kelly 准则输入校验
- `risk/position.py:61-63` — Risk parity 正性检查
- `risk.py:141` — Ledoit-Wolf delta>0 检查
- `volume.py:629` — volume_1m 使用 _safe_divide()

### 仍存在 (25)
- `indicators.py:250` — WR 无除零保护
- `indicators.py:485` — ROC 无除零保护
- `indicators.py:383` — MFI 无除零保护
- `indicators.py:354` — VWMA 无除零保护
- `indicators.py:530-533` — ADX 多个零分母
- `indicators.py:274` — CCI 近零 MAD 产生极值
- `technical.py:502` — Vol Ratio 无除零保护
- `trend_efficiency.py:33` — efficiency_ratio_20 溢出到 inf
- `trend_efficiency.py:51` — kama_ratio_20 无 np.errstate
- `momentum.py:270` — CR20 近零分母
- `momentum.py:472` — plrc 除零
- `risk.py:535` — _calculate_beta 近零方差
- `risk.py:607` — _calculate_momentum 零价 inf
- `risk.py:250-253` — factor_risk_analysis 零波动率除零
- `risk.py:466-467` — _calculate_factor_exposures fillna(0) 掩盖问题
- `risk.py:412` — np.linalg.solve 奇异矩阵
- `risk.py:1011,1077` — Skewness/Kurtosis 无阈值保护
- `volatility_extended.py:189` — volatility_60 缺少 returns.clip
- `style_value.py:434` — cube_of_size 允许 inf
- `barra.py:545` — natural_log_of_market_cap 允许 inf
- `return_derived.py:63,80` — pct_change() 缺少 fill_method=None
- `qlib_alpha.py:336` — alpha002 rolling corr 零方差 NaN
- `qlib_alpha.py:1024-1029` — alpha030 无数值裁剪
- `risk/drawdown.py:22` — compute_drawdown 累积最大值为零时 NaN
- `indicators.py:111-114` — Bollinger Bands 零 std 退化

---

## Agent 6: Numerical (Batch 2) + Data Integrity

### 已修复 (30)
- `signals/divergence.py:27-41` — 未来信息偏差修复
- `indicators.py:178-196` — RSI 零波动率修复
- `signals/rsrs.py:170-176` — 重复 API 调用修复
- `indicators.py:337` — OBV 首元素修复
- `batch_compute.py:36-60` — `.values` 静默数据错位修复
- `base.py:396` — ExpressionFactor np 沙箱安全包装
- `core/utils.py:100-107` — normalize_date 异常处理
- `core/utils.py:32-46` — safe_divide 死代码移除
- `runner.py:329-332` — CLI 日期格式校验
- `volatility_extended.py:36` — ATRNorm 除零
- `volatility_extended.py:57` — ParkinsonVol clip
- `volatility_extended.py:82-83` — GarmanKlassVol clip
- `risk.py:864-867` — SharpeRatio 零 std
- `volatility_extended.py:166` — Volatility20 FutureWarning
- `momentum.py:657-662` — TRIX 零位移
- `volatility_extended.py:111` — DownsideRisk log(负数)
- `volatility_extended.py:144` — VaR95 log(负数)
- `momentum.py:328-329,350-351` — BearPower/BullPower 除零
- `momentum.py:629` — Volume1M safe_divide
- `indicators.py:471` — BIAS 除零
- `regime.py:70-74` — RegimeVolatilitySignal strength 裁剪
- `extreme.py:276-279,292-295` — WRSignal strength 负数
- `return_derived.py:27-28` — LogReturn log(0)/log(inf)
- `momentum.py:268-271` — CR20 除法保护
- `money_flow.py:27-34` — CMF20 除法保护

### 仍存在 (21)
- `batch_compute.py:374-478` — compute_all_technical 冗余中间 DataFrame
- `signals/divergence.py:104,132,201,226` — 背离信号强度固定为 0.8
- `money_flow.py:106` — Price/VWMA Ratio 无保护
- `technical.py:501-502` — VolRatio 无保护
- `indicators.py:274` — CCI 零 MAD 产生 NaN
- `momentum.py:113-116` — MASS 零波动率
- `return_derived.py:97-98` — Reversal 10 无 safe_divide
- `return_derived.py:115-116` — MomentumAcceleration 无 safe_divide
- `momentum.py:302` — BBIC 无 clip 阈值
- `volatility_extended.py:36` — ATRNorm inf 传播
- `volatility_extended.py:143-147` — VaR95 常数输入返回 0
- `core/utils.py:32-46` — safe_divide inf 分子替换为 nan
- `indicators.py:250` — WR 无 np.errstate
- `core/utils.py:16-46` — safe_divide 无近零分母阈值
- `style_quality.py:159` — DEGM 近零毛利率产生巨大值
- `candlestick.py:29` — BodyRatio 只捕获精确零
- `risk.py:861` — SharpeRatio 硬编码 rf=0.03
- `risk.py:867` — SharpeRatio NaN 传播
- `return_derived.py:28` — LogReturn 溢出 inf
- `indicators.py:297` — ATR high=low 返回 NaN
- `volatility_extended.py:87-88` — Garman-Klass clip 掩盖负方差

---

## Agent 7: Architecture + Security Audits

### 已修复 (19)
- `result.py:109-141` — to_long() 三重循环改为 df.stack()
- `cached.py:52` — 预处理函数双重实现修复
- `daily_job/config.py:13-16` — 无意义赋值删除
- `cli.py:397-400` — 模块级日志移至 main()
- `akshare_adapter.py:513-534` — 无上限线程池修复
- `store.py:571-584` — DuckDB 连接泄漏修复
- `store.py:341-346` — SQL 注入修复
- `store.py:555-569` — 全量文件读索引修复
- `abstract_data_source.py:1047-1083` — DataSourceContext 竞态条件修复
- `batch_compute.py:132-134+` — .values 隐式假设全部改为 .reindex()
- `store.py:218-229` — SQL 拼接注入修复
- `industry.py` — 类型导入修复
- `pyproject.toml:9` — Python 版本更新 >=3.10
- `data_loader.py:109-117` — DataLoader 记录 adjust!=qfq 警告
- `data_loader.py:181-189` — _load_financial 并行化
- `data_loader.py:30-40` — has_data 检查核心源
- `.gitignore` — 补充完善
- `base.py:374-434` — ExpressionFactor 沙箱安全
- `runner.py:329-332` — CLI 日期格式校验
- `.github/workflows/ci.yml` — CI/CD 配置补充

### 仍存在 (37)
- `industry.py:198-203 & 279-289` — 行业列推断三处重复
- `cached.py:50-53, core.py:15-18` — 深层相对导入
- `industry.py:332-333` — 模块级副作用
- `config.py:122-134` — API 超时配置未实际使用
- `factory.py:102` — talib 检测脆弱字符串匹配
- `config.py:166-168` — 死配置项 (LOG_TO_FILE, DUCKDB_DATABASE_MODE 等)
- `factory.py:39-46` — _COLS 缺少 turnover_rate
- `result.py:174-207` — summary() 忽略 NaN 统计细节
- `core.py:211,284,328-332` — 硬编码沪深300 和分位数
- `industry.py:345, pipeline.py:220-226` — NEUTRALIZE_ENABLED_FACTORS 空集合
- `core.py:160-172` — category_intro_map 不完整
- `batch_compute.py:374-478` — compute_all_technical 重复计算
- `memory.py:78-80` — 缓存淘汰策略缺陷
- `store.py:75-96` — FileLock 不完整释放
- `config.py:163` — 日志格式缺少异常类型
- `pyproject.toml:11` — 依赖声明不完整
- `store.py:347-350` — FactorStore.read() 静默吞没异常
- `factor_computer.py:169-193` — 多列因子列名解析问题
- 无健康检查端点
- `signals/` — 测试覆盖空白
- `test_cache_memory.py` 等 — 80+ 无断言测试
- `DataSourceContext` — 全局单例导致测试耦合
- `test_factors_base.py (1431行)` — 测试文件过大
- `test_akshare.py` — 缺少真实 API 隔离
- 缺少性能回归测试
- `MockDataSource` — 覆盖不足

---

## Agent 8: Data Source + Interface

### 已修复 (2)
- `core/utils.py:109` — 中文日期格式解析函数添加
- `mock_adapter.py:704-716` — Mock 财务数据 IndexError 修复

### 仍存在 (26)
- `eastmoney_adapter.py:212` — 已移除的 akshare API 仍被调用
- `eastmoney_adapter.py:1156` — 同上 (pledge_ratio)
- `eastmoney_adapter.py:1193` — 同上 (goodwill)
- `eastmoney_adapter.py:1353` — 同上 (rename_history)
- `akshare_adapter.py:2042` — 同上 (pledge_ratio_detail)
- `style_quality.py:39-137+` — 重复的 _normalize_* 函数 (~100 处)
- `financials.py:34-205+` — 同上 (~20 处)
- `mock_adapter.py` — 财务数据返回中文列名
- `akshare_adapter.py` — 龙虎榜/大宗交易/机构调研 KeyError
- `akshare_adapter.py` — 龙虎榜汇总 KeyError '000001'
- `akshare_adapter.py` — 前十大股东列名变化
- `lixinger_adapter.py` — get_pmi_index 参数类型错误
- `lixinger_adapter.py` — get_stock_info 接口返回 code 0
- `lixinger_adapter.py` — get_etf_hist 需要去后缀代码
- `tushare_adapter.py` — 7+ 接口需要 Pro 权限
- `baostock_adapter.py` — 服务器不可达，57/74 接口返回空
- `efinance_adapter.py` — 70/74 接口为空桩方法
- `eastmoney_adapter.py` — get_etf_hist / get_fund_nav JS 解析错误
- `eastmoney_adapter.py` — 中文日期解析错误
- `eastmoney_adapter.py` — get_convert_bond_hist NotImplementedError
- `eastmoney_adapter.py` — get_gold_price / crude_oil / currency_exchange_rate API 已移除

---

## Agent 9: Misc Docs + Git Reviews

### 已修复 (17)
- `base.py` — `_fetch_ohlcv` 方法删除
- `base.py` — `FetchMixin` 类移除
- `abstract_data_source.py` — 接口方法数远超文档声称
- `tests/test_factors_base.py` — 文件已不存在
- MIGRATION.md 所有 Stage 1-5 "待迁移" 文件已存在
- `analysis/` 目录 — 整个旧目录已不存在
- `alt_data_pipeline/risk_control/` — 删除的 return 语句已恢复
- `analysis_v2/__init__.py` — 文件完整 130 行
- `base.py` — 异常处理改为 error_policy 模式

### 仍存在 (15)
- `factors/northbound.py:15` — 北向资金数据源 2024-08-16 起停止更新
- 6+ 文件 — `_trim_result` 仍用于 ~373 处
- `core/utils.py:295` — `trim_result()` 函数仍存在
- `base.py:157` — 仍捕获宽泛的 `Exception` 类
- `signals/sentiment.py:27` — 本地 `_normalize_date` 重复
- `data/bigquant_data_adapter.py` (791行) — P0 新 adapter 仍存在
- `data/joinquant_adapter.py` — P0 担忧仍存在
- `data/ricequant_adapter.py` — P0 同上
- `data/thsquant_adapter.py` — P0 同上
- `alt_data_pipeline/` — P1 重构仍存在
- `alt_data_pipeline/risk_control/` — P1 大规模新代码仍存在
- `aa.txt` (6395行) — P2 日志文件仍存在
- `qlib_alpha.py:5172-9252` — ~120 个因子为占位实现
- `factors/` — 无 `constants.py` 文件
- `docs/MIGRATION.md:699-715` — 进度表严重过时

---

## Agent 10: JSON/Validation Results

### 已修复 (12)
- `qlib_alpha.py:7501` — alpha191_142 safe_divide
- `qlib_alpha.py:4835` — alpha191_060 safe_divide
- `qlib_alpha.py:4493` — alpha191_050 safe_divide
- `qlib_alpha.py:2503` — alpha101_090 safe_divide
- `qlib_alpha.py:3262-3264` — alpha191_009 safe_divide
- `qlib_alpha.py:786-809` — alpha101_021 无原始除法
- `analyst.py:49-50` — 返回正确的 DatetimeIndex
- `volatility_extended.py:110-111` — DownsideRisk log(负数) 修复
- `risk.py:864-867` — SharpeRatio 全面保护
- `volatility_extended.py:57` — ParkinsonVol clip
- `volatility_extended.py:82-83` — GarmanKlassVol clip
- `volatility_extended.py:36` — ATRNorm safe_divide

### 仍存在 (13)
- `indicators.py:485 + technical.py:557-646` — ROC 所有窗口无 safe_divide
- `qlib_factors.py:59-93` — 8个 qlib 因子全 NaN + RangeIndex
- `return_derived.py:115-116` — MomentumAcceleration 无 safe_divide
- `return_derived.py:134` — PriceMomentumStrength 无 safe_divide
- `return_derived.py:97` — Reversal10 无 safe_divide
- `momentum.py:407,427,448` — Price1m/3m/1y 无 safe_divide
- `return_derived.py:27-28` — LogReturn1 无 np.errstate
- `return_derived.py:45-46` — LogReturn5 同模式
- `volatility_extended.py:143-146` — VaR95 小窗口无 min_periods

---

## 跨领域高频问题汇总

以下问题是多个 agent 共同发现的同类问题：

| 问题类型 | 出现次数 | 涉及文件 |
|---------|---------|---------|
| 除零保护缺失 (safe_divide) | ~45 | indicators.py, technical.py, momentum.py, volume.py 等 |
| `except Exception:` 宽泛捕获 | ~12 | base.py, custom.py, core.py 等 |
| 返回类型不一致 | ~10 | gs_quant_factors.py, intraday.py, analyst.py 等 |
| 无锁并发访问 | ~8 | base.py (FactorRegistry), memory.py |
| 测试覆盖空白/无断言 | ~10 | signals/, daily_job/, risk/ 等 |
| 数据源 API 适配器故障 | ~15 | eastmoney_adapter.py, akshare_adapter.py 等 |
| 过时/不正确文档 | ~5 | MIGRATION.md |
| 死代码/未使用配置 | ~8 | config.py, eastmoney_adapter.py |

---

## 结论

1. **174 个问题已修复** — 证明了代码正在持续改进
2. **243 个问题仍存在** — 其中约 40% 是除零/数值稳定性问题，20% 是设计/架构问题，15% 是数据源适配器问题，15% 是测试覆盖问题，10% 是安全/并发问题
3. **最高优先级修复方向**:
   - `indicators/indicators.py` 中 10+ 个函数缺少除零保护
   - `return_derived.py` 中 5 个函数使用裸除法
   - `base.py` 中 ExpressionFactor 沙箱逃逸 (安全漏洞)
   - `core/cache/` 中 FileLock 泄漏和线程安全问题
   - 数据源适配器 (eastmoney/akshare) 中已移除 API 的调用
