# 模块架构图：包 → 类依赖关系

> 所有图使用 Mermaid 格式，支持 GitHub / Markdown 渲染。
> 虚线 `-.->` 表示跨包依赖，实线 `-->` 表示包内继承/组合。

---

## 1. `core/` — 基础层：配置、类型、存储、缓存

```mermaid
flowchart TD
  subgraph core["core/ 包"]
    direction TB

    Config["config.py<br/>CACHE_DIR, FACTOR_CACHE_DIR<br/>MARKET_DATA_DIR, ..."]
    Types["types.py<br/>OHLCV, Signal, FactorValue<br/>BarEvent, BacktestResult<br/>StrategyProtocol, DataSourceProtocol"]
    FactorCache["factor_cache.py<br/>FactorCache"]
    CacheManager["cache/manager.py<br/>CacheManager"]
    StoreManager["store/manager.py<br/>StoreManager"]
    ParquetStore["store/parquet.py<br/>ParquetReader/Writer"]
    DuckDBStore["store/duckdb.py<br/>DuckDBQuery"]
    RunContext["run_context.py<br/>RunContext"]
    FieldMapping["field_mapping.py<br/>apply_field_mapping()"]
    ICCore["ic_core.py<br/>cross_sectional_ic(),<br/>ic_decay(), ic_summary()"]
    FactorCorr["factor_correlation.py<br/>compute_factor_correlation()"]
    Metrics["metrics.py<br/>sharpe_ratio(), max_drawdown()"]
    CLIOutput["cli_output.py<br/>header(), info()"]
    StrategyConfig["strategy_config.py<br/>StrategyConfig"]
    Registry["registry.py<br/>Registry"]
    ExprEval["expression/<br/>compile_formula(),<br/>evaluate()"]
    Parallel["parallel.py<br/>ParallelExecutor"]
    Panel["panel.py<br/>PanelOps"]
    Symbols["symbols.py<br/>SymbolResolver"]
    FastIC["fast_ic.py<br/>FastIC"]
  end

  subgraph external["依赖的外部包"]
    DataAbstract["data/<br/>AbstractDataSource"]
  end

  FactorCache -.-> StoreManager
  StoreManager --> ParquetStore
  StoreManager --> DuckDBStore
  CacheManager --> StoreManager
  ICCore -.-> Types
  FactorCorr -.-> Types
  Metrics -.-> Types
  Config -.-> RunContext
  ExprEval -.-> Types

  note["说明：core 依赖 data（懒加载 AbstractDataSource）<br/>其他包均依赖 core"]
```

---

## 2. `data/` — 数据源层：多源适配器、路由

```mermaid
flowchart TD
  subgraph data["data/ 包"]
    direction TB

    Abstract["abstract_data_source.py<br/>AbstractDataSource<br/>DataSourceContext"]
    MixinMarket["MarketDataMixin"]
    MixinFinancial["FinancialMixin"]
    MixinValuation["ValuationMixin"]
    MixinMacro["MacroMixin"]
    MixinMoneyFlow["MoneyFlowMixin"]
    MixinIndex["IndexIndustryMixin"]
    MixinConcept["ConceptMixin"]
    MixinFund["FundMixin"]
    MixinShareholder["ShareholderMixin"]
    MixinNews["NewsMixin"]
    MixinRealTime["RealTimeMixin"]
    MixinTradingEvent["TradingEventMixin"]
    MixinCorporateEvent["CorporateEventMixin"]
    MixinAuxiliary["AuxiliaryMixin"]

    Storage["storage.py<br/>StorageDataSource"]
    Router["router.py<br/>AutoDataSource"]
    AKShare["akshare_adapter.py<br/>AKShareDataSource"]
    Tushare["tushare_adapter.py<br/>TushareDataSource"]
    BaoStock["baostock_adapter.py<br/>BaoStockDataSource"]
    EastMoney["eastmoney_adapter.py<br/>EastMoneyDataSource"]
    JoinQuant["joinquant_adapter.py<br/>JoinQuantDataSource"]
    RiceQuant["ricequant_adapter.py<br/>RiceQuantDataSource"]
    EFinance["efinance_adapter.py<br/>EFinanceDataSource"]
    Lixinger["lixinger_adapter.py<br/>LixingerDataSource"]
    BigQuant["bigquant_data_adapter.py<br/>BigQuantDataSource"]
    Mootdx["mootdx_adapter.py<br/>MootdxDataSource"]
    THSQuant["thsquant_adapter.py<br/>THSQuantDataSource"]
    NewsNow["newsnow_adapter.py<br/>NewsNowDataSource"]

    FieldMerge["field_merge.py<br/>FieldMergeEngine"]
    ProviderReg["provider_registry.py<br/>discover_methods()"]
    SessionCache["session_cache.py<br/>SessionDataSource"]
  end

  subgraph core["core/"]
    CoreConfig["config"]
    CoreTypes["types"]
    CoreCache["cache/memory"]
    CoreStore["store"]
    CoreSymbols["symbols"]
  end

  Abstract --> MixinMarket
  Abstract --> MixinFinancial
  Abstract --> MixinValuation
  Abstract --> MixinMacro
  Abstract --> MixinMoneyFlow
  Abstract --> MixinIndex
  Abstract --> MixinConcept
  Abstract --> MixinFund
  Abstract --> MixinShareholder
  Abstract --> MixinNews
  Abstract --> MixinRealTime
  Abstract --> MixinTradingEvent
  Abstract --> MixinCorporateEvent
  Abstract --> MixinAuxiliary

  AKShare -.-> Abstract
  Tushare -.-> Abstract
  BaoStock -.-> Abstract
  EastMoney -.-> Abstract
  JoinQuant -.-> Abstract
  RiceQuant -.-> Abstract
  EFinance -.-> Abstract
  Lixinger -.-> Abstract
  BigQuant -.-> Abstract
  Mootdx -.-> Abstract
  THSQuant -.-> Abstract
  NewsNow -.-> Abstract
  Storage -.-> Abstract

  Router --> AKShare
  Router --> Tushare
  Router --> Storage
  Router --> BaoStock
  Router --> EastMoney
  FieldMerge -.-> Storage

  Abstract -.-> CoreConfig
  Abstract -.-> CoreTypes
  Storage -.-> CoreStore
  Router -.-> CoreCache
  ProviderReg -.-> CoreTypes
```

---

## 3. `indicators/` — 纯函数技术指标

```mermaid
flowchart TD
  subgraph indicators["indicators/ 包"]
    direction TB

    Pure["indicators.py<br/>ma(), ema(), macd(), rsi()<br/>kdj(), boll(), atr(), adx()<br/>cci(), sar(), obv(), mfi()<br/>cross_up(), cross_down()"]
    Talib["talib_wrapper.py<br/>talib_* 包装函数"]
    GSQuant["gs_quant.py<br/>GS-Quant 风格因子"]
    Qlib["qlib.py<br/>Qlib alpha 提取"]
    Pattern["pattern_detection.py<br/>形态检测"]
    Kernels["kernels/<br/>Numba 核"]
  end

  note["⚠️ 零内部依赖 — 纯函数<br/>无任何 analysis_v2 内部 import"]
```

---

## 4. `factors/` — 因子计算

```mermaid
flowchart TD
  subgraph factors["factors/ 包"]
    direction TB

    Base["base.py<br/>FactorBase(ABC)<br/>FactorRegistry"]
    API["api/core.py<br/>FactorAPI"]
    CachedAPI["api/cached.py<br/>CachedFactorAPI"]
    QueryBuilder["api/query.py<br/>CachedQueryBuilder"]
    Result["api/result.py<br/>FactorResult"]
    Pipeline["pipeline.py<br/>FactorPipeline<br/>PostProcessStep"]
    Factory["factory.py<br/>IndicatorFactor<br/>create_factor()"]
    Preprocess["preprocess.py<br/>Preprocessor"]
    MacroBase["macro_base.py<br/>MacroFactorBase"]
    ExprCompiler["expression/compiler.py<br/>compile_formula()"]
    ExprCompute["expression/compute.py<br/>compute_formula()"]
    ExprEval["expression/evaluator.py<br/>evaluate()"]

    subgraph factors_impl["因子实现"]
      Momentum["momentum.py"]
      Technical["technical.py"]
      Volume["volume.py"]
      Volatility["volatility_extended.py"]
      Barra["barra.py"]
      Qlib["qlib_alpha.py"]
      MoneyFlow["money_flow.py"]
      Sentiment["sentiment.py"]
      Financials["financials.py"]
      Candlestick["candlestick.py"]
      Risk["risk.py"]
      StyleValue["style_value.py"]
      StyleGrowth["style_growth.py"]
      StyleQuality["style_quality.py"]
      Macro["macro.py"]
      Industry["industry.py"]
      Defense["defense_*.py 系列"]
      Intraday["intraday*.py 系列"]
    end
  end

  subgraph core["core/"]
    CoreConfig["config"]
    CoreTypes["types"]
  end

  subgraph indicators["indicators/"]
    Indicators["ma, ema, macd, rsi..."]
  end

  API -.-> Base
  CachedAPI --> API
  CachedAPI --> QueryBuilder
  QueryBuilder --> Result
  Pipeline -.-> Base
  Factory -.-> Base
  MacroBase -.-> Base
  Preprocess -.-> Base

  factors_impl -.-> Base
  factors_impl -.-> Indicators
  factors_impl -.-> CoreConfig
  ExprCompiler -.-> ExprEval
  ExprCompute --> ExprCompiler

  Base -.-> CoreConfig
  Base -.-> CoreTypes
```

---

## 5. `signals/` — 信号检测

```mermaid
flowchart TD
  subgraph signals["signals/ 包"]
    direction TB

    Base["base.py<br/>SignalBase(ABC)<br/>SignalDetector<br/>SignalRegistry"]
    Cross["cross.py<br/>MACrossSignal, EMACrossSignal<br/>MACDSignal, RSISignal"]
    Breakthrough["breakthrough.py<br/>BreakoutSignal<br/>BollingerBreakoutSignal"]
    Divergence["divergence.py<br/>MACDDivergenceSignal<br/>RSIDivergenceSignal"]
    Candlestick["candlestick.py<br/>DojiSignal, HammerSignal,<br/>EngulfingSignal, ..."]
    Patterns["patterns.py<br/>GoldenCrossSignal, DeathCrossSignal<br/>HeadShouldersTopSignal, ..."]
    Trend["trend_signals.py<br/>ADXTrendSignal, SuperTrendSignal<br/>IchimokuSignal, DonchianChannelSignal"]
    VolatilitySignals["volatility_signals.py<br/>VolatilityRegimeSignal<br/>TailRiskSignal"]
    VolumeSignals["volume_signals.py<br/>OBVDivergenceSignal<br/>MFIExtremeSignal"]
    Extreme["extreme.py<br/>BIASExtremeSignal, KDJSignal"]
    Regime["regime.py<br/>RegimeTrendSignal, RegimeVolatilitySignal"]
    RSRS["rsrs.py<br/>RSRSSignal, RSRSIndexSignal"]
    Fundamental["fundamental.py<br/>PERatioSignal, PBRatioSignal<br/>ROEExtremeSignal, ..."]
    Events["events.py<br/>EarningsCalendarSignal<br/>DividendExDateSignal, ..."]
    Sentiment["sentiment.py<br/>CrowdingRatioSignal<br/>FedModelSignal, ..."]
    SmartMoney["smart_money.py<br/>DragonTigerSignal<br/>BlockDealSignal, ..."]
    CrossSectional["cross_sectional.py<br/>ConceptRotationSignal<br/>IndustryMomentumSignal"]
    MarketBreadth["market_breadth.py<br/>AdvanceDeclineSignal<br/>McClellanOscSignal"]
    SupportResistance["support_resistance.py<br/>SupportBounceSignal<br/>PivotPointSignal"]
    Calendar["calendar.py<br/>MonthEffectSignal<br/>ExpirationDaySignal"]
    Hedging["hedging.py<br/>PairsCointegrationSignal<br/>SpreadMeanReversionSignal"]
    News["news_signals.py<br/>NewsBurstSignal<br/>SentimentSurgeSignal, ..."]
    Composite["composite.py<br/>EnsembleSignal<br/>MultiSignalConfirmSignal"]
    MTF["multi_timeframe.py<br/>MTFCrossSignal<br/>MTFRSISignal"]
    IntradaySignals["intraday_signals.py<br/>IntradayVWAPSignal<br/>VolumeProfileSignal"]
    Synergy["synergy.py<br/>ThemeResonanceSignal"]
  end

  subgraph indicators["indicators/"]
    Indicators["cross_up, cross_down<br/>macd, rsi, boll..."]
  end

  subgraph core["core/"]
    CoreTypes["types"]
    CoreConfig["config"]
  end

  Cross -.-> Base
  Cross -.-> Indicators
  Breakthrough -.-> Base
  Breakthrough -.-> Indicators
  Divergence -.-> Indicators
  Candlestick -.-> Base
  Patterns -.-> Base
  Trend -.-> Indicators
  VolatilitySignals -.-> Indicators
  VolumeSignals -.-> Indicators
  Extreme -.-> Indicators
  RSRS -.-> Base
  Composite -.-> Base

  Base -.-> CoreTypes
  Base -.-> CoreConfig
```

---

## 6. `factor_batch/` — 批量因子计算

```mermaid
flowchart TD
  subgraph batch["factor_batch/ 包"]
    direction TB

    Types["types.py<br/>BatchConfig, BatchResult"]
    Pipeline["pipeline.py<br/>run() ★ 主入口"]
    Engine["batch_engine.py<br/>FactorBatchEngine<br/>BatchOptions"]
    Data["data.py<br/>has_data(), init_data_source()"]
    RawFormatter["raw_formatter.py<br/>batch_format_raw_data()"]
    Store["store.py<br/>get_factor_store()"]
    Config["config.py<br/>BatchConfig"]
    Audit["_audit.py<br/>AuditLogger"]
    PhaseCompute["_phase_compute.py<br/>compute phase"]
    PhaseWrite["_phase_write.py<br/>write phase"]
    PipelineHelpers["_pipeline_helpers.py"]
    CLI["cli.py<br/>CLI entry"]
    DuckDBParquet["duckdb_parquet.py"]
    Backfill["backfill.py"]
  end

  subgraph core["core/"]
    CoreConfig["config"]
    CoreStore["store"]
  end

  subgraph data["data/"]
    DataSource["abstract_data_source"]
  end

  subgraph factors["factors/"]
    FactorModules["因子计算模块"]
  end

  Pipeline --> Types
  Pipeline --> PhaseCompute
  Pipeline --> PhaseWrite
  Pipeline --> Audit
  Engine --> Pipeline
  Engine --> PipelineHelpers
  Data -.-> CoreStore
  Data -.-> DataSource
  RawFormatter --> CoreConfig
  Store -.-> CoreStore
  PhaseCompute -.-> FactorModules
  CLI -.-> Pipeline
```

---

## 7. `timing_engine/` — 择时引擎

```mermaid
flowchart TD
  subgraph timing["timing_engine/ 包"]
    direction TB

    Engine["engine.py<br/>TimingEngine, ScanResult"]
    Orchestrator["orchestrator.py<br/>SignalOrchestrator, SignalResult"]
    Voting["voting.py<br/>VotingAggregator, VoteSummary<br/>TradingDecision"]
    CrossValidator["cross_validator.py<br/>CrossValidator, ResonanceResult"]
    PositionMonitor["position_monitor.py<br/>PositionMonitor, Position"]
    SignalAccumulator["signal_accumulator.py<br/>SignalAccumulator"]
    OutputFormatter["formatter.py<br/>OutputFormatter"]
    OutputBus["output.py<br/>OutputBus, PrintHandler<br/>JSONHandler, SQLiteHandler"]
    Runner["runner.py<br/>EngineRunner, TimerTrigger<br/>BarTrigger, ReplayTrigger"]
    ScanPipeline["pipeline.py<br/>ScanPipeline"]
    Config["config.py<br/>LiveConfig, VoteThresholds"]
    SignalRunner["signal_runner.py<br/>RealtimeSignalRunner"]
    StockFilter["stock_filter.py<br/>StockFilter"]
    MarketRegime["market_regime.py<br/>MarketRegimeDetector"]
    TradingSim["trading_simulator.py<br/>TradingSimulator"]
    ReplayVerifier["replay_verifier.py<br/>ReplayVerifier"]
    Calibrate["calibrate_pipeline.py<br/>CalibrationPipeline"]
  end

  subgraph core["core/"]
    CoreTypes["types"]
    CoreConfig["config"]
  end

  subgraph signals["signals/"]
    SignalBase["SignalBase"]
  end

  subgraph data["data/"]
    DataSource["AutoDataSource"]
  end

  Engine --> Orchestrator
  Engine --> Voting
  Engine --> CrossValidator
  Engine --> PositionMonitor
  Orchestrator --> SignalAccumulator
  Orchestrator --> SignalRunner
  Voting -.-> Config
  Runner --> Engine
  ScanPipeline --> Engine
  ReplayVerifier --> Engine
  Calibrate --> Engine

  Engine -.-> CoreTypes
  Engine -.-> CoreConfig
  SignalRunner -.-> SignalBase
  SignalRunner -.-> DataSource
```

---

## 8. `backtesting/` — 回测框架

```mermaid
flowchart TD
  subgraph bt["backtesting/ 包"]
    direction TB

    Engine["engine.py<br/>single_factor_backtest()"]
    Runner["runner.py<br/>BacktestRunner"]
    Framework["framework.py<br/>BacktestFramework"]
    Types["types.py<br/>BacktestConfig, UnifiedBacktestResult<br/>QuantileSignalGenerator"]
    Metrics["metrics.py<br/>BacktestMetrics, calculate_metrics()"]
    Comparison["comparison.py<br/>compare_strategies(), BatchResult"]
    MultiFactor["multi_factor.py<br/>multi_factor_backtest()"]
    FactorStrategy["factor_strategy.py<br/>FactorStrategyBacktest"]
    FactorTiming["factor_timing.py<br/>combine_with_timing()"]

    subgraph strategies["strategies/"]
      BaseStrategy["BaseStrategy"]
      EqualWeight["EqualWeightStrategy"]
      MarketCapWeight["MarketCapWeightStrategy"]
      MomentumStrategy["MomentumStrategy"]
      MeanReversion["MeanReversionStrategy"]
      TopKRank["TopKRankStrategy"]
      MultiFactorLayered["MultiFactorLayeredStrategy"]
      RegimeAware["RegimeAwareStrategy"]
      StrategyRegistry["StrategyRegistry"]
    end

    Sparse["sparse_signal.py<br/>SparseSignalGenerator<br/>daily_hold_backtest()"]
    WalkForward["walk_forward.py<br/>WalkForwardConfig, WalkForwardResult<br/>walk_forward_backtest()"]
    SearchStrategy["search_strategy.py<br/>SearchConfig, random_search()"]
    TradeAnalyzer["trade_analyzer.py<br/>analyze_trades()"]
    StatisticalTests["statistical_tests.py<br/>SignificanceResult<br/>bootstrap_sharpe_ci()"]
    Validation["validation.py<br/>BacktestValidator"]

    subgraph risk["风险管理"]
      RiskBenchmark["risk_benchmark.py<br/>calculate_alpha_beta()"]
      RiskDecomp["risk_decomp.py<br/>RiskDecomposition<br/>factor_risk_decomposition()"]
      RiskDrawdown["risk_drawdown.py<br/>compute_drawdown()"]
      RiskVol["risk_volatility.py<br/>compute_volatility_summary()"]
      RiskPosition["risk_position.py<br/>kelly_criterion()"]
    end

    Optimization["optimization.py<br/>mean_variance_optimization()<br/>risk_parity_optimization()"]
    Rebalancing["rebalancing.py<br/>RebalancingConfig, threshold_rebalance()"]
    Position["position.py<br/>analyze_positions_from_trades()"]
    Attribution["attribution.py<br/>BrinsonAttribution, FactorAttribution"]
    Weights["weights.py<br/>equal_weights(), inverse_vol_weights()"]
    Execution["execution.py<br/>ExecutionConfig"]
    MarketImpact["market_impact.py<br/>estimate_market_impact()"]

    DataPrep["data_prep.py<br/>align_data(), prepare_close()"]
  end

  subgraph core["core/"]
    CoreTypes["types"]
    CoreConfig["config"]
    CoreMetrics["metrics"]
  end

  subgraph data["data/"]
    DataSource["AutoDataSource"]
  end

  subgraph factors["factors/"]
    FactorValues["因子值"]
  end

  subgraph eval["evaluation/"]
    EvalStats["statistics/monitoring"]
  end

  subgraph viz["visualization/"]
    VizCharts["charts"]
  end

  Runner --> Engine
  Runner --> Framework
  Engine -.-> Types
  Engine -.-> Metrics
  Comparison --> Runner
  MultiFactor --> Engine
  FactorStrategy --> Engine
  FactorStrategy --> strategies
  WalkForward --> Runner
  WalkForward --> Types
  SearchStrategy --> WalkForward
  TradeAnalyzer -.-> Types
  Attribution --> Optimization

  BaseStrategy -.-> EqualWeight
  BaseStrategy -.-> MarketCapWeight
  BaseStrategy -.-> MomentumStrategy
  BaseStrategy -.-> TopKRank
  StrategyRegistry -.-> BaseStrategy

  Engine -.-> CoreTypes
  Engine -.-> CoreConfig
  Engine -.-> DataSource
  Engine -.-> FactorValues
  Comparison -.-> EvalStats
  Comparison -.-> VizCharts
  Metrics -.-> CoreMetrics
```

---

## 9. `evaluation/` — 评估层

```mermaid
flowchart TD
  subgraph eval["evaluation/ 包"]
    direction TB

    subgraph statistics["statistics/"]
      direction TB
      EnhancedMetrics["enhanced_metrics.py<br/>compute_enhanced_metrics()"]
      Scoring["scoring.py<br/>FactorScorer, FactorSelector"]
      QualityGate["quality_gate.py<br/>QualityGate, quantize_factor()"]
      FDR["fdr.py<br/>FDRController"]
      Overfitting["overfitting.py<br/>OverfittingDetector"]
      Adversarial["adversarial.py<br/>AdversarialValidator"]
      Monitoring["monitoring.py<br/>FactorMonitor"]
      NeutralizedIC["neutralized_ic.py<br/>compute_neutralized_ic()"]
      Capacity["capacity_analysis.py<br/>CapacityAnalysis"]
      FamilyMap["family_map.py<br/>FactorFamily"]
      ICStability["ic_stability.py<br/>run_stability_audit()"]
      Types["_types.py<br/>ICResult, EvaluationResult"]
    end

    subgraph gates["gates/"]
      GateBase["base.py<br/>Gate(ABC), GateRegistry"]
      QualityGateW["quality_gate.py<br/>QualityGateWrapper"]
      OOSGate["oos_gate.py<br/>OOSGateWrapper"]
      FDRGate["fdr_gate.py<br/>FDRGate"]
      AdversarialGate["adversarial_gate.py<br/>AdversarialGate"]
      AntiOverfitGate["anti_overfit_gate.py<br/>AntiOverfitGate"]
      RegimeGate["regime_gate.py<br/>RegimeGate"]
      CalendarGate["calendar_gate.py<br/>CalendarGate"]
      PBOGate["pbo_gate.py<br/>PBOGate"]
    end

    subgraph reporting["reporting/"]
      UnifiedEval["unified.py<br/>UnifiedEvaluator"]
      OOSCert["oos_certificate.py<br/>OOSCertificate"]
      FactorReport["factor_report.py<br/>FactorReport"]
      EightDim["eight_dimensions.py<br/>add_eight_dim_composites()"]
      ReportBuilder["report_builder.py<br/>ReportBuilder"]

      subgraph market_assessment["market_assessment/"]
        FactorLoader["factor_loader.py<br/>DIMENSION_FACTOR_MAP, PRESETS"]
        RunAll["run_all.py<br/>run()"]
        FourDimReport["four_dim_report.py<br/>assess_market()"]
        DimMetrics["dim_metrics.py<br/>compute_dim_returns()"]
      end
    end

    subgraph unified["unified/"]
      FactorEval["evaluator.py<br/>FactorEval"]
    end

    EventStudy["event_study.py<br/>EventStudyAnalyzer"]
    CLI["cli/ 子命令组"]
  end

  subgraph core["core/"]
    CoreIC["ic_core"]
    CoreCorr["factor_correlation"]
    CoreMetrics["metrics"]
    CoreConfig["config"]
    CoreTypes["types"]
    CoreStore["store"]
  end

  subgraph bt["backtesting/"]
    BacktestTypes["types, runner"]
  end

  EnhancedMetrics -.-> CoreIC
  EnhancedMetrics -.-> CoreCorr
  EnhancedMetrics -.-> Types
  Scoring -.-> Types
  QualityGate -.-> Types
  FDR -.-> Types
  Overfitting -.-> Types
  Monitoring -.-> Types
  FactorEval -.-> CoreIC
  FactorEval -.-> Types

  GateBase -.-> QualityGateW
  GateBase -.-> OOSGate
  GateBase -.-> FDRGate
  GateBase -.-> AdversarialGate
  QualityGateW -.-> QualityGate
  OOSGate -.-> OOSCert

  UnifiedEval -.-> statistics
  UnifiedEval -.-> gates
  FactorReport -.-> FactorEval
  EightDim -.-> FactorLoader
  ReportBuilder -.-> FactorReport
  RunAll --> FourDimReport
  FourDimReport --> DimMetrics
  DimMetrics --> FactorLoader
  FactorLoader -.-> CoreConfig
  FactorLoader -.-> CoreStore

  OOSCert -.-> bt
  UnifiedEval -.-> CoreConfig
```

---

## 10. `mining/` — 遗传算法因子挖掘

```mermaid
flowchart TD
  subgraph mining["mining/ 包"]
    direction TB

    Genetic["genetic.py<br/>GeneticMiner ★ DEAP 遗传算法"]
    RobustMiner["robust_miner.py<br/>RobustGeneticMiner"]
    Generator["generator.py<br/>FactorGenerator"]
    ChampionReg["champion_registry.py<br/>ChampionRegistry, ChampionFactor"]
    Pipeline["pipeline.py<br/>mine_and_evaluate()<br/>mine_with_fdr()"]
    Orchestrator["orchestrator.py<br/>run_mining_pipeline()"]
    FactorPanel["factor_panel.py<br/>build_factor_panel()"]
    Discovery["discovery.py<br/>compute_rank_ic(), dedup_by_correlation()"]
    WalkForwardEval["walk_forward_eval.py<br/>WalkForwardEvalResult<br/>evaluate_mined_factors()"]
    WalkForward["walk_forward.py<br/>WalkForwardValidator"]
    Ensemble["ensemble.py<br/>EnsembleMining"]
    Controllib["controllib.py<br/>panel, ic, metrics, gate, register"]
    Plugin["plugin.py<br/>PluginSystem"]
  end

  subgraph core["core/"]
    CoreCache["factor_cache"]
    CoreIC["ic_core"]
    CoreConfig["config"]
    CoreTypes["types"]
  end

  subgraph eval["evaluation/"]
    EvalStats["statistics"]
    EvalGates["gates"]
  end

  subgraph factors["factors/"]
    FactorBase["FactorBase"]
  end

  subgraph data["data/"]
    DataSource["AutoDataSource"]
  end

  Genetic -.-> Generator
  Genetic -.-> Controllib
  RobustMiner -.-> Genetic
  ChampionReg -.-> CoreCache
  Pipeline --> FactorPanel
  Pipeline --> Discovery
  Pipeline --> WalkForwardEval
  Orchestrator --> Pipeline
  Orchestrator --> ChampionReg
  Discovery -.-> CoreIC
  WalkForwardEval -.-> CoreIC
  Ensemble -.-> Genetic
  Controllib -.-> EvalStats
  Controllib -.-> EvalGates
  Controllib -.-> CoreIC
  Generator -.-> FactorBase
  Generator -.-> DataSource
```

---

## 11. `ml/` — 机器学习

```mermaid
flowchart TD
  subgraph ml["ml/ 包"]
    direction TB

    Contracts["ml/contracts.py<br/>Dataset/Training contracts"]
    FactorCombo["factor_combo.py<br/>build_features()<br/>build_prediction_panel()<br/>linear_composite()"]
    MLService["ml/service.py<br/>主线训练服务"]
    TrainCommercial["train_commercial_factors.py<br/>商业因子训练"]
    Bridge["bridge.py<br/>IntegrationBridge"]
    BridgeBacktest["bridge_backtest.py<br/>ML-Backtest 桥接"]
    BridgeQuality["bridge_quality.py<br/>ML-Quality 桥接"]

    subgraph platform["platform/"]
      Protocols["protocols/<br/>Component, Context, Lifecycle"]
      Registry["registry/<br/>ComponentRegistry"]
      Pipeline["pipeline/<br/>PipelineBuilder"]
      Primitives["primitives/<br/>ema, sma, rolling_*"]
      Data["data/<br/>build_wide_panel()"]
      Mining["mining/<br/>run_ga(), run_multi_period_ga()"]
      Evaluators["evaluators/<br/>grade_a_plus(), evaluate_factor()"]
      ML["ml/<br/>LabelBuilder, MLPipeline"]
      Adapters["adapters/<br/>ParquetAdapter"]
      Reporting["reporting/<br/>generate_alpha_lab_report()"]
      Scenarios["scenarios/<br/>ScenarioLoader"]
    end
  end

  subgraph core["core/"]
    CoreTypes["types, config"]
  end

  subgraph data["data/"]
    DataSource["AutoDataSource"]
  end

  subgraph factors["factors/"]
    FactorValues["因子值"]
  end

  subgraph eval["evaluation/"]
    Eval["evaluators"]
  end

  subgraph mining["mining/"]
    MiningAlgo["GeneticMiner"]
  end

  FactorCombo -.-> CoreTypes
  FactorCombo -.-> DataSource
  FactorCombo -.-> FactorValues
  TrainLightGBM --> FactorCombo
  Bridge --> TrainLightGBM
  BridgeBacktest --> Bridge
  BridgeQuality --> Bridge

  Platform --> Protocols
  Pipeline -.-> Protocols
  Primitives -.-> Protocols
  Data -.-> CoreTypes
  Mining -.-> MiningAlgo
  Evaluators -.-> Eval
  ML -.-> Evaluators
```

---

## 12. `visualization/` — 可视化

```mermaid
flowchart TD
  subgraph viz["visualization/ 包"]
    direction TB

    Core["core.py<br/>FactorVisualizer, AnalysisData"]
    Theme["theme.py<br/>颜色、字体、布局常量"]
    Presets["presets.py<br/>PresetConfig"]
    HTMLReport["html_report.py<br/>HTMLReport"]
    MarkdownReport["markdown_report.py<br/>MarkdownReportGenerator"]
    Reports["reports.py<br/>FactorTearSheet, HTMLReporter"]

    subgraph charts["charts/"]
      FactorIC["factor_ic.py"]
      Comparison["comparison.py"]
      Backtest["backtest.py"]
      Research["research.py"]
      Strategy["strategy.py"]
      Trade["trade.py"]
      Utils["utils.py"]
    end
  end

  subgraph core["core/"]
    CoreTypes["types"]
  end

  subgraph bt["backtesting/"]
    BTResult["BacktestResult"]
  end

  subgraph eval["evaluation/"]
    EvalTypes["EvaluationResult"]
  end

  Core -.-> CoreTypes
  Core -.-> BTResult
  Core -.-> EvalTypes
  HTMLReport -.-> Theme
  Reports -.-> charts
  Reports -.-> Core
  Presets --> Theme
```

---

## 13. `scoring/` — 评分

```mermaid
flowchart TD
  subgraph scoring["scoring/ 包"]
    direction TB

    subgraph portfolio["portfolio/"]
      Dimension["Dimension, SubFactor"]
      Evaluate["evaluate_dimension(), evaluate_all()"]
      Render["render_report()"]
    end

    subgraph etf["etf/"]
      FundScorer["FundScorer"]
      ETFScorer["ETFScorer"]
    end

    subgraph crowding["crowding/"]
      CrowdingMetrics["CrowdingMetrics"]
      CrowdingScore["CrowdingScore"]
      CrowdingAlert["CrowdingAlertEngine"]
    end
  end

  subgraph core["core/"]
    CoreConfig["config"]
  end

  subgraph eval["evaluation/"]
    EvalPublic["public API"]
  end

  portfolio -.-> CoreConfig
  portfolio -.-> EvalPublic
  etf -.-> CoreConfig
  crowding -.-> CoreConfig

  note["⚠️ scoring/ 不得 import evaluation 内部子模块<br/>仅允许 public API 访问"]
```

---

## 14. `attribution/` — 归因

```mermaid
flowchart TD
  subgraph attr["attribution/ 包"]
    direction TB

    JudgmentLog["judgment_log.py<br/>JudgmentLog, JudgmentRecord"]
    Matrix["matrix.py<br/>AttributionMatrix"]
    Decomposition["decomposition.py<br/>ReturnDecomposer"]
    Reporting["reporting.py<br/>generate_attribution_report()"]
    Backtest["backtest.py<br/>BacktestAttribution"]
    CLI["cli.py<br/>CLI entry"]
  end

  subgraph core["core/"]
    CoreTypes["types, config"]
  end

  subgraph bt["backtesting/"]
    BTResult["BacktestResult, attribution.py"]
  end

  Decomposition -.-> CoreTypes
  Decomposition -.-> BTResult
  Reporting --> Decomposition
  Reporting --> JudgmentLog
  Backtest --> Matrix
  Backtest --> Decomposition
  CLI --> Reporting
```

---

## 15. `cli_commands/` — CLI 命令（顶层编排）

```mermaid
flowchart TD
  subgraph cli["cli_commands/ 包"]
    direction TB

    DataCMD["data.py<br/>data sync/fetch/meta"]
    FactorCMD["factor/<br/>factor list/pool/import"]
    EvalCMD["eval_cmds.py<br/>eval run/tear-sheet"]
    MineCMD["mine.py<br/>mine run"]
    BacktestCMD["backtest.py<br/>backtest run"]
    TimingCMD["timing.py<br/>timing run"]
    MarketCMD["market.py<br/>market state"]
    MarketState["market_state.py<br/>MarketState"]
    AssessRun["assess_run.py<br/>assess-run"]
    ThemeCMD["theme.py<br/>theme"]
    AttributionCMD["attribution.py<br/>attribution"]
    VizCMD["viz.py<br/>viz"]
    ResearchCMD["research_cmds.py<br/>research"]
    ScoreCMD["score.py<br/>score"]
    NewsCMD["news.py<br/>news"]
    PoolCMD["pool.py<br/>pool"]
    SentimentCmd["sentiment_* (7 文件)<br/>sentiment cycle"]
    AlphaLab["alpha_lab.py<br/>alpha-lab"]
  end

  subgraph core["core/"]
    RunContext["run_context"]
    LogConfig["logging_config"]
  end

  subgraph data_layer["全部分析包"]
    Eval["evaluation"]
    FactorBatch["factor_batch"]
    Backtest["backtesting"]
    Mining["mining"]
    Timing["timing_engine"]
    ML["ml"]
    Viz["visualization"]
    Scoring["scoring"]
  end

  DataCMD -.-> RunContext
  DataCMD -.-> LogConfig
  FactorCMD -.-> FactorBatch
  EvalCMD -.-> Eval
  MineCMD -.-> Mining
  BacktestCMD -.-> Backtest
  TimingCMD -.-> Timing
  MarketCMD -.-> Eval
  AssessRun -.-> Eval
  ThemeCMD -.-> Viz
  VizCMD -.-> Viz
  ResearchCMD -.-> Mining
  ResearchCMD -.-> Eval
  ScoreCMD -.-> Scoring
  NewsCMD -.-> Eval
  AlphaLab -.-> ML

  note["cli_commands 是顶层编排器<br/>依赖所有下层包"]
```

---

## 层级总览

```mermaid
flowchart LR
  subgraph L3["Layer 3 · 应用层"]
    direction LR
    CLI["cli_commands/"]
    Scoring["scoring/"]
    Viz["visualization/"]
    Attr["attribution/"]
  end

  subgraph L2["Layer 2 · 执行层"]
    direction LR
    BT["backtesting/"]
    TE["timing_engine/"]
    Signals["signals/"]
    FB["factor_batch/"]
  end

  subgraph L1["Layer 1 · 计算层"]
    direction LR
    Factors["factors/"]
    Indicators["indicators/"]
    Eval["evaluation/"]
    Mining["mining/"]
    ML["ml/"]
  end

  subgraph L0["Layer 0 · 基础层"]
    direction LR
    Core["core/"]
    Data["data/"]
    DD["data_download/"]
  end

  L3 --> L2
  L2 --> L1
  L1 --> L0

  note["单向依赖：Layer N → Layer N-1<br/>indicators/ 零内部依赖（纯函数）<br/>scoring/ 仅访问 evaluation public API"]
```
