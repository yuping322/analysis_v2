# analysis_v2 模块/类依赖关系图

> **自动生成** (2026-08-04)：对 `analysis_v2/**/*.py` 做 AST 静态分析提取。节点 = 模块/包（171 个，按 import 加权度保留 top 150，其余合并）；边 = 文件间 import 依赖（2274 条 import 语句，含函数内懒加载），`×N` = import 语句数。
> 旧版（人工审计）已废弃：经逐条核对含 40 处与代码不符，见 git 历史。

---

## 交互图

> 浏览器打开 [`class_call_graph.html`](./class_call_graph.html) 可缩放/平移；红色虚线 = 反向依赖（低层 import 高层）。

---

## 1. 分层总览（节点清单）

### Layer 3 · 应用层

```mermaid
graph TB
    subgraph L3["Layer 3 · 应用层"]
        N_api["api/"]
        N_api_other["api/<br/>其余 2 个模块"]
        N_attribution["attribution/"]
        N_attribution_other["attribution/<br/>其余 6 个模块"]
        N_cli_commands_discover_groups_py["cli_commands/_discover_groups.py<br/>run_discover_groups()"]
        N_cli_commands_shared_py["cli_commands/_shared.py<br/>alias_warning() · list_available_factors() · list_categories() · read_cached_factors() · get_cache_status() +3"]
        N_cli_commands_backtest_py["cli_commands/backtest.py<br/>register()"]
        N_cli_commands_data_py["cli_commands/data.py<br/>register()"]
        N_cli_commands_eval_cmds_py["cli_commands/eval_cmds.py<br/>register()"]
        N_cli_commands_evaluation_py["cli_commands/evaluation.py<br/>FactorEvaluationCertificate · BatchEvaluationReport · register()"]
        N_cli_commands_factor["cli_commands/factor/"]
        N_cli_commands_field_cmds_py["cli_commands/field_cmds.py<br/>FieldAuditFinding · FieldAuditReport · audit_alias_coverage() · cross_check_reverse_index() · uncovered_fields() +5"]
        N_cli_commands_market["cli_commands/market/"]
        N_cli_commands_market_assessment_py["cli_commands/market_assessment.py<br/>run() · register()"]
        N_cli_commands_news_py["cli_commands/news.py<br/>register()"]
        N_cli_commands_pipeline["cli_commands/pipeline/"]
        N_cli_commands_research_py["cli_commands/research.py"]
        N_cli_commands_schema_cmds_py["cli_commands/schema_cmds.py<br/>register()"]
        N_cli_commands_signal_py["cli_commands/signal.py<br/>register()"]
        N_cli_commands_signal_routine_py["cli_commands/signal_routine.py<br/>resolve_pools() · register()"]
        N_cli_commands_strategy_commands_py["cli_commands/strategy_commands.py<br/>register()"]
        N_cli_commands_timing_py["cli_commands/timing.py<br/>register()"]
        N_cli_commands_other["cli_commands/<br/>其余 33 个模块"]
        N_integrations_short_alpha_py["integrations/short_alpha.py<br/>ShortAlphaContractInfo · get_contract_info()"]
        N_ml["ml/<br/>contract · contracts · platform · trainer"]
        N_ml_contract_py["ml/contract.py<br/>build_weights() · build_weights_from_file() · to_score_panel() · train_and_score() · save_score_panel() +3"]
        N_ml_contracts_py["ml/contracts.py<br/>LabelSpec · DatasetSpec · SplitSpec · EstimatorSpec · TrainingSpec +3"]
        N_ml_platform["ml/platform/"]
        N_ml_trainer_py["ml/trainer.py<br/>TrainingOutput · MLTrainer"]
        N_ml_other["ml/<br/>其余 22 个模块"]
        N_notify_other["notify/<br/>其余 5 个模块"]
        N_scoring_other["scoring/<br/>其余 5 个模块"]
        N_visualization["visualization/<br/>charts · core · theme"]
        N_visualization_charts["visualization/charts/"]
        N_visualization_core_py["visualization/core.py<br/>FactorMetrics · BacktestResult · AnalysisData · FactorVisualizer"]
        N_visualization_theme_py["visualization/theme.py"]
        N_visualization_other["visualization/<br/>其余 7 个模块"]
        N_top_other["顶层其余 4 个文件"]
    end
```

### Layer 2 · 执行层

```mermaid
graph TB
    subgraph L2["Layer 2 · 执行层"]
        N_backtesting["backtesting/<br/>cost_model · data_prep · engine · factor_strategy · metrics · multi_factor +6"]
        N_backtesting_cost_model_py["backtesting/cost_model.py<br/>TradingCosts · apply_costs()"]
        N_backtesting_data_prep_py["backtesting/data_prep.py<br/>prepare_close() · prepare_factor_wide() · align_data()"]
        N_backtesting_engine_py["backtesting/engine.py<br/>single_factor_backtest()"]
        N_backtesting_factor_strategy_py["backtesting/factor_strategy.py<br/>FactorStrategyConfig · FactorStrategyBacktest · run_factor_strategy_backtest()"]
        N_backtesting_metrics_py["backtesting/metrics.py<br/>BacktestMetrics · calculate_metrics() · calculate_turnover() · calculate_active_share() · calculate_concentration() +3"]
        N_backtesting_multi_factor_py["backtesting/multi_factor.py<br/>multi_factor_backtest()"]
        N_backtesting_runner_py["backtesting/runner.py<br/>compute_var_capped_size() · apply_industry_limit() · BacktestRunner"]
        N_backtesting_sparse_signal_py["backtesting/sparse_signal.py<br/>read_strategy_csvs() · DirectSignalGenerator · SparseSignalGenerator · run_sparse_backtest() · csv_signal_backtest() +4"]
        N_backtesting_strategy_compose_py["backtesting/strategy_compose.py<br/>Strategy · compose_factors() · backtest_strategy() · compare_strategies()"]
        N_backtesting_strategy_runner_py["backtesting/strategy_runner.py<br/>StrategyBacktest · ExecutionResult · execute_weights() · run_strategy_backtest() · to_backtest_result()"]
        N_backtesting_types_py["backtesting/types.py<br/>TradeRecord · HoldingEntry · HoldingSnapshot · SignalGenerator · QuantileSignalGenerator +6"]
        N_backtesting_walk_forward_py["backtesting/walk_forward.py<br/>WalkForwardConfig · WalkForwardResult · PurgedWalkForwardConfig · PurgedWalkForwardResult · walk_forward_backtest() +3"]
        N_backtesting_other["backtesting/<br/>其余 35 个模块"]
        N_factor_batch_phase_compute_py["factor_batch/_phase_compute.py"]
        N_factor_batch_phase_write_py["factor_batch/_phase_write.py"]
        N_factor_batch_pipeline_helpers_py["factor_batch/_pipeline_helpers.py<br/>get_write_lock() · validate_config() · filter_valid_symbols() · resolve_trading_day() · resolve_factors() +8"]
        N_factor_batch_cli_py["factor_batch/cli.py<br/>main() · register()"]
        N_factor_batch_config_py["factor_batch/config.py<br/>classify_factors() · is_vectorizable_factor() · get_file_group_for_category() · needs_backfill()"]
        N_factor_batch_data_py["factor_batch/data.py<br/>init_data_source() · has_data()"]
        N_factor_batch_pipeline_py["factor_batch/pipeline.py<br/>run()"]
        N_factor_batch_types_py["factor_batch/types.py<br/>BatchConfig · BatchResult"]
        N_factor_batch_other["factor_batch/<br/>其余 12 个模块"]
        N_signals["signals/<br/>base · decision_rules · quant_lab"]
        N_signals_base_py["signals/base.py<br/>SignalRegistry · SignalBase · SignalDetector"]
        N_signals_decision_rules_py["signals/decision_rules.py<br/>RuleR01ConsensusPositiveSentiment · RuleR02NewsburstLlmDoubleConfirm · RuleR03PolicyPlusIndustry · RuleR04NewsIntensitySurge · RuleR05EarningsAnalystDoubleConfirm +5"]
        N_signals_quant_lab["signals/quant_lab/"]
        N_signals_other["signals/<br/>其余 43 个模块"]
        N_strategies["strategies/<br/>_runtime · base · comparison · compiler · composite · config +6"]
        N_strategies_runtime["strategies/_runtime/"]
        N_strategies_base_py["strategies/base.py<br/>BaseStrategy"]
        N_strategies_comparison_py["strategies/comparison.py<br/>compute_ic() · compute_returns_panel() · resolve_strategy_weights() · compare_all() · results_to_dataframe() +2"]
        N_strategies_compiler_py["strategies/compiler.py<br/>CompileError · build_strategy() · compile_weighted_composite() · apply_overlays() · BacktestConfig +2"]
        N_strategies_composite["strategies/composite/"]
        N_strategies_config_py["strategies/config.py<br/>WeightComposeSpec · StrategyMeta · V4Config · get_min_holdings() · get_decay_config() +4"]
        N_strategies_etf_timing_gated_py["strategies/etf_timing_gated.py<br/>ETFTimingGated_D1Donchian · ETFTimingGated_D1Adx · ETFTimingGated_D4North · ETFTimingGated_D5LargeSmall · ETFTimingGated_D7Pe +3"]
        N_strategies_legacy["strategies/legacy/"]
        N_strategies_protocol_py["strategies/protocol.py<br/>Strategy · WeightedCompositeStrategy"]
        N_strategies_regime["strategies/regime/"]
        N_strategies_registry_py["strategies/registry.py<br/>get_weights() · get_strategy_group() · get_strategies_by_group() · get_factor_names() · get_strategy_names() +2"]
        N_strategies_risk["strategies/risk/"]
        N_strategies_other["strategies/<br/>其余 22 个模块"]
        N_timing_engine["timing_engine/<br/>calibrate_pipeline · cli · config · demo · engine · examples +6"]
        N_timing_engine_calibrate_pipeline_py["timing_engine/calibrate_pipeline.py<br/>run_pipeline() · main()"]
        N_timing_engine_cli_py["timing_engine/cli.py<br/>parse_args() · run_once() · run_scan() · run_replay() · run_calibrate() +2"]
        N_timing_engine_config_py["timing_engine/config.py<br/>ScheduleConfig · LiveConfig"]
        N_timing_engine_demo_py["timing_engine/demo.py<br/>run_demo() · replay_history() · verify_replay() · batch_verify() · multi_day_batch_verify()"]
        N_timing_engine_engine_py["timing_engine/engine.py<br/>TimingEngine"]
        N_timing_engine_examples["timing_engine/examples/"]
        N_timing_engine_orchestrator_py["timing_engine/orchestrator.py<br/>SignalOrchestrator"]
        N_timing_engine_output_py["timing_engine/output.py<br/>OutputEvent · OutputBus · PrintHandler · SQLiteHandler · LedgerHandler +1"]
        N_timing_engine_replay_verifier_py["timing_engine/replay_verifier.py<br/>ComparisonReport · ReplayVerifier"]
        N_timing_engine_runner_py["timing_engine/runner.py<br/>TriggerEvent · Trigger · TimerTrigger · BarTrigger · ReplayTrigger +1"]
        N_timing_engine_tests["timing_engine/tests/"]
        N_timing_engine_voting_py["timing_engine/voting.py<br/>VotingAggregator"]
        N_timing_engine_other["timing_engine/<br/>其余 26 个模块"]
    end
```

### Layer 1 · 计算层

```mermaid
graph TB
    subgraph L1["Layer 1 · 计算层"]
        N_evaluation_gates["evaluation/gates/"]
        N_evaluation_pipeline["evaluation/pipeline/"]
        N_evaluation_reporting["evaluation/reporting/"]
        N_evaluation_statistics["evaluation/statistics/"]
        N_evaluation_unified_types_py["evaluation/unified_types.py<br/>FactorSpec · GateResult · GateContext · FactorCertificate · UnifiedConfig"]
        N_evaluation_other["evaluation/<br/>其余 15 个模块"]
        N_factors["factors/<br/>_vectorize · api · base · batch_compute · champions · commercial +12"]
        N_factors_vectorize_py["factors/_vectorize.py<br/>get_or_create_ctx() · vec_to_wide() · panel_to_row_array()"]
        N_factors_api["factors/api/"]
        N_factors_base_py["factors/base.py<br/>FactorBase · VectorizedFactorBase · ExpressionFactor · CrossSectionalFactor · AliasConflictError +5"]
        N_factors_batch_compute["factors/batch_compute/"]
        N_factors_champions["factors/champions/"]
        N_factors_commercial["factors/commercial/"]
        N_factors_compound_py["factors/compound.py<br/>extract_variable_names() · resolve_dependencies() · register_missing_dependency() · CompoundExpressionFactor · GPERFactor +1"]
        N_factors_cross_section_ops_py["factors/cross_section_ops.py<br/>cross_rank() · cross_zscore() · negate() · ind_neutralize() · safe_rank() +6"]
        N_factors_defense_panel_base_py["factors/defense_panel_base.py<br/>safe_div() · load_ohlcv_panels() · load_ohlcv_panels_v2() · load_event_panel() · load_money_flow_panel() +4"]
        N_factors_etf_timing["factors/etf_timing/"]
        N_factors_expression["factors/expression/"]
        N_factors_financials["factors/financials/"]
        N_factors_industry_py["factors/industry.py<br/>normalize_industry_name() · compute_industry_factors() · get_industry_name_mapping() · get_industry_factor_names() · IndustryDummyFactor +2"]
        N_factors_intraday_utils_py["factors/intraday_utils.py<br/>ensure_numeric()"]
        N_factors_macro_base_py["factors/macro_base.py<br/>MacroFactorBase · MacroSensitivityBase"]
        N_factors_pipeline_py["factors/pipeline.py<br/>PostProcessStep · FactorPipeline"]
        N_factors_smallcap_value_py["factors/smallcap_value.py<br/>value_score_per_day() · small_cap_value_universe() · build_smallcap_value_universe() · compute_value_score() · select_top_n() +3"]
        N_factors_volatility_extended_py["factors/volatility_extended.py<br/>ATRNormFactor · ParkinsonVol20Factor · GarmanKlassVol20Factor · YangZhangVol20Factor · JumpRiskOvernightFactor +8"]
        N_factors_other["factors/<br/>其余 134 个模块"]
        N_indicators["indicators/<br/>kernels"]
        N_indicators_kernels["indicators/kernels/"]
        N_indicators_other["indicators/<br/>其余 5 个模块"]
    end
```

### Layer 0 · 基础层

```mermaid
graph TB
    subgraph L0["Layer 0 · 基础层"]
        N_core["core/<br/>cache · component · config · console · factor_cache · field_mapping +11"]
        N_core_cache["core/cache/"]
        N_core_component_py["core/component.py<br/>Lifecycle · ComponentMeta · FieldSpec · Component · ComponentBase +1"]
        N_core_config_py["core/config.py<br/>get_env() · get_all_factors() · get_factors_by_family() · get_family_names()"]
        N_core_console_py["core/console.py<br/>out() · err() · info() · error()"]
        N_core_factor_cache_py["core/factor_cache.py<br/>FactorCache"]
        N_core_field_mapping_py["core/field_mapping.py<br/>normalize_symbol() · normalize_symbols() · apply_field_mapping() · get_df_column_set() · require_columns() +5"]
        N_core_fin_cache_py["core/fin_cache.py<br/>clear() · get_ttm() · get_col()"]
        N_core_fin_normalize_py["core/fin_normalize.py"]
        N_core_ic_core_py["core/ic_core.py<br/>align_datetime_index() · cross_sectional_ic() · ic_mean() · compute_mean_ic() · ic_std() +12"]
        N_core_md2html_py["core/md2html.py<br/>md_to_html() · write_md_and_html()"]
        N_core_metrics_py["core/metrics.py<br/>annualized_return() · annualized_vol() · sharpe_ratio() · max_drawdown() · calmar_ratio()"]
        N_core_panel_py["core/panel.py<br/>build_factor_panel() · build_returns_panel() · align_panels() · panel_to_multiindex() · multiindex_to_panel()"]
        N_core_run_context_py["core/run_context.py<br/>RunContext · init_run_context() · get_run_context() · has_run_context() · run_scope()"]
        N_core_store["core/store/"]
        N_core_symbols_py["core/symbols.py<br/>get_known_pools() · normalize_stock_symbol() · get_symbols_for_universe()"]
        N_core_types_py["core/types.py<br/>OHLCV · IndicatorResult · Signal · FactorValue · VolatilityResult +34"]
        N_core_utils_py["core/utils.py<br/>bypass_proxy() · safe_divide() · validate_ohlcv() · extract_ohlcv() · normalize_date() +24"]
        N_core_other["core/<br/>其余 29 个模块"]
        N_data["data/<br/>_error · _registry · abstract_data_source · akshare_adapter · contracts · eastmoney_adapter +7"]
        N_data_error_py["data/_error.py<br/>log_api_error() · call_with_timeout() · call_akshare_in_subprocess()"]
        N_data_registry_py["data/_registry.py<br/>RegistryError · SourceBinding · SourceSpec · RegistrySnapshot · AutoRegistry +1"]
        N_data_abstract_data_source_py["data/abstract_data_source.py<br/>DataSeriesMeta · MarketDataMixin · ValuationMixin · FinancialMixin · IndexIndustryMixin +16"]
        N_data_akshare_adapter_py["data/akshare_adapter.py<br/>AKShareDataSource · init_akshare_data_source() · get_market_spot_em() · get_index_daily_tx() · get_index_components_sina() +19"]
        N_data_contracts["data/contracts/"]
        N_data_eastmoney_adapter_py["data/eastmoney_adapter.py<br/>EastMoneyDataSource · init_eastmoney_data_source() · DragonTigerDataProvider · MarketSentimentProvider · create_source()"]
        N_data_event_live_py["data/event_live.py<br/>supported_tables() · fetch() · load_event_panel() · EventLive"]
        N_data_news["data/news/"]
        N_data_router_py["data/router.py<br/>set_default_timeout() · get_default_timeout() · ErrorType · classify_error() · CircuitBreaker +4"]
        N_data_session_cache_py["data/session_cache.py<br/>SessionDataSource"]
        N_data_stock_pools_py["data/stock_pools.py<br/>get_stock_pool() · get_commercial_symbols() · resolve_symbol_scope()"]
        N_data_storage_py["data/storage.py<br/>StorageDataSource · validate_parquet_schema() · validate_date_field_dtype()"]
        N_data_tushare_adapter_py["data/tushare_adapter.py<br/>TushareDataSource · init_tushare_data_source() · create_source()"]
        N_data_other["data/<br/>其余 29 个模块"]
        N_data_download_compute_index_valuation_py["data_download/compute_index_valuation.py<br/>fetch_tushare_valuation() · compute_aggregation() · validate() · main() · run()"]
        N_data_download_fetcher_py["data_download/fetcher.py<br/>FetchContext · register_handler() · DataFetcher · default_staged_plan() · main()"]
        N_data_download_other["data_download/<br/>其余 10 个模块"]
        N_data_quality["data_quality/<br/>comparator · scoring_rules · source_registry · sources · spot_check · validation"]
        N_data_quality_comparator_py["data_quality/comparator.py<br/>FieldRule · Discrepancy · ComparisonSummary · ComparisonConfig · align_dataframes() +2"]
        N_data_quality_scoring_rules_py["data_quality/scoring_rules.py<br/>score_completeness() · score_accuracy() · score_freshness() · score_consistency() · score_availability()"]
        N_data_quality_source_registry_py["data_quality/source_registry.py<br/>SourceMeta · SourceRegistry"]
        N_data_quality_sources_py["data_quality/sources.py<br/>available_sources() · get_token_env_var() · sources_requiring_token() · create_source() · FetchResult +1"]
        N_data_quality_spot_check_py["data_quality/spot_check.py<br/>spot_check_daily() · spot_check_valuation() · spot_check_finance() · spot_check_index_coverage() · spot_check_timeseries_completeness() +2"]
        N_data_quality_validation_py["data_quality/validation.py<br/>run_daily_validation() · run_weekly_validation() · run_trust_matrix() · run_validation()"]
        N_data_quality_other["data_quality/<br/>其余 15 个模块"]
        N_schemas["schemas/<br/>base"]
        N_schemas_base_py["schemas/base.py<br/>CacheTable · RetrySpec · SyncSpec · OperationDef · TableDef +2"]
        N_schemas_other["schemas/<br/>其余 9 个模块"]
    end
```

## 2. 依赖枢纽（加权度 top 12）

| 模块 | 层 | 加权度(import 数) | 主要依赖目标 | 主要被依赖方 |
|------|----|----|------|------|
| `factors/（其余模块）` | L1 | 393 | `factors/base.py`×121 `core/config.py`×45 `core/utils.py`×43 `factors/_vectorize.py`×35 | `factors/`×3 `cli_commands/factor/`×2 `factors/base.py`×2 `ml/platform/`×2 |
| `core/config.py` | L0 | 174 |  | `factors/（其余模块）`×45 `cli_commands/（其余模块）`×10 `evaluation/statistics/`×10 `data/（其余模块）`×9 |
| `factors/base.py` | L1 | 166 | `factors/（其余模块）`×2 `factors/expression/`×2 `data/abstract_data_source.py`×1 `factors/compound.py`×1 | `factors/（其余模块）`×121 `factors/commercial/`×7 `factors/financials/`×7 `core/（其余模块）`×2 |
| `evaluation/statistics/` | L1 | 137 | `core/ic_core.py`×13 `core/config.py`×10 `core/`×6 `core/（其余模块）`×5 | `evaluation/reporting/`×12 `cli_commands/factor/`×11 `evaluation/gates/`×11 `api/`×6 |
| `signals/（其余模块）` | L2 | 132 | `signals/base.py`×40 `indicators/`×15 `core/`×7 `data/news/`×4 | `signals/`×36 `signals/decision_rules.py`×5 `factors/（其余模块）`×2 `cli_commands/（其余模块）`×1 |
| `cli_commands/（其余模块）` | L3 | 94 | `core/config.py`×10 `core/console.py`×9 `core/`×7 `core/run_context.py`×7 | `cli_commands/market/`×5 `cli_commands/data.py`×2 `（顶层其余模块）`×1 `cli_commands/eval_cmds.py`×1 |
| `timing_engine/（其余模块）` | L2 | 91 | `core/types.py`×9 `timing_engine/config.py`×7 `data/abstract_data_source.py`×6 `core/utils.py`×4 | `timing_engine/`×11 `timing_engine/cli.py`×5 `timing_engine/calibrate_pipeline.py`×4 `timing_engine/demo.py`×4 |
| `ml/platform/` | L3 | 90 | `core/component.py`×29 `factors/cross_section_ops.py`×5 `evaluation/（其余模块）`×5 `core/`×5 | `ml/（其余模块）`×5 `signals/quant_lab/`×5 `ml/contract.py`×2 `cli_commands/（其余模块）`×1 |
| `backtesting/（其余模块）` | L2 | 86 | `core/types.py`×7 `backtesting/metrics.py`×5 `data/`×3 `core/ic_core.py`×2 | `backtesting/`×24 `backtesting/engine.py`×7 `backtesting/sparse_signal.py`×4 `cli_commands/backtest.py`×4 |
| `core/` | L0 | 80 | `core/factor_cache.py`×1 `core/utils.py`×1 `core/field_mapping.py`×1 `core/（其余模块）`×1 | `factors/（其余模块）`×19 `cli_commands/（其余模块）`×7 `signals/（其余模块）`×7 `evaluation/statistics/`×6 |
| `data/abstract_data_source.py` | L0 | 78 | `core/（其余模块）`×2 `core/field_mapping.py`×1 `data/router.py`×1 `data/_registry.py`×1 | `data/（其余模块）`×14 `factors/（其余模块）`×13 `timing_engine/（其余模块）`×6 `data_download/（其余模块）`×2 |
| `core/utils.py` | L0 | 78 | `core/types.py`×1 `core/store/`×1 | `factors/（其余模块）`×43 `factors/financials/`×7 `factors/commercial/`×6 `timing_engine/（其余模块）`×4 |

## 3. 异常依赖（自动检测，行级证据）

### 3.1 反向依赖（低层 import 高层，违反单向依赖）

| # | 源文件：行 | import 语句 | 层跳跃 |
|---|---|---|---|
| 1 | `analysis_v2/core/champion_set.py:338` | `from analysis_v2.factors.base import FactorRegistry` | L0→L1 |
| 2 | `analysis_v2/core/champion_set.py:346` | `from analysis_v2.factors.base import FactorRegistry` | L0→L1 |
| 3 | `analysis_v2/core/oscillator_set.py:86` | `from analysis_v2.factors.base import FactorRegistry` | L0→L1 |
| 4 | `analysis_v2/core/oscillator_set.py:114` | `from analysis_v2.factors.base import FactorRegistry` | L0→L1 |
| 5 | `analysis_v2/evaluation/gates/oos_gate.py:44` | `from analysis_v2.backtesting.walk_forward import PurgedWalkForwardConfig` | L1→L2 |
| 6 | `analysis_v2/evaluation/reporting/factor_report.py:299` | `from analysis_v2.backtesting.runner import BacktestRunner` | L1→L2 |
| 7 | `analysis_v2/evaluation/reporting/unified.py:157` | `from analysis_v2.backtesting.runner import BacktestRunner` | L1→L2 |
| 8 | `analysis_v2/evaluation/reporting/factor_report.py:42` | `from analysis_v2.backtesting.types import BacktestConfig, UnifiedBacktestResult` | L1→L2 |
| 9 | `analysis_v2/evaluation/reporting/factor_report.py:120` | `from analysis_v2.backtesting.types import BacktestConfig` | L1→L2 |
| 10 | `analysis_v2/evaluation/reporting/unified.py:158` | `from analysis_v2.backtesting.types import BacktestConfig` | L1→L2 |
| 11 | `analysis_v2/evaluation/reporting/oos_certificate.py:13` | `from analysis_v2.backtesting.walk_forward import PurgedWalkForwardConfig, PurgedWalkForwardResult` | L1→L2 |
| 12 | `analysis_v2/evaluation/reporting/oos_certificate.py:35` | `from analysis_v2.backtesting.walk_forward import PurgedWalkForwardConfig` | L1→L2 |
| 13 | `analysis_v2/evaluation/reporting/oos_certificate.py:76` | `from analysis_v2.backtesting.walk_forward import PurgedWalkForwardConfig, purged_walk_forward_backtest` | L1→L2 |
| 14 | `analysis_v2/evaluation/unified_types.py:135` | `from analysis_v2.factor_batch.batch_engine import compute_factor` | L1→L2 |
| 15 | `analysis_v2/evaluation/pool_filters.py:51` | `from analysis_v2.backtesting.execution import check_price_limit` | L1→L2 |
| 16 | `analysis_v2/factors/signal_factors.py:3` | `from analysis_v2.signals.signal_factors import *` | L1→L2 |
| 17 | `analysis_v2/factors/synergy_factor.py:51` | `from ..signals.breakthrough import BreakoutSignal` | L1→L2 |
| 18 | `analysis_v2/signals/quant_lab/s1_ens_equal_pv.py:9` | `from analysis_v2.ml.platform.primitives.quant_lab_factors import bbic, process_factor` | L2→L3 |
| 19 | `analysis_v2/signals/quant_lab/s1_ens_equal_pv.py:10` | `from analysis_v2.ml.platform.primitives.quant_lab_factors import turnover` | L2→L3 |
| 20 | `analysis_v2/signals/quant_lab/s2_regime_conditional.py:9` | `from analysis_v2.ml.platform.primitives.quant_lab_factors import baker_wurgler_proxy, ma_signal, order_imbalance_proxy, process_factor` | L2→L3 |
| 21 | `analysis_v2/signals/quant_lab/s3_weak_combo.py:10` | `from analysis_v2.ml.platform.primitives.quant_lab_factors import amihud_illiquidity, baker_wurgler_proxy, long_term_reversal, ma_signal` | L2→L3 |
| 22 | `analysis_v2/signals/quant_lab/s3_weak_combo.py:25` | `from analysis_v2.ml.platform.primitives.quant_lab_factors import turnover` | L2→L3 |
| 23 | `analysis_v2/signals/quant_lab/s4_fscore_longrev.py:9` | `from analysis_v2.ml.platform.primitives.quant_lab_factors import long_term_reversal, ma_signal, process_factor, volatility_inv` | L2→L3 |
| 24 | `analysis_v2/signals/quant_lab/s5_dynamic_weights.py:11` | `from analysis_v2.ml.platform.primitives.quant_lab_factors import baker_wurgler_proxy, ma_signal, momentum, order_imbalance_proxy` | L2→L3 |
| 25 | `analysis_v2/signals/quant_lab/s5_dynamic_weights.py:21` | `from analysis_v2.ml.platform.primitives.quant_lab_factors import turnover` | L2→L3 |
| 26 | `analysis_v2/strategies/etf_momentum_gated.py:132` | `from analysis_v2.api import north_money_gate` | L2→L3 |
| 27 | `analysis_v2/strategies/etf_momentum_gated.py:141` | `from analysis_v2.api import _rsrs_gate_signal` | L2→L3 |
| 28 | `analysis_v2/strategies/hybrid_rotation.py:30` | `from analysis_v2.api.human_picks import HumanPick, PickValidation, load_human_picks, validate_picks` | L2→L3 |
| 29 | `analysis_v2/strategies/hybrid_rotation.py:33` | `from analysis_v2.api.industry_signal import IndustrySignal, SignalExport` | L2→L3 |
| 30 | `analysis_v2/timing_engine/output.py:285` | `from analysis_v2.attribution.signal_ledger import SignalLedger` | L2→L3 |

### 3.2 data_download 业务逻辑泄漏（Bug 31，向上 import）

无向上 import —— Bug 31 的泄漏是**文件位置**问题（业务派生脚本仍住在 Layer 0 目录），不是 import 方向问题。

### 3.3 绕过 StoreManager 直读 Parquet（存储旁路）

> 扫描规则：文件同时出现 `read_parquet/pq.read_table/ParquetFile` 与 `CACHE_DIR/MARKET_DATA_DIR/data_cache/market_data`，且不在 core/store, core/cache, data/storage.py, data_download 白名单内。

| 文件 | parquet 读取点 |
|---|---|
| `analysis_v2/api/__init__.py` | 2 |
| `analysis_v2/attribution/backtest.py` | 1 |
| `analysis_v2/attribution/judgment_log.py` | 4 |
| `analysis_v2/backtesting/regime_timing.py` | 1 |
| `analysis_v2/cli_commands/backtest.py` | 2 |
| `analysis_v2/cli_commands/beta.py` | 4 |
| `analysis_v2/cli_commands/data.py` | 4 |
| `analysis_v2/cli_commands/doctor.py` | 4 |
| `analysis_v2/cli_commands/etf.py` | 13 |
| `analysis_v2/cli_commands/eval_cmds.py` | 2 |
| `analysis_v2/cli_commands/evaluation.py` | 2 |
| `analysis_v2/cli_commands/factor/eval_by_index.py` | 1 |
| `analysis_v2/cli_commands/market/index_analysis.py` | 4 |
| `analysis_v2/cli_commands/market/sentiment.py` | 5 |
| `analysis_v2/cli_commands/market_report.py` | 1 |
| `analysis_v2/cli_commands/research.py` | 4 |
| `analysis_v2/cli_commands/sentiment_debug/s2_seal_quality.py` | 1 |
| `analysis_v2/cli_commands/sentiment_debug/tushare.py` | 1 |
| `analysis_v2/cli_commands/strategy_commands.py` | 4 |
| `analysis_v2/cli_commands/theme.py` | 10 |
| `analysis_v2/core/dim_score_cache.py` | 2 |
| `analysis_v2/core/factor_cache.py` | 10 |
| `analysis_v2/core/theme_cache.py` | 1 |
| `analysis_v2/data/concept_loader.py` | 1 |
| `analysis_v2/data/etf_pool.py` | 2 |
| `analysis_v2/data/event_live.py` | 2 |
| `analysis_v2/data/news/entity_linking.py` | 3 |
| `analysis_v2/data/panel_loader.py` | 2 |
| `analysis_v2/data/session_cache.py` | 3 |
| `analysis_v2/data/stock_pools.py` | 1 |
| `analysis_v2/data/theme_provider.py` | 1 |
| `analysis_v2/data_quality/audit.py` | 4 |
| `analysis_v2/data_quality/coverage.py` | 1 |
| `analysis_v2/data_quality/inventory.py` | 1 |
| `analysis_v2/data_quality/scan.py` | 2 |
| `analysis_v2/data_quality/scoring_rules.py` | 5 |
| `analysis_v2/data_quality/spot_check.py` | 1 |
| `analysis_v2/data_quality/symbols.py` | 1 |
| `analysis_v2/data_quality/verify.py` | 2 |
| `analysis_v2/evaluation/consensus_revision_real_eval.py` | 2 |
| `analysis_v2/evaluation/etf_beta_real_eval.py` | 1 |
| `analysis_v2/evaluation/gates/cross_pool_gate.py` | 1 |
| `analysis_v2/evaluation/reporting/market_assessment/factor_loader.py` | 3 |
| `analysis_v2/evaluation/reporting/unified.py` | 4 |
| `analysis_v2/evaluation/statistics/cap_stratification.py` | 2 |
| `analysis_v2/evaluation/statistics/composite/builder.py` | 3 |
| `analysis_v2/evaluation/statistics/composite/core.py` | 1 |
| `analysis_v2/evaluation/statistics/factor_quality/cleaning.py` | 1 |
| `analysis_v2/evaluation/statistics/fast_batch_evaluator.py` | 4 |
| `analysis_v2/evaluation/statistics/regime/market_state.py` | 2 |
| `analysis_v2/factor_batch/_phase_write.py` | 6 |
| `analysis_v2/factor_batch/backfill.py` | 1 |
| `analysis_v2/factor_batch/consolidation/merge.py` | 1 |
| `analysis_v2/factors/consensus_revision.py` | 3 |
| `analysis_v2/factors/cta_factors.py` | 1 |
| `analysis_v2/factors/defense_event.py` | 1 |
| `analysis_v2/factors/dragon_tiger.py` | 2 |
| `analysis_v2/factors/exclusion/st_filter.py` | 2 |
| `analysis_v2/factors/factor_momentum.py` | 1 |
| `analysis_v2/factors/top5_composite.py` | 1 |
| `analysis_v2/ml/contract.py` | 2 |
| `analysis_v2/ml/platform/adapters/parquet.py` | 2 |
| `analysis_v2/ml/platform/data/data_adapter.py` | 7 |
| `analysis_v2/ml/platform/data/panel_loader.py` | 1 |
| `analysis_v2/ml/platform/data/pit_panel.py` | 4 |
| `analysis_v2/scoring/etf/_achievement_io.py` | 3 |
| `analysis_v2/scoring/etf/scorer.py` | 5 |
| `analysis_v2/scoring/fund/scorer.py` | 1 |
| `analysis_v2/scoring/portfolio/evaluate.py` | 1 |
| `analysis_v2/strategies/legacy/loader.py` | 3 |
| `analysis_v2/strategies/legacy/strat_01_etf_premium.py` | 2 |

### 3.4 直接 import 第三方数据源（AGENTS.md 禁止）

| 文件 | 库 |
|---|---|
| `analysis_v2/data/news/entity_linking.py` | `akshare` |
| `analysis_v2/data/realtime_minute.py` | `akshare` |

## 4. 类继承（自动提取，≥3 个子类的基类 top 14）

| 基类 | 子类数 | 定义位置 |
|---|---|---|
| `FactorBase` | 1083 | `analysis_v2/factors/base.py` |
| `SignalBase` | 218 | `analysis_v2/signals/base.py` |
| `ComponentBase` | 83 | `analysis_v2/core/component.py` |
| `VectorizedFactorBase` | 57 | `analysis_v2/factors/base.py` |
| `_NewsFactorBase` | 43 | `analysis_v2/factors/news_v2_factors.py` |
| `BaseStrategy` | 38 | `analysis_v2/strategies/base.py` |
| `_ProxyFactor` | 21 | `analysis_v2/factors/guosheng.py` |
| `ETFTimingMarketFactor` | 18 | `analysis_v2/factors/etf_timing/_base.py` |
| `AbstractDataSource` | 17 | `analysis_v2/data/abstract_data_source.py` |
| `MacroFactorBase` | 16 | `analysis_v2/factors/macro_base.py` |
| `Gate` | 15 | `analysis_v2/evaluation/gates/base.py` |
| `VpinBatch` | 12 | `analysis_v2/factors/defense_vpin.py` |
| `_CBPanelFactor` | 9 | `analysis_v2/factors/cb_factors.py` |
| `_PendingDataFactor` | 7 | `analysis_v2/factors/_stubs_pending_data.py` |

> 图中每个基类至多画 25 个子类。

```mermaid
classDiagram
    class FactorBase
    class ACCAFactor
    class APBIndicatorFactor
    class AQIFactor
    class ARBRFactor
    class ARFactor
    class ATR14Factor
    class ATR6Factor
    class ATR6NormFactor
    class ATRNormFactor
    class AbsReturnAutocorrFactor
    class AccountReceivableTurnoverDaysFactor
    class AccountReceivableTurnoverFactor
    class AccountsPayableTurnoverDaysFactor
    class AccountsPayableTurnoverRateFactor
    class AccrualFactor
    class AdjustedProfitFactor
    class AdjustedProfitPerShareFactor
    class AdjustedProfitToTotalProfitFactor
    class AdminExpenseRateFactor
    class AdministrationExpenseTTMFactor
    class AdvDeclLineFactor
    class AdvDeclRatioFactor
    class AiGenFactor
    class Alpha101_001
    class Alpha101_002
    FactorBase <|-- ACCAFactor
    FactorBase <|-- APBIndicatorFactor
    FactorBase <|-- AQIFactor
    FactorBase <|-- ARBRFactor
    FactorBase <|-- ARFactor
    FactorBase <|-- ATR14Factor
    FactorBase <|-- ATR6Factor
    FactorBase <|-- ATR6NormFactor
    FactorBase <|-- ATRNormFactor
    FactorBase <|-- AbsReturnAutocorrFactor
    FactorBase <|-- AccountReceivableTurnoverDaysFactor
    FactorBase <|-- AccountReceivableTurnoverFactor
    FactorBase <|-- AccountsPayableTurnoverDaysFactor
    FactorBase <|-- AccountsPayableTurnoverRateFactor
    FactorBase <|-- AccrualFactor
    FactorBase <|-- AdjustedProfitFactor
    FactorBase <|-- AdjustedProfitPerShareFactor
    FactorBase <|-- AdjustedProfitToTotalProfitFactor
    FactorBase <|-- AdminExpenseRateFactor
    FactorBase <|-- AdministrationExpenseTTMFactor
    FactorBase <|-- AdvDeclLineFactor
    FactorBase <|-- AdvDeclRatioFactor
    FactorBase <|-- AiGenFactor
    FactorBase <|-- Alpha101_001
    FactorBase <|-- Alpha101_002
    class SignalBase
    class ADXTrendSignal
    class AccumDistSignal
    class AdvanceDeclineSignal
    class AnalystCoverInitSignal
    class AnalystDowngradeSignal
    class AnalystUpgradeClusterSignal
    class AnalystUpgradeSignal
    class AnnouncementBurstSignal
    class AroonSignal
    class AuditOpinionWarningSignal
    class BIASExtremeSignal
    class BelowNetRatioSignal
    class BetaHedgeSignal
    class BlockDealSignal
    class BollingerBreakoutSignal
    class BreakoutSignal
    class BullishCandleSignal
    class CCISignal
    class CMFSignal
    class CashFlowQualitySignal
    class CommodityBreakoutSignal
    class CommodityCapitalFlowSignal
    class CommodityDivergenceSignal
    class CommodityMACDSignal
    class CommodityReversalSignal
    SignalBase <|-- ADXTrendSignal
    SignalBase <|-- AccumDistSignal
    SignalBase <|-- AdvanceDeclineSignal
    SignalBase <|-- AnalystCoverInitSignal
    SignalBase <|-- AnalystDowngradeSignal
    SignalBase <|-- AnalystUpgradeClusterSignal
    SignalBase <|-- AnalystUpgradeSignal
    SignalBase <|-- AnnouncementBurstSignal
    SignalBase <|-- AroonSignal
    SignalBase <|-- AuditOpinionWarningSignal
    SignalBase <|-- BIASExtremeSignal
    SignalBase <|-- BelowNetRatioSignal
    SignalBase <|-- BetaHedgeSignal
    SignalBase <|-- BlockDealSignal
    SignalBase <|-- BollingerBreakoutSignal
    SignalBase <|-- BreakoutSignal
    SignalBase <|-- BullishCandleSignal
    SignalBase <|-- CCISignal
    SignalBase <|-- CMFSignal
    SignalBase <|-- CashFlowQualitySignal
    SignalBase <|-- CommodityBreakoutSignal
    SignalBase <|-- CommodityCapitalFlowSignal
    SignalBase <|-- CommodityDivergenceSignal
    SignalBase <|-- CommodityMACDSignal
    SignalBase <|-- CommodityReversalSignal
    class ComponentBase
    class Alpha158MA10
    class Alpha158MA5
    class Alpha158MACD
    class Alpha158RSI
    class AttributionComponent
    class BacktestAdapter
    class BacktestVisualizationComponent
    class BarraBeta
    class BreakoutSignal
    class CMFSignal
    class CombinedStrategyComponent
    class ConformalXGBModel
    class CrossFamilyComponent
    class CrossSignal
    class DailyBacktestEngine
    class DailyReport
    class DataSourceComponent
    class DeathCrossSignal
    class EMACrossSignal
    class EqualWeightPortfolioComponent
    class EventTradingComponent
    class ExtremeSampleTrainer
    class FactorEvalComponent
    class FactorPipelineComponent
    class GoldenCrossSignal
    ComponentBase <|-- Alpha158MA10
    ComponentBase <|-- Alpha158MA5
    ComponentBase <|-- Alpha158MACD
    ComponentBase <|-- Alpha158RSI
    ComponentBase <|-- AttributionComponent
    ComponentBase <|-- BacktestAdapter
    ComponentBase <|-- BacktestVisualizationComponent
    ComponentBase <|-- BarraBeta
    ComponentBase <|-- BreakoutSignal
    ComponentBase <|-- CMFSignal
    ComponentBase <|-- CombinedStrategyComponent
    ComponentBase <|-- ConformalXGBModel
    ComponentBase <|-- CrossFamilyComponent
    ComponentBase <|-- CrossSignal
    ComponentBase <|-- DailyBacktestEngine
    ComponentBase <|-- DailyReport
    ComponentBase <|-- DataSourceComponent
    ComponentBase <|-- DeathCrossSignal
    ComponentBase <|-- EMACrossSignal
    ComponentBase <|-- EqualWeightPortfolioComponent
    ComponentBase <|-- EventTradingComponent
    ComponentBase <|-- ExtremeSampleTrainer
    ComponentBase <|-- FactorEvalComponent
    ComponentBase <|-- FactorPipelineComponent
    ComponentBase <|-- GoldenCrossSignal
    class VectorizedFactorBase
    class AnalystTargetDispersion
    class AnalystTargetRevision
    class AnalystTargetUpside
    class AnnouncementGoodBadRatio
    class AnnouncementNegativeBurst
    class AnnouncementPositiveRatio
    class ConceptHeatTrend
    class ConceptSentimentTrend
    class EventDecay
    class EventDrift20d
    class EventDrift5d
    class EventFreshness
    class IndustryConceptCross
    class IndustryEventDensity
    class IndustryHeatRankChange
    class IndustryLeadingSignal
    class IndustryPositiveHeat
    class MultiEventComposite
    class MultiEventSignalDensity
    class NewsAlertCount
    class NewsAnalystUpgradeLag
    class NewsBadNewsPriced
    class NewsBreakoutSignal
    class NewsCompositeAttention
    class NewsConsensusBreak
    VectorizedFactorBase <|-- AnalystTargetDispersion
    VectorizedFactorBase <|-- AnalystTargetRevision
    VectorizedFactorBase <|-- AnalystTargetUpside
    VectorizedFactorBase <|-- AnnouncementGoodBadRatio
    VectorizedFactorBase <|-- AnnouncementNegativeBurst
    VectorizedFactorBase <|-- AnnouncementPositiveRatio
    VectorizedFactorBase <|-- ConceptHeatTrend
    VectorizedFactorBase <|-- ConceptSentimentTrend
    VectorizedFactorBase <|-- EventDecay
    VectorizedFactorBase <|-- EventDrift20d
    VectorizedFactorBase <|-- EventDrift5d
    VectorizedFactorBase <|-- EventFreshness
    VectorizedFactorBase <|-- IndustryConceptCross
    VectorizedFactorBase <|-- IndustryEventDensity
    VectorizedFactorBase <|-- IndustryHeatRankChange
    VectorizedFactorBase <|-- IndustryLeadingSignal
    VectorizedFactorBase <|-- IndustryPositiveHeat
    VectorizedFactorBase <|-- MultiEventComposite
    VectorizedFactorBase <|-- MultiEventSignalDensity
    VectorizedFactorBase <|-- NewsAlertCount
    VectorizedFactorBase <|-- NewsAnalystUpgradeLag
    VectorizedFactorBase <|-- NewsBadNewsPriced
    VectorizedFactorBase <|-- NewsBreakoutSignal
    VectorizedFactorBase <|-- NewsCompositeAttention
    VectorizedFactorBase <|-- NewsConsensusBreak
    class _NewsFactorBase
    class AnalystTargetDisp
    class AnalystTargetRev
    class AnalystTargetUpside
    class AnnounceGoodBadRatio
    class AnnounceNegBurst
    class AnnouncePosTrend
    class EvtCapitalRaisingSignal
    class EvtContractSignal
    class EvtDecay
    class EvtDividendSignal
    class EvtDrift20d
    class EvtDrift5d
    class EvtEarningsSignal
    class EvtInsiderSignal
    class EvtNegativeComposite
    class EvtPolicySignal
    class EvtRatingSignal
    class EvtRegulatorySignal
    class EvtRestructuringSignal
    class IndConceptCross
    class IndHeatRankChange
    class IndLeading
    class IndPosHeat
    class MCompositeScore
    class NPBadPriced
    _NewsFactorBase <|-- AnalystTargetDisp
    _NewsFactorBase <|-- AnalystTargetRev
    _NewsFactorBase <|-- AnalystTargetUpside
    _NewsFactorBase <|-- AnnounceGoodBadRatio
    _NewsFactorBase <|-- AnnounceNegBurst
    _NewsFactorBase <|-- AnnouncePosTrend
    _NewsFactorBase <|-- EvtCapitalRaisingSignal
    _NewsFactorBase <|-- EvtContractSignal
    _NewsFactorBase <|-- EvtDecay
    _NewsFactorBase <|-- EvtDividendSignal
    _NewsFactorBase <|-- EvtDrift20d
    _NewsFactorBase <|-- EvtDrift5d
    _NewsFactorBase <|-- EvtEarningsSignal
    _NewsFactorBase <|-- EvtInsiderSignal
    _NewsFactorBase <|-- EvtNegativeComposite
    _NewsFactorBase <|-- EvtPolicySignal
    _NewsFactorBase <|-- EvtRatingSignal
    _NewsFactorBase <|-- EvtRegulatorySignal
    _NewsFactorBase <|-- EvtRestructuringSignal
    _NewsFactorBase <|-- IndConceptCross
    _NewsFactorBase <|-- IndHeatRankChange
    _NewsFactorBase <|-- IndLeading
    _NewsFactorBase <|-- IndPosHeat
    _NewsFactorBase <|-- MCompositeScore
    _NewsFactorBase <|-- NPBadPriced
    class BaseStrategy
    class CuratedComboStrategy
    class ETFAlphaTwoLayer
    class ETFKalmanRotationStrategy
    class ETFMomentumGatedStrategy
    class ETFRotationRSRSStrategy
    class ETFTimingCompositeStrategy
    class EqualWeightStrategy
    class MarketCapWeightStrategy
    class MeanReversionStrategy
    class MomentumStrategy
    class MultiFactorLayeredStrategy
    class RFScore7PB10Strategy
    class RegimeAwareStrategy
    class RegimeTimingStrategy
    class SecondBoardStrategy
    class SignalTimingStrategy
    class Strat01_ETF_Premium
    class Strat02_ETF_Momentum_EPO
    class Strat03_RSRS_Timing
    class Strat04_FScore_RSRS
    class Strat05_Consistency_Risk
    class Strat06_MultiFactor_Quantile
    class Strat07_PEG_Growth_RSRS
    class Strat08_PB_POE_MA
    class Strat09_HighGrowth_PEG
    BaseStrategy <|-- CuratedComboStrategy
    BaseStrategy <|-- ETFAlphaTwoLayer
    BaseStrategy <|-- ETFKalmanRotationStrategy
    BaseStrategy <|-- ETFMomentumGatedStrategy
    BaseStrategy <|-- ETFRotationRSRSStrategy
    BaseStrategy <|-- ETFTimingCompositeStrategy
    BaseStrategy <|-- EqualWeightStrategy
    BaseStrategy <|-- MarketCapWeightStrategy
    BaseStrategy <|-- MeanReversionStrategy
    BaseStrategy <|-- MomentumStrategy
    BaseStrategy <|-- MultiFactorLayeredStrategy
    BaseStrategy <|-- RFScore7PB10Strategy
    BaseStrategy <|-- RegimeAwareStrategy
    BaseStrategy <|-- RegimeTimingStrategy
    BaseStrategy <|-- SecondBoardStrategy
    BaseStrategy <|-- SignalTimingStrategy
    BaseStrategy <|-- Strat01_ETF_Premium
    BaseStrategy <|-- Strat02_ETF_Momentum_EPO
    BaseStrategy <|-- Strat03_RSRS_Timing
    BaseStrategy <|-- Strat04_FScore_RSRS
    BaseStrategy <|-- Strat05_Consistency_Risk
    BaseStrategy <|-- Strat06_MultiFactor_Quantile
    BaseStrategy <|-- Strat07_PEG_Growth_RSRS
    BaseStrategy <|-- Strat08_PB_POE_MA
    BaseStrategy <|-- Strat09_HighGrowth_PEG
    class _ProxyFactor
    class _AssetTurnoverProxy
    class _BpProxy
    class _CfpProxy
    class _CurrentRatioProxy
    class _DebtAssetRatioProxy
    class _DividendYieldProxy
    class _EpProxy
    class _EpsAdjustProxy
    class _GrossMarginRatioProxy
    class _GrossProfitProxy
    class _IlliqProxy
    class _Mom1yProxy
    class _RoaProxy
    class _RoeProxy
    class _RoicProxy
    class _SpProxy
    class _TurnoverMean1mProxy
    class _YoYNPProxy
    class _YoYOPProxy
    class _YoYORProxy
    class _YoYTotalAssetsProxy
    _ProxyFactor <|-- _AssetTurnoverProxy
    _ProxyFactor <|-- _BpProxy
    _ProxyFactor <|-- _CfpProxy
    _ProxyFactor <|-- _CurrentRatioProxy
    _ProxyFactor <|-- _DebtAssetRatioProxy
    _ProxyFactor <|-- _DividendYieldProxy
    _ProxyFactor <|-- _EpProxy
    _ProxyFactor <|-- _EpsAdjustProxy
    _ProxyFactor <|-- _GrossMarginRatioProxy
    _ProxyFactor <|-- _GrossProfitProxy
    _ProxyFactor <|-- _IlliqProxy
    _ProxyFactor <|-- _Mom1yProxy
    _ProxyFactor <|-- _RoaProxy
    _ProxyFactor <|-- _RoeProxy
    _ProxyFactor <|-- _RoicProxy
    _ProxyFactor <|-- _SpProxy
    _ProxyFactor <|-- _TurnoverMean1mProxy
    _ProxyFactor <|-- _YoYNPProxy
    _ProxyFactor <|-- _YoYOPProxy
    _ProxyFactor <|-- _YoYORProxy
    _ProxyFactor <|-- _YoYTotalAssetsProxy
    class ETFTimingMarketFactor
    class AHPremiumZ60dFactor
    class DTActivity5_60Factor
    class DivYieldPremiumFactor
    class ETFDispersion20dFactor
    class EYBYFactor
    class IndCrowding5_60Factor
    class IndMansfieldRS240dFactor
    class IndMom12m1mFactor
    class IndexPEPercentileFactor
    class IndustryBreadthChgPctFactor
    class LargeSmallRotationFactor
    class LimitUpRatio5dMAFactor
    class MarginBalanceChg5dFactor
    class NorthMoneySignalZFactor
    class RealizedVolPct60dFactor
    class SuperLargeInflowZFactor
    class USDIndexTrendZFactor
    class VolTargetWeightFactor
    ETFTimingMarketFactor <|-- AHPremiumZ60dFactor
    ETFTimingMarketFactor <|-- DTActivity5_60Factor
    ETFTimingMarketFactor <|-- DivYieldPremiumFactor
    ETFTimingMarketFactor <|-- ETFDispersion20dFactor
    ETFTimingMarketFactor <|-- EYBYFactor
    ETFTimingMarketFactor <|-- IndCrowding5_60Factor
    ETFTimingMarketFactor <|-- IndMansfieldRS240dFactor
    ETFTimingMarketFactor <|-- IndMom12m1mFactor
    ETFTimingMarketFactor <|-- IndexPEPercentileFactor
    ETFTimingMarketFactor <|-- IndustryBreadthChgPctFactor
    ETFTimingMarketFactor <|-- LargeSmallRotationFactor
    ETFTimingMarketFactor <|-- LimitUpRatio5dMAFactor
    ETFTimingMarketFactor <|-- MarginBalanceChg5dFactor
    ETFTimingMarketFactor <|-- NorthMoneySignalZFactor
    ETFTimingMarketFactor <|-- RealizedVolPct60dFactor
    ETFTimingMarketFactor <|-- SuperLargeInflowZFactor
    ETFTimingMarketFactor <|-- USDIndexTrendZFactor
    ETFTimingMarketFactor <|-- VolTargetWeightFactor
    class AbstractDataSource
    class AKShareDataSource
    class AutoDataSource
    class BaoStockDataSource
    class BigQuantDataSource
    class EFinanceDataSource
    class EastMoneyDataSource
    class Jk2btDataAdapter
    class JoinQuantCLIAdapter
    class JoinQuantDataSource
    class LixingerDataSource
    class MockDataSource
    class MootdxDataSource
    class RiceQuantDataSource
    class StorageDataSource
    class THSQuantDataSource
    class TickFlowDataSource
    class TushareDataSource
    AbstractDataSource <|-- AKShareDataSource
    AbstractDataSource <|-- AutoDataSource
    AbstractDataSource <|-- BaoStockDataSource
    AbstractDataSource <|-- BigQuantDataSource
    AbstractDataSource <|-- EFinanceDataSource
    AbstractDataSource <|-- EastMoneyDataSource
    AbstractDataSource <|-- Jk2btDataAdapter
    AbstractDataSource <|-- JoinQuantCLIAdapter
    AbstractDataSource <|-- JoinQuantDataSource
    AbstractDataSource <|-- LixingerDataSource
    AbstractDataSource <|-- MockDataSource
    AbstractDataSource <|-- MootdxDataSource
    AbstractDataSource <|-- RiceQuantDataSource
    AbstractDataSource <|-- StorageDataSource
    AbstractDataSource <|-- THSQuantDataSource
    AbstractDataSource <|-- TickFlowDataSource
    AbstractDataSource <|-- TushareDataSource
    class MacroFactorBase
    class AHPremiumSpreadFactor
    class BondStockRatioFactor
    class CrossAssetCorrelationFactor
    class CrossAssetMomentumFactor
    class CrossAssetReversalFactor
    class CrossAssetVolFactor
    class CyclePhaseFactor
    class ETFTimingMarketFactor
    class GrowthRegimeFactor
    class IndependentAlphaCorrFactor
    class IndependentAlphaScoreFactor
    class InflationRegimeFactor
    class LiquidityRegimeFactor
    class MacroSensitivityBase
    class MacroStressIndexFactor
    class SafeHavenFlowFactor
    MacroFactorBase <|-- AHPremiumSpreadFactor
    MacroFactorBase <|-- BondStockRatioFactor
    MacroFactorBase <|-- CrossAssetCorrelationFactor
    MacroFactorBase <|-- CrossAssetMomentumFactor
    MacroFactorBase <|-- CrossAssetReversalFactor
    MacroFactorBase <|-- CrossAssetVolFactor
    MacroFactorBase <|-- CyclePhaseFactor
    MacroFactorBase <|-- ETFTimingMarketFactor
    MacroFactorBase <|-- GrowthRegimeFactor
    MacroFactorBase <|-- IndependentAlphaCorrFactor
    MacroFactorBase <|-- IndependentAlphaScoreFactor
    MacroFactorBase <|-- InflationRegimeFactor
    MacroFactorBase <|-- LiquidityRegimeFactor
    MacroFactorBase <|-- MacroSensitivityBase
    MacroFactorBase <|-- MacroStressIndexFactor
    MacroFactorBase <|-- SafeHavenFlowFactor
    class Gate
    class AdversarialGate
    class AntiOverfitGate
    class CalendarGate
    class CalibrationGate
    class CostGate
    class CrossAssetGate
    class CrossPoolGate
    class DSRGate
    class FDRGate
    class NeutralizedICGate
    class OOSGateWrapper
    class PBOGate
    class QualityGateWrapper
    class RegimeGate
    class WQGate
    Gate <|-- AdversarialGate
    Gate <|-- AntiOverfitGate
    Gate <|-- CalendarGate
    Gate <|-- CalibrationGate
    Gate <|-- CostGate
    Gate <|-- CrossAssetGate
    Gate <|-- CrossPoolGate
    Gate <|-- DSRGate
    Gate <|-- FDRGate
    Gate <|-- NeutralizedICGate
    Gate <|-- OOSGateWrapper
    Gate <|-- PBOGate
    Gate <|-- QualityGateWrapper
    Gate <|-- RegimeGate
    Gate <|-- WQGate
    class VpinBatch
    class DefenseAmihudIlliq20Factor
    class DefenseAmihudIlliq60Factor
    class DefenseDvol20Factor
    class DefenseDvol60Factor
    class DefenseOrderImbalance10Factor
    class DefenseOrderImbalance20Factor
    class DefenseOrderImbalance5Factor
    class DefensePriceImpact20Factor
    class DefensePriceImpact60Factor
    class DefenseVpin10Factor
    class DefenseVpin20Factor
    class DefenseVpin5Factor
    VpinBatch <|-- DefenseAmihudIlliq20Factor
    VpinBatch <|-- DefenseAmihudIlliq60Factor
    VpinBatch <|-- DefenseDvol20Factor
    VpinBatch <|-- DefenseDvol60Factor
    VpinBatch <|-- DefenseOrderImbalance10Factor
    VpinBatch <|-- DefenseOrderImbalance20Factor
    VpinBatch <|-- DefenseOrderImbalance5Factor
    VpinBatch <|-- DefensePriceImpact20Factor
    VpinBatch <|-- DefensePriceImpact60Factor
    VpinBatch <|-- DefenseVpin10Factor
    VpinBatch <|-- DefenseVpin20Factor
    VpinBatch <|-- DefenseVpin5Factor
    class _CBPanelFactor
    class CBDeltaFactor
    class CBDistToConvFactor
    class CBDoubleLowFactor
    class CBImpliedVolSkewFactor
    class CBPremiumFactor
    class CBPremiumReversalFactor
    class CBSizeAnomalyFactor
    class CBUnderlyingMomentumFactor
    class CBYTMFactor
    _CBPanelFactor <|-- CBDeltaFactor
    _CBPanelFactor <|-- CBDistToConvFactor
    _CBPanelFactor <|-- CBDoubleLowFactor
    _CBPanelFactor <|-- CBImpliedVolSkewFactor
    _CBPanelFactor <|-- CBPremiumFactor
    _CBPanelFactor <|-- CBPremiumReversalFactor
    _CBPanelFactor <|-- CBSizeAnomalyFactor
    _CBPanelFactor <|-- CBUnderlyingMomentumFactor
    _CBPanelFactor <|-- CBYTMFactor
    class _PendingDataFactor
    class BankNimStub
    class EmployeeGrowthStub
    class EsgRatingChangeStub
    class InsuranceCombinedRatioStub
    class LaborProductivityStub
    class PatentClaimsStub
    class PatentIntensityStub
    _PendingDataFactor <|-- BankNimStub
    _PendingDataFactor <|-- EmployeeGrowthStub
    _PendingDataFactor <|-- EsgRatingChangeStub
    _PendingDataFactor <|-- InsuranceCombinedRatioStub
    _PendingDataFactor <|-- LaborProductivityStub
    _PendingDataFactor <|-- PatentClaimsStub
    _PendingDataFactor <|-- PatentIntensityStub
```

## 5. 图例

| 颜色 | 含义 |
|------|------|
| 🟡 黄 | Layer 3 应用/入口 |
| 🔵 青 | Layer 2 执行层 |
| 🔴 红 | Layer 1 计算层 |
| 🟢 绿 | Layer 0 基础层 |
| 红色虚线边 | 反向依赖（低层 import 高层） |

## 6. 统计

- 源文件：1170 个 `.py`
- 图节点：171（top 150 + 每包合并节点）
- 依赖边：1027 条（聚合后），共 2274 条 import 语句
- 反向依赖：12 条；data_download 泄漏：0 条；存储旁路文件：71 个；直接 import 数据源：2 处

> 分层约定（AGENTS.md）：L3 cli_commands/api/ml/scoring/visualization/notify/attribution → L2 backtesting/timing_engine/signals/factor_batch/strategies → L1 factors/evaluation/indicators → L0 core/data/data_download/schemas。允许 高→低，反向即异常。

## 7. 附录

### 7.1 层间流向矩阵（import 语句数）

| 源＼目标 | L3 | L2 | L1 | L0 |
|---|---|---|---|---|
| **L3** | 128 | 69 | 114 | 280 |
| **L2** | **9 ⚠** | 429 | 61 | 156 |
| **L1** | — | **10 ⚠** | 392 | 301 |
| **L0** | — | — | **2 ⚠** | 323 |

### 7.2 全量依赖边（聚合后，按权重降序）

<details><summary>展开（1027 条）</summary>

| 源 | 目标 | ×N |
|---|---|---|
| `factors/（其余模块）` | `factors/base.py` | 121 |
| `factors/（其余模块）` | `core/config.py` | 45 |
| `factors/（其余模块）` | `core/utils.py` | 43 |
| `signals/（其余模块）` | `signals/base.py` | 40 |
| `signals/` | `signals/（其余模块）` | 36 |
| `factors/（其余模块）` | `factors/_vectorize.py` | 35 |
| `ml/platform/` | `core/component.py` | 29 |
| `backtesting/` | `backtesting/（其余模块）` | 24 |
| `factors/（其余模块）` | `indicators/kernels/` | 20 |
| `factors/（其余模块）` | `core/` | 19 |
| `strategies/legacy/` | `strategies/base.py` | 19 |
| `data/contracts/` | `schemas/base.py` | 16 |
| `evaluation/gates/` | `evaluation/unified_types.py` | 16 |
| `signals/（其余模块）` | `indicators/` | 15 |
| `data/（其余模块）` | `data/abstract_data_source.py` | 14 |
| `evaluation/statistics/` | `core/ic_core.py` | 13 |
| `factors/（其余模块）` | `data/abstract_data_source.py` | 13 |
| `evaluation/reporting/` | `evaluation/statistics/` | 12 |
| `factors/（其余模块）` | `indicators/` | 12 |
| `strategies/（其余模块）` | `strategies/base.py` | 12 |
| `cli_commands/factor/` | `evaluation/statistics/` | 11 |
| `evaluation/gates/` | `evaluation/statistics/` | 11 |
| `timing_engine/` | `timing_engine/（其余模块）` | 11 |
| `cli_commands/（其余模块）` | `core/config.py` | 10 |
| `data_quality/` | `data_quality/（其余模块）` | 10 |
| `evaluation/statistics/` | `core/config.py` | 10 |
| `ml/（其余模块）` | `ml/contracts.py` | 10 |
| `cli_commands/（其余模块）` | `core/console.py` | 9 |
| `data/（其余模块）` | `core/config.py` | 9 |
| `timing_engine/（其余模块）` | `core/types.py` | 9 |
| `cli_commands/field_cmds.py` | `schemas/（其余模块）` | 8 |
| `data/` | `data/（其余模块）` | 8 |
| `data/（其余模块）` | `data/_registry.py` | 8 |
| `factors/financials/` | `core/fin_normalize.py` | 8 |
| `factors/（其余模块）` | `data/news/` | 8 |
| `schemas/（其余模块）` | `schemas/base.py` | 8 |
| `backtesting/（其余模块）` | `core/types.py` | 7 |
| `backtesting/engine.py` | `backtesting/（其余模块）` | 7 |
| `cli_commands/（其余模块）` | `core/` | 7 |
| `cli_commands/（其余模块）` | `core/run_context.py` | 7 |
| `cli_commands/（其余模块）` | `core/（其余模块）` | 7 |
| `cli_commands/market_assessment.py` | `evaluation/reporting/` | 7 |
| `cli_commands/schema_cmds.py` | `schemas/（其余模块）` | 7 |
| `core/（其余模块）` | `core/config.py` | 7 |
| `factors/commercial/` | `factors/base.py` | 7 |
| `factors/financials/` | `factors/base.py` | 7 |
| `factors/financials/` | `core/utils.py` | 7 |
| `factors/financials/` | `core/fin_cache.py` | 7 |
| `factors/financials/` | `data/_error.py` | 7 |
| `signals/（其余模块）` | `core/` | 7 |
| `strategies/registry.py` | `strategies/（其余模块）` | 7 |
| `timing_engine/（其余模块）` | `timing_engine/config.py` | 7 |
| `visualization/charts/` | `visualization/theme.py` | 7 |
| `api/` | `evaluation/statistics/` | 6 |
| `attribution/` | `attribution/（其余模块）` | 6 |
| `cli_commands/data.py` | `data_quality/（其余模块）` | 6 |
| `cli_commands/factor/` | `core/config.py` | 6 |
| `cli_commands/factor/` | `evaluation/pipeline/` | 6 |
| `data_quality/（其余模块）` | `core/config.py` | 6 |
| `evaluation/（其余模块）` | `core/ic_core.py` | 6 |
| `evaluation/gates/` | `core/ic_core.py` | 6 |
| `evaluation/pipeline/` | `evaluation/reporting/` | 6 |
| `evaluation/statistics/` | `core/` | 6 |
| `factors/commercial/` | `core/utils.py` | 6 |
| `factors/（其余模块）` | `factors/macro_base.py` | 6 |
| `factors/（其余模块）` | `factors/defense_panel_base.py` | 6 |
| `factors/financials/` | `factors/_vectorize.py` | 6 |
| `factors/（其余模块）` | `factors/intraday_utils.py` | 6 |
| `ml/` | `ml/（其余模块）` | 6 |
| `strategies/（其余模块）` | `strategies/registry.py` | 6 |
| `strategies/legacy/` | `factors/smallcap_value.py` | 6 |
| `timing_engine/（其余模块）` | `data/abstract_data_source.py` | 6 |
| `visualization/core.py` | `visualization/charts/` | 6 |
| `attribution/（其余模块）` | `core/config.py` | 5 |
| `backtesting/（其余模块）` | `backtesting/metrics.py` | 5 |
| `cli_commands/（其余模块）` | `evaluation/statistics/` | 5 |
| `cli_commands/（其余模块）` | `core/md2html.py` | 5 |
| `cli_commands/market/` | `cli_commands/（其余模块）` | 5 |
| `data_download/（其余模块）` | `core/config.py` | 5 |
| `evaluation/reporting/` | `evaluation/（其余模块）` | 5 |
| `evaluation/statistics/` | `core/（其余模块）` | 5 |
| `factors/（其余模块）` | `factors/industry.py` | 5 |
| `ml/（其余模块）` | `ml/platform/` | 5 |
| `ml/platform/` | `factors/cross_section_ops.py` | 5 |
| `ml/platform/` | `evaluation/（其余模块）` | 5 |
| `ml/platform/` | `core/` | 5 |
| `signals/decision_rules.py` | `signals/（其余模块）` | 5 |
| `signals/quant_lab/` | `signals/base.py` | 5 |
| `signals/quant_lab/` | `ml/platform/` | 5 |
| `strategies/etf_timing_gated.py` | `factors/etf_timing/` | 5 |
| `timing_engine/cli.py` | `timing_engine/（其余模块）` | 5 |
| `visualization/` | `visualization/（其余模块）` | 5 |
| `backtesting/sparse_signal.py` | `backtesting/（其余模块）` | 4 |
| `cli_commands/backtest.py` | `backtesting/（其余模块）` | 4 |
| `cli_commands/eval_cmds.py` | `evaluation/statistics/` | 4 |
| `cli_commands/evaluation.py` | `evaluation/statistics/` | 4 |
| `cli_commands/factor/` | `factors/expression/` | 4 |
| `cli_commands/factor/` | `factors/` | 4 |
| `cli_commands/news.py` | `data/news/` | 4 |
| `cli_commands/research.py` | `evaluation/reporting/` | 4 |
| `data/（其余模块）` | `core/field_mapping.py` | 4 |
| `data/router.py` | `data/（其余模块）` | 4 |
| `data_download/（其余模块）` | `data_download/fetcher.py` | 4 |
| `data_download/（其余模块）` | `core/store/` | 4 |
| `data_quality/validation.py` | `data_quality/（其余模块）` | 4 |
| `evaluation/reporting/` | `evaluation/unified_types.py` | 4 |
| `evaluation/statistics/` | `factors/commercial/` | 4 |
| `evaluation/statistics/` | `core/cache/` | 4 |
| `evaluation/statistics/` | `core/metrics.py` | 4 |
| `factor_batch/（其余模块）` | `core/config.py` | 4 |
| `factor_batch/（其余模块）` | `core/store/` | 4 |
| `factor_batch/pipeline.py` | `factor_batch/（其余模块）` | 4 |
| `factors/financials/` | `indicators/kernels/` | 4 |
| `ml/（其余模块）` | `core/factor_cache.py` | 4 |
| `ml/platform/` | `core/config.py` | 4 |
| `ml/trainer.py` | `ml/（其余模块）` | 4 |
| `signals/（其余模块）` | `data/news/` | 4 |
| `strategies/（其余模块）` | `strategies/config.py` | 4 |
| `strategies/risk/` | `strategies/config.py` | 4 |
| `strategies/risk/` | `strategies/protocol.py` | 4 |
| `timing_engine/（其余模块）` | `core/utils.py` | 4 |
| `timing_engine/calibrate_pipeline.py` | `timing_engine/（其余模块）` | 4 |
| `timing_engine/demo.py` | `timing_engine/（其余模块）` | 4 |
| `timing_engine/engine.py` | `timing_engine/（其余模块）` | 4 |
| `timing_engine/examples/` | `timing_engine/（其余模块）` | 4 |
| `timing_engine/runner.py` | `timing_engine/（其余模块）` | 4 |
| `api/` | `evaluation/reporting/` | 3 |
| `backtesting/（其余模块）` | `data/` | 3 |
| `cli_commands/data.py` | `core/（其余模块）` | 3 |
| `cli_commands/factor/` | `core/` | 3 |
| `cli_commands/factor/` | `core/field_mapping.py` | 3 |
| `cli_commands/factor/` | `core/run_context.py` | 3 |
| `cli_commands/factor/` | `core/symbols.py` | 3 |
| `cli_commands/factor/` | `data/stock_pools.py` | 3 |
| `cli_commands/timing.py` | `timing_engine/（其余模块）` | 3 |
| `data/news/` | `core/config.py` | 3 |
| `data_download/fetcher.py` | `data_download/（其余模块）` | 3 |
| `data_download/fetcher.py` | `data/news/` | 3 |
| `data_quality/（其余模块）` | `data_quality/comparator.py` | 3 |
| `data_quality/（其余模块）` | `data_quality/source_registry.py` | 3 |
| `data_quality/（其余模块）` | `data_quality/sources.py` | 3 |
| `evaluation/gates/` | `core/config.py` | 3 |
| `evaluation/reporting/` | `core/config.py` | 3 |
| `evaluation/statistics/` | `factors/` | 3 |
| `factor_batch/（其余模块）` | `factors/batch_compute/` | 3 |
| `factor_batch/_phase_write.py` | `factor_batch/（其余模块）` | 3 |
| `factors/` | `factors/（其余模块）` | 3 |
| `factors/champions/` | `evaluation/gates/` | 3 |
| `factors/commercial/` | `core/fin_cache.py` | 3 |
| `factors/commercial/` | `factors/_vectorize.py` | 3 |
| `factors/（其余模块）` | `core/factor_cache.py` | 3 |
| `factors/（其余模块）` | `factors/cross_section_ops.py` | 3 |
| `integrations/short_alpha.py` | `evaluation/statistics/` | 3 |
| `ml/platform/` | `strategies/config.py` | 3 |
| `signals/（其余模块）` | `core/utils.py` | 3 |
| `strategies/` | `strategies/（其余模块）` | 3 |
| `strategies/_runtime/` | `strategies/config.py` | 3 |
| `strategies/compiler.py` | `strategies/_runtime/` | 3 |
| `strategies/（其余模块）` | `backtesting/（其余模块）` | 3 |
| `strategies/protocol.py` | `strategies/_runtime/` | 3 |
| `strategies/regime/` | `evaluation/statistics/` | 3 |
| `strategies/risk/` | `evaluation/reporting/` | 3 |
| `timing_engine/（其余模块）` | `timing_engine/orchestrator.py` | 3 |
| `timing_engine/（其余模块）` | `core/` | 3 |
| `timing_engine/replay_verifier.py` | `timing_engine/（其余模块）` | 3 |
| `timing_engine/tests/` | `core/types.py` | 3 |
| `api/` | `api/（其余模块）` | 2 |
| `backtesting/（其余模块）` | `core/ic_core.py` | 2 |
| `backtesting/（其余模块）` | `backtesting/types.py` | 2 |
| `backtesting/（其余模块）` | `backtesting/data_prep.py` | 2 |
| `backtesting/strategy_compose.py` | `backtesting/（其余模块）` | 2 |
| `cli_commands/_discover_groups.py` | `evaluation/pipeline/` | 2 |
| `cli_commands/（其余模块）` | `attribution/` | 2 |
| `cli_commands/backtest.py` | `core/（其余模块）` | 2 |
| `cli_commands/（其余模块）` | `backtesting/（其余模块）` | 2 |
| `cli_commands/data.py` | `core/store/` | 2 |
| `cli_commands/data.py` | `cli_commands/（其余模块）` | 2 |
| `cli_commands/data.py` | `schemas/（其余模块）` | 2 |
| `cli_commands/（其余模块）` | `data_quality/（其余模块）` | 2 |
| `cli_commands/eval_cmds.py` | `cli_commands/factor/` | 2 |
| `cli_commands/eval_cmds.py` | `evaluation/（其余模块）` | 2 |
| `cli_commands/evaluation.py` | `evaluation/reporting/` | 2 |
| `cli_commands/factor/` | `core/console.py` | 2 |
| `cli_commands/factor/` | `factors/（其余模块）` | 2 |
| `cli_commands/factor/` | `core/factor_cache.py` | 2 |
| `cli_commands/factor/` | `cli_commands/_shared.py` | 2 |
| `cli_commands/factor/` | `data/` | 2 |
| `cli_commands/factor/` | `cli_commands/pipeline/` | 2 |
| `cli_commands/factor/` | `core/panel.py` | 2 |
| `cli_commands/（其余模块）` | `evaluation/reporting/` | 2 |
| `cli_commands/（其余模块）` | `core/store/` | 2 |
| `cli_commands/（其余模块）` | `cli_commands/research.py` | 2 |
| `cli_commands/（其余模块）` | `ml/（其余模块）` | 2 |
| `cli_commands/pipeline/` | `core/config.py` | 2 |
| `cli_commands/（其余模块）` | `cli_commands/pipeline/` | 2 |
| `cli_commands/research.py` | `evaluation/pipeline/` | 2 |
| `cli_commands/research.py` | `evaluation/statistics/` | 2 |
| `core/cache/` | `core/config.py` | 2 |
| `core/（其余模块）` | `factors/base.py` | 2 |
| `core/factor_cache.py` | `core/（其余模块）` | 2 |
| `core/store/` | `core/field_mapping.py` | 2 |
| `core/store/` | `core/config.py` | 2 |
| `data/abstract_data_source.py` | `core/（其余模块）` | 2 |
| `data/akshare_adapter.py` | `data/（其余模块）` | 2 |
| `data/（其余模块）` | `schemas/` | 2 |
| `data/（其余模块）` | `core/store/` | 2 |
| `data/news/` | `data/` | 2 |
| `data/news/` | `data/（其余模块）` | 2 |
| `data/tushare_adapter.py` | `data/（其余模块）` | 2 |
| `data_download/（其余模块）` | `data/abstract_data_source.py` | 2 |
| `data_download/（其余模块）` | `core/symbols.py` | 2 |
| `data_download/（其余模块）` | `schemas/` | 2 |
| `data_download/fetcher.py` | `core/store/` | 2 |
| `data_quality/（其余模块）` | `schemas/` | 2 |
| `data_quality/（其余模块）` | `data/` | 2 |
| `data_quality/scoring_rules.py` | `data_quality/（其余模块）` | 2 |
| `data_quality/spot_check.py` | `data_quality/（其余模块）` | 2 |
| `evaluation/（其余模块）` | `evaluation/reporting/` | 2 |
| `evaluation/pipeline/` | `evaluation/unified_types.py` | 2 |
| `evaluation/pipeline/` | `core/` | 2 |
| `evaluation/pipeline/` | `evaluation/statistics/` | 2 |
| `evaluation/pipeline/` | `evaluation/（其余模块）` | 2 |
| `evaluation/reporting/` | `core/ic_core.py` | 2 |
| `evaluation/reporting/` | `core/types.py` | 2 |
| `evaluation/reporting/` | `backtesting/types.py` | 2 |
| `evaluation/reporting/` | `backtesting/runner.py` | 2 |
| `evaluation/statistics/` | `factors/expression/` | 2 |
| `evaluation/statistics/` | `data/（其余模块）` | 2 |
| `evaluation/statistics/` | `evaluation/（其余模块）` | 2 |
| `factor_batch/_phase_compute.py` | `factor_batch/（其余模块）` | 2 |
| `factor_batch/_phase_compute.py` | `core/store/` | 2 |
| `factor_batch/_phase_write.py` | `core/store/` | 2 |
| `factor_batch/（其余模块）` | `factor_batch/config.py` | 2 |
| `factor_batch/（其余模块）` | `schemas/（其余模块）` | 2 |
| `factors/（其余模块）` | `factors/` | 2 |
| `factors/api/` | `data/abstract_data_source.py` | 2 |
| `factors/api/` | `core/config.py` | 2 |
| `factors/api/` | `factors/base.py` | 2 |
| `factors/base.py` | `factors/（其余模块）` | 2 |
| `factors/base.py` | `factors/expression/` | 2 |
| `factors/（其余模块）` | `factors/compound.py` | 2 |
| `factors/（其余模块）` | `data/` | 2 |
| `factors/commercial/` | `indicators/kernels/` | 2 |
| `factors/（其余模块）` | `indicators/（其余模块）` | 2 |
| `factors/compound.py` | `factors/expression/` | 2 |
| `factors/etf_timing/` | `factors/base.py` | 2 |
| `factors/（其余模块）` | `factors/champions/` | 2 |
| `factors/（其余模块）` | `core/field_mapping.py` | 2 |
| `factors/（其余模块）` | `core/（其余模块）` | 2 |
| `factors/（其余模块）` | `signals/（其余模块）` | 2 |
| `integrations/short_alpha.py` | `backtesting/（其余模块）` | 2 |
| `ml/（其余模块）` | `core/config.py` | 2 |
| `ml/（其余模块）` | `ml/trainer.py` | 2 |
| `ml/contract.py` | `ml/platform/` | 2 |
| `ml/（其余模块）` | `core/ic_core.py` | 2 |
| `ml/（其余模块）` | `core/component.py` | 2 |
| `ml/platform/` | `factors/（其余模块）` | 2 |
| `ml/platform/` | `backtesting/strategy_runner.py` | 2 |
| `ml/platform/` | `backtesting/cost_model.py` | 2 |
| `ml/platform/` | `visualization/` | 2 |
| `ml/platform/` | `strategies/comparison.py` | 2 |
| `ml/platform/` | `strategies/registry.py` | 2 |
| `ml/platform/` | `data/stock_pools.py` | 2 |
| `scoring/（其余模块）` | `data/akshare_adapter.py` | 2 |
| `scoring/（其余模块）` | `core/config.py` | 2 |
| `scoring/（其余模块）` | `core/（其余模块）` | 2 |
| `signals/（其余模块）` | `data/abstract_data_source.py` | 2 |
| `signals/（其余模块）` | `indicators/（其余模块）` | 2 |
| `signals/（其余模块）` | `core/config.py` | 2 |
| `strategies/` | `strategies/risk/` | 2 |
| `strategies/compiler.py` | `strategies/risk/` | 2 |
| `strategies/compiler.py` | `strategies/（其余模块）` | 2 |
| `strategies/composite/` | `strategies/config.py` | 2 |
| `strategies/（其余模块）` | `core/metrics.py` | 2 |
| `strategies/etf_timing_gated.py` | `strategies/（其余模块）` | 2 |
| `strategies/（其余模块）` | `api/（其余模块）` | 2 |
| `strategies/（其余模块）` | `core/` | 2 |
| `strategies/（其余模块）` | `factors/cross_section_ops.py` | 2 |
| `strategies/regime/` | `factors/cross_section_ops.py` | 2 |
| `strategies/risk/` | `backtesting/strategy_runner.py` | 2 |
| `strategies/risk/` | `backtesting/cost_model.py` | 2 |
| `timing_engine/（其余模块）` | `data/event_live.py` | 2 |
| `timing_engine/（其余模块）` | `timing_engine/engine.py` | 2 |
| `timing_engine/（其余模块）` | `data/router.py` | 2 |
| `timing_engine/（其余模块）` | `timing_engine/voting.py` | 2 |
| `timing_engine/tests/` | `timing_engine/（其余模块）` | 2 |
| `visualization/（其余模块）` | `core/types.py` | 2 |
| `api/` | `factors/base.py` | 1 |
| `api/` | `ml/` | 1 |
| `api/` | `cli_commands/eval_cmds.py` | 1 |
| `api/` | `factors/` | 1 |
| `api/` | `core/config.py` | 1 |
| `api/` | `backtesting/strategy_runner.py` | 1 |
| `api/` | `backtesting/cost_model.py` | 1 |
| `api/` | `factors/expression/` | 1 |
| `api/` | `strategies/` | 1 |
| `api/` | `strategies/registry.py` | 1 |
| `api/` | `core/（其余模块）` | 1 |
| `api/` | `strategies/risk/` | 1 |
| `api/` | `ml/（其余模块）` | 1 |
| `api/` | `backtesting/（其余模块）` | 1 |
| `api/` | `factors/（其余模块）` | 1 |
| `api/` | `core/run_context.py` | 1 |
| `api/` | `data/event_live.py` | 1 |
| `api/` | `factor_batch/types.py` | 1 |
| `api/` | `factor_batch/（其余模块）` | 1 |
| `api/` | `core/` | 1 |
| `api/` | `factor_batch/pipeline.py` | 1 |
| `api/（其余模块）` | `strategies/（其余模块）` | 1 |
| `api/（其余模块）` | `core/` | 1 |
| `attribution/（其余模块）` | `core/（其余模块）` | 1 |
| `attribution/（其余模块）` | `data/storage.py` | 1 |
| `backtesting/` | `backtesting/engine.py` | 1 |
| `backtesting/` | `backtesting/metrics.py` | 1 |
| `backtesting/` | `core/types.py` | 1 |
| `backtesting/` | `backtesting/strategy_runner.py` | 1 |
| `backtesting/` | `backtesting/cost_model.py` | 1 |
| `backtesting/` | `backtesting/factor_strategy.py` | 1 |
| `backtesting/` | `backtesting/runner.py` | 1 |
| `backtesting/` | `backtesting/multi_factor.py` | 1 |
| `backtesting/` | `backtesting/sparse_signal.py` | 1 |
| `backtesting/` | `backtesting/walk_forward.py` | 1 |
| `backtesting/` | `backtesting/types.py` | 1 |
| `backtesting/` | `backtesting/data_prep.py` | 1 |
| `backtesting/（其余模块）` | `backtesting/engine.py` | 1 |
| `backtesting/（其余模块）` | `backtesting/multi_factor.py` | 1 |
| `backtesting/engine.py` | `backtesting/types.py` | 1 |
| `backtesting/engine.py` | `backtesting/metrics.py` | 1 |
| `backtesting/engine.py` | `core/types.py` | 1 |
| `backtesting/engine.py` | `core/` | 1 |
| `backtesting/engine.py` | `evaluation/statistics/` | 1 |
| `backtesting/engine.py` | `backtesting/data_prep.py` | 1 |
| `backtesting/engine.py` | `backtesting/cost_model.py` | 1 |
| `backtesting/（其余模块）` | `evaluation/statistics/` | 1 |
| `backtesting/（其余模块）` | `backtesting/strategy_compose.py` | 1 |
| `backtesting/（其余模块）` | `backtesting/walk_forward.py` | 1 |
| `backtesting/factor_strategy.py` | `backtesting/strategy_runner.py` | 1 |
| `backtesting/factor_strategy.py` | `core/types.py` | 1 |
| `backtesting/factor_strategy.py` | `backtesting/cost_model.py` | 1 |
| `backtesting/（其余模块）` | `backtesting/sparse_signal.py` | 1 |
| `backtesting/metrics.py` | `backtesting/types.py` | 1 |
| `backtesting/multi_factor.py` | `backtesting/engine.py` | 1 |
| `backtesting/multi_factor.py` | `core/panel.py` | 1 |
| `backtesting/multi_factor.py` | `evaluation/statistics/` | 1 |
| `backtesting/multi_factor.py` | `core/types.py` | 1 |
| `backtesting/multi_factor.py` | `backtesting/data_prep.py` | 1 |
| `backtesting/multi_factor.py` | `backtesting/（其余模块）` | 1 |
| `backtesting/（其余模块）` | `factors/` | 1 |
| `backtesting/（其余模块）` | `indicators/` | 1 |
| `backtesting/runner.py` | `backtesting/metrics.py` | 1 |
| `backtesting/runner.py` | `backtesting/engine.py` | 1 |
| `backtesting/runner.py` | `backtesting/types.py` | 1 |
| `backtesting/runner.py` | `backtesting/sparse_signal.py` | 1 |
| `backtesting/sparse_signal.py` | `backtesting/engine.py` | 1 |
| `backtesting/sparse_signal.py` | `core/types.py` | 1 |
| `backtesting/sparse_signal.py` | `backtesting/data_prep.py` | 1 |
| `backtesting/strategy_compose.py` | `backtesting/engine.py` | 1 |
| `backtesting/strategy_compose.py` | `factors/` | 1 |
| `backtesting/strategy_compose.py` | `backtesting/metrics.py` | 1 |
| `backtesting/strategy_compose.py` | `backtesting/data_prep.py` | 1 |
| `backtesting/strategy_runner.py` | `core/types.py` | 1 |
| `backtesting/strategy_runner.py` | `backtesting/cost_model.py` | 1 |
| `backtesting/types.py` | `backtesting/cost_model.py` | 1 |
| `backtesting/（其余模块）` | `backtesting/strategy_runner.py` | 1 |
| `backtesting/（其余模块）` | `backtesting/cost_model.py` | 1 |
| `backtesting/walk_forward.py` | `core/types.py` | 1 |
| `backtesting/walk_forward.py` | `backtesting/engine.py` | 1 |
| `backtesting/（其余模块）` | `core/config.py` | 1 |
| `backtesting/（其余模块）` | `core/run_context.py` | 1 |
| `（顶层其余模块）` | `core/（其余模块）` | 1 |
| `（顶层其余模块）` | `core/run_context.py` | 1 |
| `（顶层其余模块）` | `cli_commands/（其余模块）` | 1 |
| `cli_commands/_discover_groups.py` | `cli_commands/_shared.py` | 1 |
| `cli_commands/_discover_groups.py` | `evaluation/statistics/` | 1 |
| `cli_commands/_discover_groups.py` | `core/config.py` | 1 |
| `cli_commands/_discover_groups.py` | `core/run_context.py` | 1 |
| `cli_commands/_discover_groups.py` | `core/md2html.py` | 1 |
| `cli_commands/_shared.py` | `core/console.py` | 1 |
| `cli_commands/_shared.py` | `data/` | 1 |
| `cli_commands/_shared.py` | `core/cache/` | 1 |
| `cli_commands/_shared.py` | `factors/` | 1 |
| `cli_commands/_shared.py` | `core/config.py` | 1 |
| `cli_commands/_shared.py` | `data/_error.py` | 1 |
| `cli_commands/backtest.py` | `factors/` | 1 |
| `cli_commands/backtest.py` | `cli_commands/pipeline/` | 1 |
| `cli_commands/backtest.py` | `core/config.py` | 1 |
| `cli_commands/backtest.py` | `strategies/` | 1 |
| `cli_commands/backtest.py` | `cli_commands/research.py` | 1 |
| `cli_commands/backtest.py` | `backtesting/` | 1 |
| `cli_commands/backtest.py` | `data/` | 1 |
| `cli_commands/backtest.py` | `visualization/（其余模块）` | 1 |
| `cli_commands/backtest.py` | `backtesting/walk_forward.py` | 1 |
| `cli_commands/backtest.py` | `core/run_context.py` | 1 |
| `cli_commands/backtest.py` | `core/field_mapping.py` | 1 |
| `cli_commands/backtest.py` | `strategies/（其余模块）` | 1 |
| `cli_commands/backtest.py` | `core/symbols.py` | 1 |
| `cli_commands/backtest.py` | `data/stock_pools.py` | 1 |
| `cli_commands/backtest.py` | `core/md2html.py` | 1 |
| `cli_commands/（其余模块）` | `strategies/（其余模块）` | 1 |
| `cli_commands/data.py` | `cli_commands/field_cmds.py` | 1 |
| `cli_commands/data.py` | `evaluation/statistics/` | 1 |
| `cli_commands/data.py` | `cli_commands/pipeline/` | 1 |
| `cli_commands/data.py` | `core/config.py` | 1 |
| `cli_commands/data.py` | `data_quality/validation.py` | 1 |
| `cli_commands/data.py` | `schemas/` | 1 |
| `cli_commands/data.py` | `data/` | 1 |
| `cli_commands/data.py` | `data_quality/spot_check.py` | 1 |
| `cli_commands/data.py` | `api/` | 1 |
| `cli_commands/data.py` | `data/router.py` | 1 |
| `cli_commands/data.py` | `core/run_context.py` | 1 |
| `cli_commands/data.py` | `core/factor_cache.py` | 1 |
| `cli_commands/data.py` | `data/abstract_data_source.py` | 1 |
| `cli_commands/data.py` | `data_download/（其余模块）` | 1 |
| `cli_commands/data.py` | `core/field_mapping.py` | 1 |
| `cli_commands/data.py` | `data/event_live.py` | 1 |
| `cli_commands/data.py` | `core/` | 1 |
| `cli_commands/data.py` | `core/symbols.py` | 1 |
| `cli_commands/data.py` | `data/（其余模块）` | 1 |
| `cli_commands/data.py` | `data/stock_pools.py` | 1 |
| `cli_commands/（其余模块）` | `schemas/` | 1 |
| `cli_commands/eval_cmds.py` | `core/factor_cache.py` | 1 |
| `cli_commands/eval_cmds.py` | `core/run_context.py` | 1 |
| `cli_commands/eval_cmds.py` | `cli_commands/evaluation.py` | 1 |
| `cli_commands/eval_cmds.py` | `evaluation/reporting/` | 1 |
| `cli_commands/eval_cmds.py` | `cli_commands/（其余模块）` | 1 |
| `cli_commands/eval_cmds.py` | `backtesting/（其余模块）` | 1 |
| `cli_commands/eval_cmds.py` | `core/` | 1 |
| `cli_commands/eval_cmds.py` | `core/config.py` | 1 |
| `cli_commands/eval_cmds.py` | `cli_commands/_discover_groups.py` | 1 |
| `cli_commands/eval_cmds.py` | `cli_commands/research.py` | 1 |
| `cli_commands/evaluation.py` | `core/panel.py` | 1 |
| `cli_commands/evaluation.py` | `evaluation/pipeline/` | 1 |
| `cli_commands/evaluation.py` | `evaluation/（其余模块）` | 1 |
| `cli_commands/evaluation.py` | `backtesting/factor_strategy.py` | 1 |
| `cli_commands/evaluation.py` | `core/` | 1 |
| `cli_commands/evaluation.py` | `evaluation/unified_types.py` | 1 |
| `cli_commands/evaluation.py` | `core/config.py` | 1 |
| `cli_commands/evaluation.py` | `core/run_context.py` | 1 |
| `cli_commands/（其余模块）` | `factors/` | 1 |
| `cli_commands/（其余模块）` | `factors/（其余模块）` | 1 |
| `cli_commands/factor/` | `factor_batch/cli.py` | 1 |
| `cli_commands/factor/` | `cli_commands/（其余模块）` | 1 |
| `cli_commands/factor/` | `core/ic_core.py` | 1 |
| `cli_commands/factor/` | `factors/base.py` | 1 |
| `cli_commands/factor/` | `factor_batch/config.py` | 1 |
| `cli_commands/factor/` | `data/router.py` | 1 |
| `cli_commands/factor/` | `data/_error.py` | 1 |
| `cli_commands/factor/` | `evaluation/reporting/` | 1 |
| `cli_commands/factor/` | `backtesting/types.py` | 1 |
| `cli_commands/factor/` | `evaluation/unified_types.py` | 1 |
| `cli_commands/factor/` | `core/（其余模块）` | 1 |
| `cli_commands/field_cmds.py` | `core/store/` | 1 |
| `cli_commands/field_cmds.py` | `core/field_mapping.py` | 1 |
| `cli_commands/field_cmds.py` | `schemas/base.py` | 1 |
| `cli_commands/（其余模块）` | `ml/platform/` | 1 |
| `cli_commands/market/` | `cli_commands/market_assessment.py` | 1 |
| `cli_commands/market/` | `cli_commands/news.py` | 1 |
| `cli_commands/market/` | `core/config.py` | 1 |
| `cli_commands/market/` | `core/console.py` | 1 |
| `cli_commands/（其余模块）` | `evaluation/pipeline/` | 1 |
| `cli_commands/market_assessment.py` | `core/` | 1 |
| `cli_commands/（其余模块）` | `timing_engine/（其余模块）` | 1 |
| `cli_commands/（其余模块）` | `signals/（其余模块）` | 1 |
| `cli_commands/（其余模块）` | `ml/contract.py` | 1 |
| `cli_commands/（其余模块）` | `ml/` | 1 |
| `cli_commands/（其余模块）` | `factor_batch/（其余模块）` | 1 |
| `cli_commands/news.py` | `core/md2html.py` | 1 |
| `cli_commands/news.py` | `core/config.py` | 1 |
| `cli_commands/news.py` | `data/router.py` | 1 |
| `cli_commands/news.py` | `attribution/（其余模块）` | 1 |
| `cli_commands/（其余模块）` | `notify/（其余模块）` | 1 |
| `cli_commands/（其余模块）` | `core/factor_cache.py` | 1 |
| `cli_commands/research.py` | `ml/` | 1 |
| `cli_commands/research.py` | `factors/` | 1 |
| `cli_commands/research.py` | `core/types.py` | 1 |
| `cli_commands/research.py` | `cli_commands/pipeline/` | 1 |
| `cli_commands/research.py` | `core/config.py` | 1 |
| `cli_commands/research.py` | `core/panel.py` | 1 |
| `cli_commands/research.py` | `visualization/` | 1 |
| `cli_commands/research.py` | `backtesting/factor_strategy.py` | 1 |
| `cli_commands/research.py` | `api/` | 1 |
| `cli_commands/research.py` | `core/run_context.py` | 1 |
| `cli_commands/research.py` | `core/factor_cache.py` | 1 |
| `cli_commands/research.py` | `core/field_mapping.py` | 1 |
| `cli_commands/research.py` | `core/` | 1 |
| `cli_commands/schema_cmds.py` | `core/field_mapping.py` | 1 |
| `cli_commands/schema_cmds.py` | `schemas/base.py` | 1 |
| `cli_commands/（其余模块）` | `scoring/（其余模块）` | 1 |
| `cli_commands/（其余模块）` | `api/` | 1 |
| `cli_commands/signal.py` | `signals/base.py` | 1 |
| `cli_commands/signal.py` | `core/run_context.py` | 1 |
| `cli_commands/signal.py` | `cli_commands/signal_routine.py` | 1 |
| `cli_commands/signal.py` | `core/` | 1 |
| `cli_commands/signal.py` | `core/config.py` | 1 |
| `cli_commands/signal.py` | `signals/（其余模块）` | 1 |
| `cli_commands/signal.py` | `data/router.py` | 1 |
| `cli_commands/signal.py` | `core/（其余模块）` | 1 |
| `cli_commands/signal.py` | `core/md2html.py` | 1 |
| `cli_commands/signal_routine.py` | `signals/base.py` | 1 |
| `cli_commands/signal_routine.py` | `signals/（其余模块）` | 1 |
| `cli_commands/signal_routine.py` | `data/storage.py` | 1 |
| `cli_commands/signal_routine.py` | `data/tushare_adapter.py` | 1 |
| `cli_commands/signal_routine.py` | `core/config.py` | 1 |
| `cli_commands/signal_routine.py` | `data/stock_pools.py` | 1 |
| `cli_commands/signal_routine.py` | `core/run_context.py` | 1 |
| `cli_commands/signal_routine.py` | `core/md2html.py` | 1 |
| `cli_commands/strategy_commands.py` | `strategies/comparison.py` | 1 |
| `cli_commands/strategy_commands.py` | `backtesting/` | 1 |
| `cli_commands/strategy_commands.py` | `core/console.py` | 1 |
| `cli_commands/strategy_commands.py` | `strategies/` | 1 |
| `cli_commands/strategy_commands.py` | `strategies/registry.py` | 1 |
| `cli_commands/strategy_commands.py` | `strategies/legacy/` | 1 |
| `cli_commands/strategy_commands.py` | `core/` | 1 |
| `cli_commands/strategy_commands.py` | `core/run_context.py` | 1 |
| `cli_commands/strategy_commands.py` | `core/md2html.py` | 1 |
| `cli_commands/（其余模块）` | `data/（其余模块）` | 1 |
| `cli_commands/timing.py` | `data/abstract_data_source.py` | 1 |
| `cli_commands/timing.py` | `timing_engine/runner.py` | 1 |
| `cli_commands/timing.py` | `timing_engine/config.py` | 1 |
| `cli_commands/timing.py` | `timing_engine/output.py` | 1 |
| `cli_commands/timing.py` | `timing_engine/replay_verifier.py` | 1 |
| `cli_commands/timing.py` | `core/field_mapping.py` | 1 |
| `cli_commands/timing.py` | `cli_commands/（其余模块）` | 1 |
| `cli_commands/timing.py` | `timing_engine/engine.py` | 1 |
| `cli_commands/timing.py` | `cli_commands/pipeline/` | 1 |
| `cli_commands/timing.py` | `timing_engine/calibrate_pipeline.py` | 1 |
| `cli_commands/timing.py` | `core/config.py` | 1 |
| `cli_commands/timing.py` | `core/run_context.py` | 1 |
| `cli_commands/（其余模块）` | `visualization/charts/` | 1 |
| `core/` | `core/factor_cache.py` | 1 |
| `core/` | `core/utils.py` | 1 |
| `core/` | `core/field_mapping.py` | 1 |
| `core/` | `core/（其余模块）` | 1 |
| `core/` | `core/types.py` | 1 |
| `core/` | `core/cache/` | 1 |
| `core/（其余模块）` | `core/ic_core.py` | 1 |
| `core/cache/` | `core/（其余模块）` | 1 |
| `core/cache/` | `core/field_mapping.py` | 1 |
| `core/cache/` | `schemas/（其余模块）` | 1 |
| `core/cache/` | `core/store/` | 1 |
| `core/（其余模块）` | `core/factor_cache.py` | 1 |
| `core/（其余模块）` | `core/store/` | 1 |
| `core/（其余模块）` | `core/metrics.py` | 1 |
| `core/（其余模块）` | `core/` | 1 |
| `core/fin_cache.py` | `core/utils.py` | 1 |
| `core/fin_normalize.py` | `core/fin_cache.py` | 1 |
| `core/panel.py` | `core/ic_core.py` | 1 |
| `core/run_context.py` | `core/config.py` | 1 |
| `core/run_context.py` | `core/md2html.py` | 1 |
| `core/store/` | `schemas/` | 1 |
| `core/store/` | `core/（其余模块）` | 1 |
| `core/store/` | `core/cache/` | 1 |
| `core/（其余模块）` | `core/types.py` | 1 |
| `core/symbols.py` | `core/config.py` | 1 |
| `core/symbols.py` | `core/field_mapping.py` | 1 |
| `core/utils.py` | `core/types.py` | 1 |
| `core/utils.py` | `core/store/` | 1 |
| `data/` | `core/config.py` | 1 |
| `data/` | `data/akshare_adapter.py` | 1 |
| `data/` | `data/storage.py` | 1 |
| `data/` | `data/eastmoney_adapter.py` | 1 |
| `data/` | `data/_registry.py` | 1 |
| `data/` | `schemas/` | 1 |
| `data/` | `data/tushare_adapter.py` | 1 |
| `data/` | `data/session_cache.py` | 1 |
| `data/` | `data/router.py` | 1 |
| `data/` | `data/abstract_data_source.py` | 1 |
| `data/` | `core/symbols.py` | 1 |
| `data/（其余模块）` | `data/_error.py` | 1 |
| `data/_registry.py` | `data/abstract_data_source.py` | 1 |
| `data/_registry.py` | `schemas/base.py` | 1 |
| `data/abstract_data_source.py` | `core/field_mapping.py` | 1 |
| `data/abstract_data_source.py` | `data/router.py` | 1 |
| `data/abstract_data_source.py` | `data/_registry.py` | 1 |
| `data/abstract_data_source.py` | `core/types.py` | 1 |
| `data/abstract_data_source.py` | `data/session_cache.py` | 1 |
| `data/abstract_data_source.py` | `data/stock_pools.py` | 1 |
| `data/abstract_data_source.py` | `data/_error.py` | 1 |
| `data/abstract_data_source.py` | `data/contracts/` | 1 |
| `data/abstract_data_source.py` | `data/（其余模块）` | 1 |
| `data/akshare_adapter.py` | `data/abstract_data_source.py` | 1 |
| `data/akshare_adapter.py` | `data/storage.py` | 1 |
| `data/akshare_adapter.py` | `core/utils.py` | 1 |
| `data/akshare_adapter.py` | `core/field_mapping.py` | 1 |
| `data/akshare_adapter.py` | `data/_registry.py` | 1 |
| `data/akshare_adapter.py` | `core/config.py` | 1 |
| `data/akshare_adapter.py` | `data/router.py` | 1 |
| `data/akshare_adapter.py` | `data/_error.py` | 1 |
| `data/akshare_adapter.py` | `data/news/` | 1 |
| `data/eastmoney_adapter.py` | `data/abstract_data_source.py` | 1 |
| `data/eastmoney_adapter.py` | `core/utils.py` | 1 |
| `data/eastmoney_adapter.py` | `core/field_mapping.py` | 1 |
| `data/eastmoney_adapter.py` | `data/_registry.py` | 1 |
| `data/eastmoney_adapter.py` | `core/config.py` | 1 |
| `data/eastmoney_adapter.py` | `core/（其余模块）` | 1 |
| `data/eastmoney_adapter.py` | `data/_error.py` | 1 |
| `data/eastmoney_adapter.py` | `data/（其余模块）` | 1 |
| `data/event_live.py` | `core/config.py` | 1 |
| `data/event_live.py` | `data/router.py` | 1 |
| `data/event_live.py` | `core/store/` | 1 |
| `data/（其余模块）` | `data/router.py` | 1 |
| `data/news/` | `data/storage.py` | 1 |
| `data/news/` | `schemas/` | 1 |
| `data/news/` | `core/store/` | 1 |
| `data/news/` | `data/tushare_adapter.py` | 1 |
| `data/news/` | `data/akshare_adapter.py` | 1 |
| `data/（其余模块）` | `core/（其余模块）` | 1 |
| `data/router.py` | `data/abstract_data_source.py` | 1 |
| `data/router.py` | `schemas/` | 1 |
| `data/router.py` | `data/storage.py` | 1 |
| `data/router.py` | `data_download/（其余模块）` | 1 |
| `data/router.py` | `data/_registry.py` | 1 |
| `data/router.py` | `schemas/base.py` | 1 |
| `data/router.py` | `core/cache/` | 1 |
| `data/router.py` | `data/_error.py` | 1 |
| `data/session_cache.py` | `schemas/` | 1 |
| `data/session_cache.py` | `core/store/` | 1 |
| `data/session_cache.py` | `core/fin_normalize.py` | 1 |
| `data/session_cache.py` | `core/fin_cache.py` | 1 |
| `data/session_cache.py` | `core/` | 1 |
| `data/session_cache.py` | `core/config.py` | 1 |
| `data/stock_pools.py` | `data/` | 1 |
| `data/stock_pools.py` | `core/symbols.py` | 1 |
| `data/storage.py` | `data/abstract_data_source.py` | 1 |
| `data/storage.py` | `schemas/` | 1 |
| `data/storage.py` | `core/store/` | 1 |
| `data/storage.py` | `data/（其余模块）` | 1 |
| `data/storage.py` | `core/config.py` | 1 |
| `data/storage.py` | `data/akshare_adapter.py` | 1 |
| `data/tushare_adapter.py` | `data/abstract_data_source.py` | 1 |
| `data/tushare_adapter.py` | `data/storage.py` | 1 |
| `data/tushare_adapter.py` | `schemas/` | 1 |
| `data/tushare_adapter.py` | `core/field_mapping.py` | 1 |
| `data/tushare_adapter.py` | `data/_registry.py` | 1 |
| `data/tushare_adapter.py` | `core/config.py` | 1 |
| `data/tushare_adapter.py` | `data/router.py` | 1 |
| `data/tushare_adapter.py` | `core/（其余模块）` | 1 |
| `data/（其余模块）` | `core/utils.py` | 1 |
| `data_download/（其余模块）` | `data/stock_pools.py` | 1 |
| `data_download/（其余模块）` | `data/router.py` | 1 |
| `data_download/compute_index_valuation.py` | `schemas/` | 1 |
| `data_download/compute_index_valuation.py` | `core/store/` | 1 |
| `data_download/compute_index_valuation.py` | `data/tushare_adapter.py` | 1 |
| `data_download/compute_index_valuation.py` | `core/config.py` | 1 |
| `data_download/compute_index_valuation.py` | `data_download/（其余模块）` | 1 |
| `data_download/compute_index_valuation.py` | `data/router.py` | 1 |
| `data_download/（其余模块）` | `data_download/compute_index_valuation.py` | 1 |
| `data_download/fetcher.py` | `schemas/` | 1 |
| `data_download/fetcher.py` | `data/stock_pools.py` | 1 |
| `data_download/fetcher.py` | `core/symbols.py` | 1 |
| `data_download/fetcher.py` | `core/config.py` | 1 |
| `data_download/fetcher.py` | `data/router.py` | 1 |
| `data_download/fetcher.py` | `core/（其余模块）` | 1 |
| `data_download/（其余模块）` | `core/field_mapping.py` | 1 |
| `data_download/（其余模块）` | `data/_registry.py` | 1 |
| `data_download/（其余模块）` | `data/` | 1 |
| `data_quality/` | `data_quality/scoring_rules.py` | 1 |
| `data_quality/` | `data_quality/validation.py` | 1 |
| `data_quality/` | `data_quality/spot_check.py` | 1 |
| `data_quality/` | `data_quality/sources.py` | 1 |
| `data_quality/` | `data_quality/comparator.py` | 1 |
| `data_quality/` | `data_quality/source_registry.py` | 1 |
| `data_quality/（其余模块）` | `core/field_mapping.py` | 1 |
| `data_quality/（其余模块）` | `core/store/` | 1 |
| `data_quality/comparator.py` | `data_quality/sources.py` | 1 |
| `data_quality/（其余模块）` | `data_quality/scoring_rules.py` | 1 |
| `data_quality/scoring_rules.py` | `data/` | 1 |
| `data_quality/scoring_rules.py` | `core/config.py` | 1 |
| `data_quality/scoring_rules.py` | `data_quality/sources.py` | 1 |
| `data_quality/scoring_rules.py` | `data_quality/comparator.py` | 1 |
| `data_quality/scoring_rules.py` | `data_quality/source_registry.py` | 1 |
| `data_quality/source_registry.py` | `data_quality/sources.py` | 1 |
| `data_quality/sources.py` | `data/` | 1 |
| `data_quality/spot_check.py` | `data/` | 1 |
| `data_quality/spot_check.py` | `core/config.py` | 1 |
| `data_quality/spot_check.py` | `data_quality/sources.py` | 1 |
| `data_quality/spot_check.py` | `data_quality/comparator.py` | 1 |
| `data_quality/spot_check.py` | `data_quality/source_registry.py` | 1 |
| `data_quality/validation.py` | `data/` | 1 |
| `data_quality/validation.py` | `data_quality/sources.py` | 1 |
| `data_quality/validation.py` | `data_quality/comparator.py` | 1 |
| `data_quality/validation.py` | `data_quality/source_registry.py` | 1 |
| `data_quality/（其余模块）` | `data/akshare_adapter.py` | 1 |
| `data_quality/（其余模块）` | `data/eastmoney_adapter.py` | 1 |
| `evaluation/（其余模块）` | `evaluation/gates/` | 1 |
| `evaluation/（其余模块）` | `evaluation/statistics/` | 1 |
| `evaluation/（其余模块）` | `evaluation/unified_types.py` | 1 |
| `evaluation/（其余模块）` | `core/` | 1 |
| `evaluation/gates/` | `core/（其余模块）` | 1 |
| `evaluation/gates/` | `data/abstract_data_source.py` | 1 |
| `evaluation/gates/` | `factors/base.py` | 1 |
| `evaluation/gates/` | `factors/expression/` | 1 |
| `evaluation/gates/` | `core/` | 1 |
| `evaluation/gates/` | `evaluation/（其余模块）` | 1 |
| `evaluation/gates/` | `evaluation/reporting/` | 1 |
| `evaluation/gates/` | `backtesting/walk_forward.py` | 1 |
| `evaluation/（其余模块）` | `factors/` | 1 |
| `evaluation/（其余模块）` | `core/panel.py` | 1 |
| `evaluation/pipeline/` | `core/（其余模块）` | 1 |
| `evaluation/（其余模块）` | `backtesting/（其余模块）` | 1 |
| `evaluation/reporting/` | `factors/（其余模块）` | 1 |
| `evaluation/reporting/` | `core/factor_cache.py` | 1 |
| `evaluation/reporting/` | `core/` | 1 |
| `evaluation/reporting/` | `backtesting/walk_forward.py` | 1 |
| `evaluation/reporting/` | `evaluation/gates/` | 1 |
| `evaluation/statistics/` | `factors/base.py` | 1 |
| `evaluation/statistics/` | `core/types.py` | 1 |
| `evaluation/statistics/` | `data/_error.py` | 1 |
| `evaluation/statistics/` | `evaluation/reporting/` | 1 |
| `evaluation/statistics/` | `evaluation/unified_types.py` | 1 |
| `evaluation/statistics/` | `core/store/` | 1 |
| `evaluation/unified_types.py` | `factors/base.py` | 1 |
| `evaluation/unified_types.py` | `factor_batch/（其余模块）` | 1 |
| `evaluation/unified_types.py` | `factors/expression/` | 1 |
| `evaluation/unified_types.py` | `evaluation/（其余模块）` | 1 |
| `evaluation/unified_types.py` | `core/` | 1 |
| `evaluation/unified_types.py` | `core/（其余模块）` | 1 |
| `factor_batch/（其余模块）` | `factor_batch/data.py` | 1 |
| `factor_batch/（其余模块）` | `factor_batch/pipeline.py` | 1 |
| `factor_batch/（其余模块）` | `factor_batch/types.py` | 1 |
| `factor_batch/（其余模块）` | `factor_batch/cli.py` | 1 |
| `factor_batch/_phase_compute.py` | `factor_batch/_phase_write.py` | 1 |
| `factor_batch/_phase_compute.py` | `data/abstract_data_source.py` | 1 |
| `factor_batch/_phase_compute.py` | `data/storage.py` | 1 |
| `factor_batch/_phase_compute.py` | `factors/base.py` | 1 |
| `factor_batch/_phase_compute.py` | `schemas/（其余模块）` | 1 |
| `factor_batch/_phase_compute.py` | `factors/` | 1 |
| `factor_batch/_phase_compute.py` | `factor_batch/types.py` | 1 |
| `factor_batch/_phase_compute.py` | `core/fin_cache.py` | 1 |
| `factor_batch/_phase_compute.py` | `data/session_cache.py` | 1 |
| `factor_batch/_phase_compute.py` | `factors/batch_compute/` | 1 |
| `factor_batch/_phase_write.py` | `schemas/（其余模块）` | 1 |
| `factor_batch/_phase_write.py` | `factor_batch/types.py` | 1 |
| `factor_batch/_phase_write.py` | `factor_batch/_pipeline_helpers.py` | 1 |
| `factor_batch/_phase_write.py` | `core/config.py` | 1 |
| `factor_batch/_pipeline_helpers.py` | `data/abstract_data_source.py` | 1 |
| `factor_batch/_pipeline_helpers.py` | `core/（其余模块）` | 1 |
| `factor_batch/_pipeline_helpers.py` | `factor_batch/data.py` | 1 |
| `factor_batch/_pipeline_helpers.py` | `factor_batch/（其余模块）` | 1 |
| `factor_batch/_pipeline_helpers.py` | `factor_batch/types.py` | 1 |
| `factor_batch/_pipeline_helpers.py` | `factors/` | 1 |
| `factor_batch/_pipeline_helpers.py` | `data/session_cache.py` | 1 |
| `factor_batch/_pipeline_helpers.py` | `core/config.py` | 1 |
| `factor_batch/（其余模块）` | `factors/（其余模块）` | 1 |
| `factor_batch/cli.py` | `data/abstract_data_source.py` | 1 |
| `factor_batch/cli.py` | `factor_batch/data.py` | 1 |
| `factor_batch/cli.py` | `data/storage.py` | 1 |
| `factor_batch/cli.py` | `data/session_cache.py` | 1 |
| `factor_batch/cli.py` | `factor_batch/config.py` | 1 |
| `factor_batch/cli.py` | `factor_batch/types.py` | 1 |
| `factor_batch/cli.py` | `factor_batch/_phase_compute.py` | 1 |
| `factor_batch/cli.py` | `factor_batch/_pipeline_helpers.py` | 1 |
| `factor_batch/cli.py` | `core/symbols.py` | 1 |
| `factor_batch/cli.py` | `core/config.py` | 1 |
| `factor_batch/cli.py` | `data/stock_pools.py` | 1 |
| `factor_batch/cli.py` | `core/（其余模块）` | 1 |
| `factor_batch/cli.py` | `factor_batch/pipeline.py` | 1 |
| `factor_batch/cli.py` | `core/run_context.py` | 1 |
| `factor_batch/config.py` | `core/config.py` | 1 |
| `factor_batch/config.py` | `factors/` | 1 |
| `factor_batch/data.py` | `core/config.py` | 1 |
| `factor_batch/data.py` | `data/abstract_data_source.py` | 1 |
| `factor_batch/data.py` | `data/storage.py` | 1 |
| `factor_batch/data.py` | `schemas/` | 1 |
| `factor_batch/（其余模块）` | `core/field_mapping.py` | 1 |
| `factor_batch/（其余模块）` | `data/abstract_data_source.py` | 1 |
| `factor_batch/（其余模块）` | `data/_error.py` | 1 |
| `factor_batch/pipeline.py` | `factor_batch/_phase_write.py` | 1 |
| `factor_batch/pipeline.py` | `factor_batch/data.py` | 1 |
| `factor_batch/pipeline.py` | `data/abstract_data_source.py` | 1 |
| `factor_batch/pipeline.py` | `factor_batch/config.py` | 1 |
| `factor_batch/pipeline.py` | `factors/` | 1 |
| `factor_batch/pipeline.py` | `factor_batch/types.py` | 1 |
| `factor_batch/pipeline.py` | `factor_batch/_phase_compute.py` | 1 |
| `factor_batch/pipeline.py` | `core/fin_cache.py` | 1 |
| `factor_batch/pipeline.py` | `factor_batch/_pipeline_helpers.py` | 1 |
| `factor_batch/pipeline.py` | `data/session_cache.py` | 1 |
| `factor_batch/pipeline.py` | `core/config.py` | 1 |
| `factor_batch/pipeline.py` | `factors/（其余模块）` | 1 |
| `factor_batch/（其余模块）` | `core/cache/` | 1 |
| `factor_batch/types.py` | `factor_batch/config.py` | 1 |
| `factors/` | `factors/macro_base.py` | 1 |
| `factors/` | `factors/base.py` | 1 |
| `factors/` | `factors/compound.py` | 1 |
| `factors/` | `factors/pipeline.py` | 1 |
| `factors/` | `factors/api/` | 1 |
| `factors/（其余模块）` | `data/session_cache.py` | 1 |
| `factors/（其余模块）` | `data/_error.py` | 1 |
| `factors/_vectorize.py` | `core/config.py` | 1 |
| `factors/_vectorize.py` | `factors/（其余模块）` | 1 |
| `factors/_vectorize.py` | `factors/base.py` | 1 |
| `factors/api/` | `core/utils.py` | 1 |
| `factors/api/` | `core/cache/` | 1 |
| `factors/api/` | `factors/（其余模块）` | 1 |
| `factors/api/` | `factors/pipeline.py` | 1 |
| `factors/base.py` | `data/abstract_data_source.py` | 1 |
| `factors/base.py` | `factors/compound.py` | 1 |
| `factors/base.py` | `core/（其余模块）` | 1 |
| `factors/base.py` | `data/session_cache.py` | 1 |
| `factors/base.py` | `core/config.py` | 1 |
| `factors/batch_compute/` | `indicators/kernels/` | 1 |
| `factors/batch_compute/` | `indicators/（其余模块）` | 1 |
| `factors/batch_compute/` | `data/_error.py` | 1 |
| `factors/batch_compute/` | `data/abstract_data_source.py` | 1 |
| `factors/batch_compute/` | `schemas/` | 1 |
| `factors/batch_compute/` | `data/session_cache.py` | 1 |
| `factors/champions/` | `core/types.py` | 1 |
| `factors/champions/` | `evaluation/reporting/` | 1 |
| `factors/champions/` | `evaluation/unified_types.py` | 1 |
| `factors/commercial/` | `factors/（其余模块）` | 1 |
| `factors/（其余模块）` | `evaluation/statistics/` | 1 |
| `factors/compound.py` | `factors/base.py` | 1 |
| `factors/compound.py` | `core/utils.py` | 1 |
| `factors/compound.py` | `core/config.py` | 1 |
| `factors/（其余模块）` | `data/event_live.py` | 1 |
| `factors/defense_panel_base.py` | `core/factor_cache.py` | 1 |
| `factors/defense_panel_base.py` | `data/abstract_data_source.py` | 1 |
| `factors/defense_panel_base.py` | `factors/base.py` | 1 |
| `factors/defense_panel_base.py` | `data/event_live.py` | 1 |
| `factors/defense_panel_base.py` | `core/` | 1 |
| `factors/（其余模块）` | `factors/financials/` | 1 |
| `factors/（其余模块）` | `data/router.py` | 1 |
| `factors/etf_timing/` | `factors/macro_base.py` | 1 |
| `factors/etf_timing/` | `data/abstract_data_source.py` | 1 |
| `factors/etf_timing/` | `schemas/` | 1 |
| `factors/etf_timing/` | `core/store/` | 1 |
| `factors/etf_timing/` | `data/event_live.py` | 1 |
| `factors/etf_timing/` | `core/config.py` | 1 |
| `factors/expression/` | `indicators/` | 1 |
| `factors/（其余模块）` | `factors/expression/` | 1 |
| `factors/（其余模块）` | `factors/batch_compute/` | 1 |
| `factors/（其余模块）` | `schemas/` | 1 |
| `factors/industry.py` | `data/abstract_data_source.py` | 1 |
| `factors/industry.py` | `factors/base.py` | 1 |
| `factors/intraday_utils.py` | `core/field_mapping.py` | 1 |
| `factors/intraday_utils.py` | `core/utils.py` | 1 |
| `factors/（其余模块）` | `data/storage.py` | 1 |
| `factors/macro_base.py` | `factors/base.py` | 1 |
| `factors/pipeline.py` | `data/abstract_data_source.py` | 1 |
| `factors/pipeline.py` | `factors/industry.py` | 1 |
| `factors/pipeline.py` | `factors/base.py` | 1 |
| `factors/pipeline.py` | `core/utils.py` | 1 |
| `factors/pipeline.py` | `factors/（其余模块）` | 1 |
| `factors/（其余模块）` | `factors/api/` | 1 |
| `factors/（其余模块）` | `data/（其余模块）` | 1 |
| `factors/smallcap_value.py` | `data/router.py` | 1 |
| `factors/smallcap_value.py` | `core/` | 1 |
| `factors/smallcap_value.py` | `factors/base.py` | 1 |
| `factors/（其余模块）` | `core/fin_cache.py` | 1 |
| `factors/volatility_extended.py` | `indicators/` | 1 |
| `factors/volatility_extended.py` | `factors/_vectorize.py` | 1 |
| `factors/volatility_extended.py` | `factors/base.py` | 1 |
| `factors/volatility_extended.py` | `core/utils.py` | 1 |
| `factors/volatility_extended.py` | `core/field_mapping.py` | 1 |
| `factors/volatility_extended.py` | `indicators/（其余模块）` | 1 |
| `factors/volatility_extended.py` | `indicators/kernels/` | 1 |
| `factors/volatility_extended.py` | `core/config.py` | 1 |
| `indicators/` | `indicators/（其余模块）` | 1 |
| `integrations/short_alpha.py` | `backtesting/metrics.py` | 1 |
| `integrations/short_alpha.py` | `backtesting/walk_forward.py` | 1 |
| `integrations/short_alpha.py` | `evaluation/（其余模块）` | 1 |
| `ml/` | `ml/trainer.py` | 1 |
| `ml/` | `ml/contract.py` | 1 |
| `ml/` | `ml/contracts.py` | 1 |
| `ml/（其余模块）` | `core/run_context.py` | 1 |
| `ml/（其余模块）` | `backtesting/metrics.py` | 1 |
| `ml/（其余模块）` | `evaluation/statistics/` | 1 |
| `ml/（其余模块）` | `core/（其余模块）` | 1 |
| `ml/（其余模块）` | `ml/contract.py` | 1 |
| `ml/contract.py` | `ml/（其余模块）` | 1 |
| `ml/contract.py` | `core/config.py` | 1 |
| `ml/contract.py` | `core/（其余模块）` | 1 |
| `ml/platform/` | `attribution/` | 1 |
| `ml/platform/` | `backtesting/` | 1 |
| `ml/platform/` | `core/types.py` | 1 |
| `ml/platform/` | `backtesting/walk_forward.py` | 1 |
| `ml/platform/` | `factors/pipeline.py` | 1 |
| `ml/platform/` | `evaluation/statistics/` | 1 |
| `ml/platform/` | `visualization/（其余模块）` | 1 |
| `ml/platform/` | `strategies/composite/` | 1 |
| `ml/platform/` | `core/factor_cache.py` | 1 |
| `ml/platform/` | `ml/（其余模块）` | 1 |
| `ml/platform/` | `ml/contracts.py` | 1 |
| `ml/platform/` | `core/ic_core.py` | 1 |
| `ml/（其余模块）` | `backtesting/（其余模块）` | 1 |
| `ml/（其余模块）` | `signals/quant_lab/` | 1 |
| `ml/trainer.py` | `evaluation/statistics/` | 1 |
| `ml/trainer.py` | `ml/contracts.py` | 1 |
| `schemas/` | `schemas/base.py` | 1 |
| `scoring/（其余模块）` | `core/store/` | 1 |
| `scoring/（其余模块）` | `indicators/kernels/` | 1 |
| `scoring/（其余模块）` | `factors/api/` | 1 |
| `signals/` | `signals/base.py` | 1 |
| `signals/` | `signals/decision_rules.py` | 1 |
| `signals/base.py` | `core/（其余模块）` | 1 |
| `signals/base.py` | `data/abstract_data_source.py` | 1 |
| `signals/（其余模块）` | `core/types.py` | 1 |
| `signals/（其余模块）` | `factors/api/` | 1 |
| `signals/decision_rules.py` | `signals/base.py` | 1 |
| `signals/decision_rules.py` | `data/news/` | 1 |
| `signals/（其余模块）` | `evaluation/statistics/` | 1 |
| `signals/（其余模块）` | `core/run_context.py` | 1 |
| `signals/（其余模块）` | `signals/` | 1 |
| `signals/（其余模块）` | `factors/base.py` | 1 |
| `signals/（其余模块）` | `data/event_live.py` | 1 |
| `signals/（其余模块）` | `core/（其余模块）` | 1 |
| `signals/（其余模块）` | `factors/（其余模块）` | 1 |
| `strategies/` | `strategies/comparison.py` | 1 |
| `strategies/` | `strategies/compiler.py` | 1 |
| `strategies/` | `strategies/config.py` | 1 |
| `strategies/` | `strategies/registry.py` | 1 |
| `strategies/` | `strategies/base.py` | 1 |
| `strategies/` | `strategies/protocol.py` | 1 |
| `strategies/（其余模块）` | `strategies/protocol.py` | 1 |
| `strategies/（其余模块）` | `strategies/composite/` | 1 |
| `strategies/comparison.py` | `strategies/compiler.py` | 1 |
| `strategies/comparison.py` | `strategies/config.py` | 1 |
| `strategies/comparison.py` | `strategies/registry.py` | 1 |
| `strategies/comparison.py` | `strategies/（其余模块）` | 1 |
| `strategies/comparison.py` | `core/types.py` | 1 |
| `strategies/comparison.py` | `strategies/_runtime/` | 1 |
| `strategies/comparison.py` | `core/component.py` | 1 |
| `strategies/comparison.py` | `evaluation/statistics/` | 1 |
| `strategies/comparison.py` | `backtesting/strategy_runner.py` | 1 |
| `strategies/comparison.py` | `backtesting/cost_model.py` | 1 |
| `strategies/compiler.py` | `strategies/config.py` | 1 |
| `strategies/compiler.py` | `strategies/registry.py` | 1 |
| `strategies/compiler.py` | `strategies/base.py` | 1 |
| `strategies/compiler.py` | `strategies/protocol.py` | 1 |
| `strategies/composite/` | `core/component.py` | 1 |
| `strategies/composite/` | `factors/cross_section_ops.py` | 1 |
| `strategies/composite/` | `strategies/registry.py` | 1 |
| `strategies/config.py` | `core/config.py` | 1 |
| `strategies/（其余模块）` | `api/` | 1 |
| `strategies/（其余模块）` | `signals/（其余模块）` | 1 |
| `strategies/etf_timing_gated.py` | `strategies/registry.py` | 1 |
| `strategies/etf_timing_gated.py` | `strategies/base.py` | 1 |
| `strategies/（其余模块）` | `timing_engine/（其余模块）` | 1 |
| `strategies/legacy/` | `strategies/config.py` | 1 |
| `strategies/legacy/` | `core/` | 1 |
| `strategies/legacy/` | `strategies/registry.py` | 1 |
| `strategies/legacy/` | `core/factor_cache.py` | 1 |
| `strategies/legacy/` | `signals/（其余模块）` | 1 |
| `strategies/regime/` | `strategies/config.py` | 1 |
| `strategies/regime/` | `backtesting/` | 1 |
| `strategies/registry.py` | `strategies/regime/` | 1 |
| `strategies/registry.py` | `strategies/legacy/` | 1 |
| `strategies/registry.py` | `strategies/compiler.py` | 1 |
| `strategies/registry.py` | `strategies/config.py` | 1 |
| `strategies/registry.py` | `strategies/composite/` | 1 |
| `strategies/registry.py` | `strategies/base.py` | 1 |
| `strategies/registry.py` | `signals/quant_lab/` | 1 |
| `strategies/registry.py` | `strategies/risk/` | 1 |
| `strategies/risk/` | `backtesting/walk_forward.py` | 1 |
| `strategies/（其余模块）` | `backtesting/factor_strategy.py` | 1 |
| `strategies/（其余模块）` | `core/types.py` | 1 |
| `timing_engine/` | `timing_engine/output.py` | 1 |
| `timing_engine/` | `timing_engine/replay_verifier.py` | 1 |
| `timing_engine/` | `core/types.py` | 1 |
| `timing_engine/` | `timing_engine/engine.py` | 1 |
| `timing_engine/` | `timing_engine/config.py` | 1 |
| `timing_engine/` | `timing_engine/voting.py` | 1 |
| `timing_engine/` | `timing_engine/runner.py` | 1 |
| `timing_engine/` | `timing_engine/orchestrator.py` | 1 |
| `timing_engine/（其余模块）` | `timing_engine/cli.py` | 1 |
| `timing_engine/calibrate_pipeline.py` | `data/abstract_data_source.py` | 1 |
| `timing_engine/calibrate_pipeline.py` | `timing_engine/config.py` | 1 |
| `timing_engine/calibrate_pipeline.py` | `core/utils.py` | 1 |
| `timing_engine/calibrate_pipeline.py` | `timing_engine/engine.py` | 1 |
| `timing_engine/cli.py` | `data/abstract_data_source.py` | 1 |
| `timing_engine/cli.py` | `timing_engine/runner.py` | 1 |
| `timing_engine/cli.py` | `timing_engine/config.py` | 1 |
| `timing_engine/cli.py` | `timing_engine/output.py` | 1 |
| `timing_engine/cli.py` | `timing_engine/replay_verifier.py` | 1 |
| `timing_engine/cli.py` | `core/utils.py` | 1 |
| `timing_engine/cli.py` | `timing_engine/engine.py` | 1 |
| `timing_engine/cli.py` | `data/router.py` | 1 |
| `timing_engine/config.py` | `core/types.py` | 1 |
| `timing_engine/demo.py` | `data/abstract_data_source.py` | 1 |
| `timing_engine/demo.py` | `timing_engine/config.py` | 1 |
| `timing_engine/demo.py` | `timing_engine/replay_verifier.py` | 1 |
| `timing_engine/demo.py` | `data/` | 1 |
| `timing_engine/demo.py` | `core/types.py` | 1 |
| `timing_engine/demo.py` | `timing_engine/calibrate_pipeline.py` | 1 |
| `timing_engine/engine.py` | `timing_engine/config.py` | 1 |
| `timing_engine/engine.py` | `timing_engine/orchestrator.py` | 1 |
| `timing_engine/engine.py` | `core/（其余模块）` | 1 |
| `timing_engine/engine.py` | `core/types.py` | 1 |
| `timing_engine/engine.py` | `timing_engine/voting.py` | 1 |
| `timing_engine/examples/` | `timing_engine/output.py` | 1 |
| `timing_engine/examples/` | `core/types.py` | 1 |
| `timing_engine/examples/` | `timing_engine/` | 1 |
| `timing_engine/examples/` | `timing_engine/voting.py` | 1 |
| `timing_engine/orchestrator.py` | `signals/` | 1 |
| `timing_engine/orchestrator.py` | `core/types.py` | 1 |
| `timing_engine/（其余模块）` | `timing_engine/` | 1 |
| `timing_engine/output.py` | `timing_engine/engine.py` | 1 |
| `timing_engine/output.py` | `timing_engine/（其余模块）` | 1 |
| `timing_engine/output.py` | `attribution/（其余模块）` | 1 |
| `timing_engine/（其余模块）` | `signals/base.py` | 1 |
| `timing_engine/（其余模块）` | `core/（其余模块）` | 1 |
| `timing_engine/replay_verifier.py` | `data/abstract_data_source.py` | 1 |
| `timing_engine/replay_verifier.py` | `timing_engine/config.py` | 1 |
| `timing_engine/replay_verifier.py` | `core/types.py` | 1 |
| `timing_engine/replay_verifier.py` | `timing_engine/engine.py` | 1 |
| `timing_engine/replay_verifier.py` | `data/router.py` | 1 |
| `timing_engine/runner.py` | `data/abstract_data_source.py` | 1 |
| `timing_engine/runner.py` | `timing_engine/config.py` | 1 |
| `timing_engine/runner.py` | `timing_engine/output.py` | 1 |
| `timing_engine/runner.py` | `core/types.py` | 1 |
| `timing_engine/runner.py` | `timing_engine/` | 1 |
| `timing_engine/runner.py` | `timing_engine/engine.py` | 1 |
| `timing_engine/tests/` | `timing_engine/engine.py` | 1 |
| `timing_engine/tests/` | `timing_engine/orchestrator.py` | 1 |
| `timing_engine/tests/` | `timing_engine/replay_verifier.py` | 1 |
| `timing_engine/voting.py` | `core/types.py` | 1 |
| `timing_engine/voting.py` | `timing_engine/config.py` | 1 |
| `timing_engine/voting.py` | `core/utils.py` | 1 |
| `visualization/` | `visualization/charts/` | 1 |
| `visualization/` | `visualization/theme.py` | 1 |
| `visualization/` | `visualization/core.py` | 1 |
| `visualization/core.py` | `visualization/theme.py` | 1 |
| `visualization/（其余模块）` | `evaluation/statistics/` | 1 |
| `visualization/（其余模块）` | `core/` | 1 |
| `visualization/（其余模块）` | `visualization/core.py` | 1 |
| `visualization/（其余模块）` | `visualization/theme.py` | 1 |
| `visualization/（其余模块）` | `visualization/charts/` | 1 |

</details>
