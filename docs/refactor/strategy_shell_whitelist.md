# Strategy Shell Whitelist

> Used by `tests/strategies/test_strategy_shell_rules.py::test_all_strategy_subclasses_are_accounted_for`
> to exempt files from the "every `class XxxStrategy(BaseStrategy)` must appear
> in the shim register" rule.
>
> Rule 7 (from improvement I6): all `BaseStrategy` subclasses must be either
> in `strategy_shell_shim_register.md` OR in this whitelist. No silent omission.

This whitelist is for files that are explicitly **not candidates** for
declarative shell-ification. Each entry has a clear reason. Adding to this
list is a deliberate decision documented in a PR.

## Framework formal adapters (永不壳化)

These wrap existing engine patterns and never migrate to declarative form.

- analysis_v2/strategies/adapters.py
- analysis_v2/strategies/base.py (BaseStrategy itself)
- analysis_v2/strategies/strategy_a.py (StrategyA_Base, subclass of BaseStrategy; framework template)
- analysis_v2/strategies/profiles.py (FactorProfile / ProfileManager — meta-types)

## Templates / scaffolds (工具类，非策略)

Step templates used by research scripts. Not real backtest strategies.

- analysis_v2/strategies/templates.py

## Composite / atomic engines (Strategy protocol, NOT BaseStrategy subclass)

These implement the lightweight `Strategy` Protocol, not `BaseStrategy`. They
do NOT fall under rule 7 (which only catches BaseStrategy subclasses) but
are listed here for documentation completeness.

- analysis_v2/strategies/composite/combined.py (CombinedStrategy)
- analysis_v2/strategies/regime/s1_regime_conditional.py
- analysis_v2/strategies/regime/s2_dynamic_weights.py
- analysis_v2/strategies/regime/s3_fscore_quality.py
- analysis_v2/strategies/regime/s4_low_vol_defensive.py
- analysis_v2/strategies/industry_rotation.py (IndustryRotationV1)
- analysis_v2/strategies/hybrid_rotation.py (HybridStrategy)
- analysis_v2/strategies/etf_rotation.py (Strategy-class ETFRotation_*, Strategy protocol)

## Production (declarative candidates, currently metadata-only)

`StrategyMeta` instances in `registry.py` and `production/weights.py` are
declarative metadata, not BaseStrategy subclasses. They are not subject to
rule 7 because they are not class definitions. They are listed here for
documentation purposes only.

- analysis_v2/strategies/production/__init__.py (PRODUCTION_STRATEGIES dict)
- analysis_v2/strategies/strategy_a_configs.py (STRATEGY_A_CONFIGS dict)
- analysis_v2/strategies/legacy/__init__.py (LEGACY_STRATEGIES dict)

## Mutual Exclusion with Register

A whitelist entry must NOT also appear in `strategy_shell_shim_register.md`
with status PENDING/IN_PROGRESS. The `test_whitelist_register_mutual_exclusion`
rule enforces this.

If you want to REJECT a strategy, add it to the register with status
`REJECTED` and document the reason in the `note` column. Do NOT whitelist
a real candidate.
