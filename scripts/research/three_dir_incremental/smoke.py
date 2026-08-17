import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent))


from scripts.research.factor_discovery.eval_lib import (
    CACHE,
    DEFAULT_END,
    DEFAULT_START,
    build_industry_panel,
    build_returns_panel,
    build_universe_mask,
    load_factor_panel,
    walk_forward_oos,
)

print("Loading OHLCV ...", flush=True)
mkt = CACHE.load_market_panel(DEFAULT_START, DEFAULT_END, columns=["close"])
close = mkt["close"]
print(f"  close shape: {close.shape}", flush=True)

ret = build_returns_panel(close, horizons=(1, 5, 20))

print("Industry ...", flush=True)
ind_meta = CACHE.load_meta_panel("industry")
syms = close.columns.tolist()
dates = close.index
ind_panel = build_industry_panel(ind_meta, dates, syms)
print(f"  industry shape: {ind_panel.shape}  dtype: {ind_panel.iloc[0, 0]}", flush=True)

print("Loading downside_risk ...", flush=True)
dr = load_factor_panel("downside_risk")
mask = build_universe_mask(close, dr)

print("Eval h1 with industry ...", flush=True)
panel_masked = dr.where(mask)
ret_aligned = ret["fwd_1d"].reindex(index=dr.index, columns=dr.columns)
sec_panel = ind_panel.reindex(index=dr.index, columns=dr.columns).fillna("__other__")
print(f"  factor shape: {panel_masked.shape} sec shape: {sec_panel.shape}", flush=True)
print(
    f"  factor nans: {panel_masked.isna().sum().sum()} ret nans: {ret_aligned.isna().sum().sum()}",
    flush=True,
)

try:
    from analysis_v2.evaluation.statistics.facade import FactorEval

    EVAL = FactorEval()
    ic_neut = EVAL.neutralized_ic(
        panel_masked, ret_aligned, sec_panel, method="rank", signal_delay=1
    )
    print(
        f"  ic_neut shape: {ic_neut.shape} n_valid: {ic_neut.notna().sum()}", flush=True
    )
    print(f"  ic_neut first 5:\n{ic_neut.head().to_string()}", flush=True)
    print(f"  ic_neut mean: {ic_neut.mean():.4f}", flush=True)
except Exception as e:
    import traceback

    print(f"  ERR: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()

print("Group returns ...", flush=True)
try:
    grp = EVAL.group_returns(panel_masked, ret_aligned, n_groups=5, signal_delay=1)
    print(f"  grp shape: {grp.shape}", flush=True)
    print(f"  grp cols: {list(grp.columns)}", flush=True)
    print(f"  grp mean by col:\n{grp.mean().to_string()}", flush=True)
except Exception as e:
    print(f"  ERR: {type(e).__name__}: {e}", flush=True)

print("Walk-forward with shorter windows ...", flush=True)
wf = walk_forward_oos(
    "downside_risk",
    dr,
    ret["fwd_5d"],
    n_splits=3,
    train_days=180,
    test_days=80,
    embargo_days=10,
)
print(f"  full: {wf}", flush=True)
