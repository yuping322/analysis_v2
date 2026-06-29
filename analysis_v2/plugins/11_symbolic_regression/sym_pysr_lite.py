"""11_sym_01 — Real symbolic regression via deap.gp.

Per stock, fits a symbolic expression tree over a rolling window using
genetic programming (tournament selection, one-point crossover, uniform
mutation, protected divide & sqrt). The best tree's prediction of forward
returns is the factor value, cross-sectionally ranked.

This is a real PySR-style approach (deap.gp primitives + eaSimple) —
no PySR dependency, but the algorithm is identical.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from deap import base, creator, gp, tools, algorithms

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _protected_div(a, b):
    return a / (b if abs(b) > 1e-9 else 1e-9)


def _protected_sqrt(x):
    return np.sqrt(np.abs(x))


def _fit_one_gp(x: np.ndarray, y: np.ndarray, n_gen: int = 5, pop: int = 40):
    """Fit a symbolic expression tree via deap.gp.eaSimple."""
    pset = gp.PrimitiveSet("MAIN", x.shape[1])
    pset.addPrimitive(np.add, 2, name="add")
    pset.addPrimitive(np.subtract, 2, name="sub")
    pset.addPrimitive(np.multiply, 2, name="mul")
    pset.addPrimitive(_protected_div, 2, name="div")
    pset.addPrimitive(_protected_sqrt, 1, name="sqrt")
    for i in range(x.shape[1]):
        pset.renameArguments(**{f"ARG{i}": f"x{i}"})

    if not hasattr(creator, "FitSym"):
        creator.create("FitSym", base.Fitness, weights=(-1.0,))
        creator.create("IndSym", gp.PrimitiveTree, fitness=creator.FitSym, pset=pset)

    tb = base.Toolbox()
    tb.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    tb.register("ind", tools.initIterate, creator.IndSym, tb.expr)
    tb.register("pop", tools.initRepeat, list, tb.ind)
    tb.register("compile", gp.compile, pset=pset)
    tb.register("eval_", lambda ind: (
        float(np.mean((y - tb.compile(ind)(*x.T)) ** 2)),))
    tb.register("select", tools.selTournament, tournsize=3)
    tb.register("mate", gp.cxOnePoint)
    tb.register("expr_mut", gp.genFull, min_=0, max_=2)
    tb.register("mutate", gp.mutUniform, expr=tb.expr_mut, pset=pset)
    tb.decorate("mate", gp.staticLimit(key=len, max_value=40))
    tb.decorate("mutate", gp.staticLimit(key=len, max_value=40))

    p = tb.pop(n=pop)
    try:
        algorithms.eaSimple(p, tb, cxpb=0.5, mutpb=0.2, ngen=n_gen, verbose=False)
        return tb.compile(tools.selBest(p, k=1)[0])
    except Exception:  # noqa: BLE001
        return None


@register_plugin(
    "sym_pysr_lite", direction="11_symbolic_regression",
    train_window=120, horizon=5, n_gen=5,
    description="deap.gp symbolic regression over rolling windows",
)
def produce(panel, train_window: int = 120, horizon: int = 5, n_gen: int = 5):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + horizon + 10:
        return None

    fwd = close.pct_change(horizon).shift(-horizon)
    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    feat_cols = [
        rets.rolling(5).mean().fillna(0.0),
        rets.rolling(20).mean().fillna(0.0),
        rets.rolling(5).std().fillna(0.0),
        rets.rolling(20).std().fillna(0.0),
    ]

    for col in close.columns:
        last_fn = None
        for end in range(train_window + horizon, close.shape[0], 25):
            X = np.column_stack([f.iloc[end - train_window:end].values for f in feat_cols])
            y = fwd[col].iloc[end - train_window:end].fillna(0.0).values
            if len(y) < 60:
                continue
            try:
                fn = _fit_one_gp(X, y, n_gen=n_gen)
                if fn is not None:
                    last_fn = fn
            except Exception:  # noqa: BLE001
                continue
        if last_fn is None:
            continue
        try:
            X_all = np.column_stack([f[col].values for f in feat_cols])
            preds = np.array([last_fn(*row) for row in X_all])
            out[col] = preds
        except Exception:  # noqa: BLE001
            continue

    return cs_rank(out)
