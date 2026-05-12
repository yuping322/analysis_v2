#!/usr/bin/env python3
"""增强版周级因子遗传算法挖掘

- 扩展操作符: RSI, MACD, ATR, CCI, 布林带位置, 偏度, 峰度, 变化率等
- 扩展窗口选项: [2, 3, 5, 10, 20, 30, 60, 120]
- 扩展种群: 150, 扩展代数: 50
- 支持多目标筛选

用法:
    python3 scripts/mining_from_ml_factors.py --start 2020-01-01 --end 2025-12-31
"""

from __future__ import annotations

import argparse
import logging
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.ic_core import cross_sectional_ic

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

ML_FACTORS_DIR = CACHE_DIR / "ml_data" / "factors_weekly"

# ── 扩展操作符配置 ──────────────────────────────────────────────────────────

WINDOW_OPTIONS = [2, 3, 5, 10, 20, 30, 60, 120]
UNARY_OPS = [
    "log", "sqrt", "abs", "rank", "zscore",
    "sign", "neg", "inv",
]
ROLLING_OPS = [
    "sma", "ema", "std",
    "rsi", "macd", "atr",
    "cci", "willr", "momentum",
    "roc", "skew", "kurt",
    "min", "max",
    "delta", "ts_rank",
    "ts_argmax", "ts_argmin",
    "boll_pos", "obv",
]
BINARY_OPS = ["+", "-", "*", "/", "^"]
COMPOSITE_WEIGHTS = {
    "ic_ir": 0.35,
    "ic_mean": 0.30,
    "ic_pos_ratio": 0.20,
    "complexity": 0.15,
}
IC_ROLLING_WINDOW = 20
MAX_NODES_PENALTY = 80


# ── 安全函数 ────────────────────────────────────────────────────────────────


def _safe_log(x: pd.Series) -> pd.Series:
    return np.log(x.abs().clip(lower=1e-12))


def _safe_sqrt(x: pd.Series) -> pd.Series:
    return np.sqrt(x.clip(lower=0))


def _safe_rank(x: pd.Series) -> pd.Series:
    if x.notna().sum() < 2:
        return pd.Series(np.nan, index=x.index)
    return x.rank(pct=True)


def _safe_zscore(x: pd.Series) -> pd.Series:
    valid = x.notna().sum()
    if valid < 2:
        return pd.Series(np.nan, index=x.index)
    return (x - x.mean()) / (x.std() + 1e-12)


def _safe_sign(x: pd.Series) -> pd.Series:
    return np.sign(x)


def _safe_neg(x: pd.Series) -> pd.Series:
    return -x


def _safe_inv(x: pd.Series) -> pd.Series:
    return 1.0 / x.clip(lower=1e-12)


def _safe_sma(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).mean()


def _safe_ema(x: pd.Series, w: int) -> pd.Series:
    return x.ewm(span=w, min_periods=max(1, w // 2), ignore_na=True).mean()


def _safe_std(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).std()


def _safe_rsi(x: pd.Series, w: int) -> pd.Series:
    delta = x.diff()
    gain = delta.clip(lower=0).rolling(w, min_periods=max(1, w // 2)).mean()
    loss = (-delta.clip(upper=0)).rolling(w, min_periods=max(1, w // 2)).mean()
    rs = gain / (loss + 1e-12)
    return 100 - 100 / (1 + rs)


def _safe_macd(x: pd.Series, w: int) -> pd.Series:
    ema_fast = x.ewm(span=w // 2, min_periods=1, ignore_na=True).mean()
    ema_slow = x.ewm(span=w, min_periods=1, ignore_na=True).mean()
    return ema_fast - ema_slow


def _safe_atr(high: pd.Series, low: pd.Series, close: pd.Series, w: int) -> pd.Series:
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(w, min_periods=max(1, w // 2)).mean()


def _safe_cci(x: pd.Series, w: int) -> pd.Series:
    tp = x
    sma = tp.rolling(w, min_periods=max(1, w // 2)).mean()
    mad = (tp - sma).abs().rolling(w, min_periods=max(1, w // 2)).mean()
    return (tp - sma) / (mad * 1.4826 + 1e-12)


def _safe_willr(high: pd.Series, low: pd.Series, close: pd.Series, w: int) -> pd.Series:
    hh = high.rolling(w, min_periods=max(1, w // 2)).max()
    ll = low.rolling(w, min_periods=max(1, w // 2)).min()
    return -100 * (hh - close) / (hh - ll + 1e-12)


def _safe_momentum(x: pd.Series, w: int) -> pd.Series:
    return x - x.shift(w)


def _safe_roc(x: pd.Series, w: int) -> pd.Series:
    return x.pct_change(w)


def _safe_skew(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).skew()


def _safe_kurt(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).kurt()


def _safe_min(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).min()


def _safe_max(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).max()


def _safe_delta(x: pd.Series, w: int) -> pd.Series:
    return x.diff(w)


def _safe_ts_rank(x: pd.Series, w: int) -> pd.Series:
    def _rank(s: pd.Series) -> float:
        if s.notna().sum() < 2:
            return np.nan
        return s.rank(pct=True).iloc[-1]
    return x.rolling(w, min_periods=max(1, w // 2)).apply(_rank, raw=True)


def _safe_ts_argmax(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).apply(
        lambda s: s.argmax() if s.notna().any() else np.nan, raw=True
    )


def _safe_ts_argmin(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=max(1, w // 2)).apply(
        lambda s: s.argmin() if s.notna().any() else np.nan, raw=True
    )


def _safe_boll_pos(x: pd.Series, w: int) -> pd.Series:
    mid = x.rolling(w, min_periods=max(1, w // 2)).mean()
    std = x.rolling(w, min_periods=max(1, w // 2)).std()
    upper = mid + 2 * std
    lower = mid - 2 * std
    return (x - lower) / (upper - lower + 1e-12)


def _safe_obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    direction = np.sign(close.diff().fillna(0))
    return (direction * volume.fillna(0)).cumsum()


def _safe_pow(x: pd.Series, y: pd.Series) -> pd.Series:
    return x.pow(y.clip(-10, 10))


def count_nodes(expr: str) -> int:
    tokens = re.findall(r"[a-zA-Z_]\w*|[-+*/^()%]|\d+\.?\d*", expr)
    return len(tokens)


def expr_depth(expr: str) -> int:
    max_depth = current = 0
    for ch in expr:
        if ch == "(":
            current += 1
            max_depth = max(max_depth, current)
        elif ch == ")":
            current -= 1
    return max_depth


# ── 数据加载 ────────────────────────────────────────────────────────────────


def load_weekly_factors(start_date: str, end_date: str) -> pd.DataFrame:
    files = sorted(ML_FACTORS_DIR.glob("factors_*.csv"))
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)]
            if len(df) > 0:
                frames.append(df)
        except Exception:
            pass
    if not frames:
        raise FileNotFoundError(f"No data in {start_date} to {end_date}")
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.rename(columns={"stock_id": "instrument"})
    panel = panel.sort_values(["date", "instrument"]).reset_index(drop=True)
    logger.info("Loaded: %d rows, %d dates, %d instruments",
                len(panel), panel["date"].nunique(), panel["instrument"].nunique())
    return panel


def build_ml_factor_panel(panel: pd.DataFrame) -> pd.DataFrame:
    exclude = {
        "instrument", "stock_name", "date", "pchg",
    }
    factor_cols = [c for c in panel.columns if c not in exclude]
    coverage = panel[factor_cols].notna().mean()
    valid = coverage[coverage >= 0.5].index.tolist()
    logger.info("Valid factors (coverage>=50%%): %d", len(valid))

    cols = ["date", "instrument", "pchg"] + valid
    df = panel[[c for c in cols if c in panel.columns]].copy()
    df = df.rename(columns={"pchg": "returns"})
    df = df.set_index(["date", "instrument"]).sort_index()

    # 全局去极值 + 标准化
    for col in valid:
        if col in df.columns:
            s = df[col]
            med_val = s.median()
            mad_val = (s - med_val).abs().median()
            if mad_val > 1e-12:
                df[col] = s.clip(med_val - 3 * mad_val * 1.4826,
                                 med_val + 3 * mad_val * 1.4826)
            m, std = df[col].mean(), df[col].std()
            if std > 1e-12:
                df[col] = (df[col] - m) / std
    return df


# ── 增强版 GA ──────────────────────────────────────────────────────────────


SAFE_FUNCTIONS = {
    "log": _safe_log, "sqrt": _safe_sqrt, "abs": np.abs,
    "rank": _safe_rank, "zscore": _safe_zscore,
    "sign": _safe_sign, "neg": _safe_neg, "inv": _safe_inv,
    "sma": _safe_sma, "ema": _safe_ema, "std": _safe_std,
    "rsi": _safe_rsi, "macd": _safe_macd, "atr": _safe_atr,
    "cci": _safe_cci, "willr": _safe_willr, "momentum": _safe_momentum,
    "roc": _safe_roc, "skew": _safe_skew, "kurt": _safe_kurt,
    "min": _safe_min, "max": _safe_max,
    "delta": _safe_delta, "ts_rank": _safe_ts_rank,
    "ts_argmax": _safe_ts_argmax, "ts_argmin": _safe_ts_argmin,
    "boll_pos": _safe_boll_pos, "obv": _safe_obv,
}


class EnhancedGeneticMiner:
    def __init__(
        self,
        base_factors: list[str],
        data: pd.DataFrame,
        return_column: str = "returns",
        population_size: int = 150,
        n_generations: int = 50,
        cx_prob: float = 0.7,
        mut_prob: float = 0.3,
        max_depth: int = 5,
        early_stop_patience: int = 8,
        elite_size: int = 5,
    ):
        self.base_factors = base_factors
        self.data = data
        self.return_column = return_column
        self.population_size = population_size
        self.n_generations = n_generations
        self.cx_prob = cx_prob
        self.mut_prob = mut_prob
        self.max_depth = max_depth
        self.early_stop_patience = early_stop_patience
        self.elite_size = elite_size

        self.return_values = (
            data[return_column] if return_column in data.columns else None
        )
        self._returns_panel = None
        if self.return_values is not None:
            try:
                self._returns_panel = self.return_values.unstack()
            except Exception:
                pass

        from deap import base, creator as deap_creator, tools
        self._creator = deap_creator
        self._base = base
        self._tools = tools
        self._setup_deap()
        self._population = None

    def _setup_deap(self):
        if hasattr(self._creator, "FitnessMax"):
            del self._creator.FitnessMax
        if hasattr(self._creator, "Individual"):
            del self._creator.Individual
        self._creator.create("FitnessMax", self._base.Fitness, weights=(1.0,))
        self._creator.create("Individual", list, fitness=self._creator.FitnessMax)

        toolbox = self._base.Toolbox()
        toolbox.register("individual", self._random_individual)
        toolbox.register("population", self._tools.initRepeat, list, toolbox.individual)
        toolbox.register("mate", self._crossover)
        toolbox.register("mutate", self._mutate, indpb=0.3)
        toolbox.register("select", self._tools.selTournament, tournsize=3)
        toolbox.register("evaluate", self._evaluate_fitness)
        self.toolbox = toolbox

    def _random_individual(self):
        if not self.base_factors:
            return self._creator.Individual(["close"])

        var_names = self.base_factors.copy()
        choices = ["single", "unary", "rolling", "binary"]
        weights = [0.20, 0.35, 0.30, 0.15]
        expr_type = random.choices(choices, weights=weights)[0]

        if expr_type == "single":
            return self._creator.Individual([random.choice(var_names)])

        if expr_type == "unary":
            var = random.choice(var_names)
            op = random.choice(UNARY_OPS)
            return self._creator.Individual([f"{op}({var})"])

        if expr_type == "rolling":
            var = random.choice(var_names)
            op = random.choice(ROLLING_OPS)
            w = random.choice(WINDOW_OPTIONS)
            if op in ("atr", "willr"):
                # 强制使用 price 列作为 high/low/close
                return self._creator.Individual([f"{op}(high,low,close,{w})"])
            return self._creator.Individual([f"{op}({var},{w})"])

        if expr_type == "rolling2":
            var1 = random.choice(var_names)
            var2 = random.choice(var_names)
            op = random.choice(ROLLING_OPS)
            w = random.choice(WINDOW_OPTIONS)
            return self._creator.Individual([f"{op}({var1},{var2},{w})"])

        # binary
        var1 = random.choice(var_names)
        var2 = random.choice(var_names)
        op = random.choice(BINARY_OPS)
        return self._creator.Individual([f"({var1} {op} {var2})"])

    def _compute_expr(self, expr: str, data: pd.DataFrame | None = None) -> pd.Series | None:
        data = data if data is not None else self.data
        safe_dict = {"np": np, "pd": pd, "inf": np.inf}
        for col in data.columns:
            safe_dict[col] = data[col]
        safe_dict.update(SAFE_FUNCTIONS)
        try:
            result = eval(expr, {"__builtins__": {}}, safe_dict)
            if isinstance(result, pd.Series):
                return result.replace([np.inf, -np.inf], np.nan)
            if isinstance(result, (int, float, np.number)):
                return pd.Series(float(result), index=data.index)
            return None
        except Exception:
            return None

    def _evaluate_fitness(self, individual):
        expr = individual[0]
        try:
            factor_values = self._compute_expr(expr, data=self.data)
            if factor_values is None:
                return (0.0,)
            valid_count = factor_values.notna().sum()
            if valid_count < 50:
                return (0.0,)

            n_nodes = count_nodes(expr)
            depth = expr_depth(expr)
            complexity_penalty = min(1.0, n_nodes / MAX_NODES_PENALTY)
            if depth > self.max_depth:
                complexity_penalty = min(1.0, complexity_penalty + 0.2 * (depth - self.max_depth))

            if self._returns_panel is not None:
                fv = factor_values
                if fv.index.duplicated().any():
                    fv = fv[~fv.index.duplicated(keep="last")]
                factor_panel = fv.unstack()
                returns_panel = self._returns_panel
                ic_series = cross_sectional_ic(factor_panel, returns_panel)
            else:
                return (0.0,)

            valid = ic_series.dropna()
            if len(valid) < 10:
                return (0.0,)

            ic_mean_val = float(valid.mean())
            ic_ir_val = float(valid.mean() / (valid.std() + 1e-8))
            ic_pos_ratio = float((valid > 0).mean())

            individual.ic_mean = ic_mean_val
            individual.ic_ir = ic_ir_val
            individual.ic_pos_ratio = ic_pos_ratio
            individual.complexity = n_nodes

            score = (
                COMPOSITE_WEIGHTS["ic_ir"] * abs(ic_ir_val)
                + COMPOSITE_WEIGHTS["ic_mean"] * abs(ic_mean_val)
                + COMPOSITE_WEIGHTS["ic_pos_ratio"] * ic_pos_ratio
                + COMPOSITE_WEIGHTS["complexity"] * (1.0 - complexity_penalty)
            )
            return (max(score, -1e-6),)
        except Exception:
            return (0.0,)

    def _extract_swap_candidates(self, expr: str) -> list[str]:
        parts = set()
        for v in self.base_factors:
            if v in expr:
                parts.add(v)
        for func in UNARY_OPS + ROLLING_OPS:
            pattern = re.escape(func) + r"\("
            for m in re.finditer(pattern, expr):
                depth, start, i = 0, m.start(), m.end()
                while i < len(expr) and depth >= 0:
                    if expr[i] == "(": depth += 1
                    elif expr[i] == ")": depth -= 1
                    i += 1
                if depth == 0:
                    parts.add(expr[m.start():i])
        return list(parts)

    def _crossover(self, ind1, ind2):
        expr1, expr2 = ind1[0], ind2[0]
        parts1 = self._extract_swap_candidates(expr1)
        parts2 = self._extract_swap_candidates(expr2)
        if parts1 and parts2 and random.random() < self.cx_prob:
            p1, p2 = random.choice(parts1), random.choice(parts2)
            if len(p1) > 2 and len(p2) > 2:
                ind1[0] = expr1.replace(p1, p2, 1)
                ind2[0] = expr2.replace(p2, p1, 1)
        return ind1, ind2

    def _mutate(self, individual, indpb):
        expr = individual[0]
        if random.random() < indpb:
            var_names = self.base_factors
            mutation_type = random.choice(["change_op", "change_window", "change_var", "change_ unary", "full_regen"])
            try:
                if mutation_type == "change_op" and "(" in expr:
                    for op in UNARY_OPS + ROLLING_OPS:
                        if op + "(" in expr:
                            new_op = random.choice(UNARY_OPS + ROLLING_OPS)
                            individual[0] = expr.replace(op, new_op, 1)
                            return individual
                elif mutation_type == "change_window":
                    # 找到窗口参数 (数字在括号后面)
                    match = re.search(r'(\w+)\((\w+)(,\d+)?,((\d+))\)', expr)
                    if match:
                        w_old = match.group(4)
                        new_w = str(random.choice([w for w in WINDOW_OPTIONS if w != int(w_old)]))
                        individual[0] = expr.replace(f",{w_old})", f",{new_w})", 1)
                        return individual
                elif mutation_type == "change_var" and var_names:
                    for v in var_names:
                        if v in expr and v != var_names[0]:
                            new_v = random.choice([x for x in var_names if x != v])
                            individual[0] = expr.replace(v, new_v, 1)
                            return individual
                elif mutation_type == "change_unary":
                    for op in UNARY_OPS:
                        if op + "(" in expr:
                            new_op = random.choice(UNARY_OPS)
                            individual[0] = expr.replace(op, new_op, 1)
                            return individual
                else:
                    new_ind = self._random_individual()
                    individual[0] = new_ind[0]
            except Exception:
                pass
        return individual

    def run(self):
        from deap import tools
        random.seed(42)
        np.random.seed(42)
        pop = self.toolbox.population(n=self.population_size)
        fitnesses = list(map(self.toolbox.evaluate, pop))
        for ind, fit in zip(pop, fitnesses):
            ind.fitness.values = fit

        halloffame = tools.HallOfFame(self.elite_size)
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean)
        stats.register("max", np.max)
        logbook = tools.Logbook()
        logbook.header = "gen", "nevals", "max", "avg"

        stagnation, best_ever = 0, 0

        for gen in range(self.n_generations):
            offspring = self.toolbox.select(pop, len(pop))
            offspring = [self.toolbox.clone(ind) for ind in offspring]

            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < self.cx_prob:
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            for mutant in offspring:
                if random.random() < self.mut_prob:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values

            invalid = [ind for ind in offspring if not ind.fitness.values]
            fresh = list(map(self.toolbox.evaluate, invalid))
            for ind, fit in zip(invalid, fresh):
                ind.fitness.values = fit

            # Elitism
            pop = tools.selBest(pop + offspring, self.population_size)

            halloffame.update(pop)
            record = stats.compile(pop)
            logbook.record(gen=gen, nevals=len(invalid), **record)
            max_fit = float(record["max"])
            logger.info("  Gen %d: max=%.4f avg=%.4f", gen, record["max"], record["avg"])

            if max_fit > best_ever + 1e-6:
                best_ever = max_fit
                stagnation = 0
            else:
                stagnation += 1
                if stagnation >= self.early_stop_patience:
                    logger.info("  Early stop at gen %d", gen)
                    break

        # Build best_factors
        best_factors = []
        for i, ind in enumerate(halloffame):
            entry = {
                "rank": i + 1,
                "expression": ind[0],
                "fitness": float(ind.fitness.values[0]),
                "ic_mean": float(ind.ic_mean) if hasattr(ind, "ic_mean") else 0,
                "ic_ir": float(ind.ic_ir) if hasattr(ind, "ic_ir") else 0,
                "ic_positive_ratio": float(ind.ic_pos_ratio) if hasattr(ind, "ic_pos_ratio") else 0,
                "complexity": int(ind.complexity) if hasattr(ind, "complexity") else 0,
            }
            best_factors.append(entry)

        return {"best_factors": best_factors, "logbook": logbook}


def save_results(factors: list[dict], output_dir: str, elapsed: float):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(factors)
    csv_path = output_path / "mined_factors.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved: %s", csv_path)

    expr_path = output_path / "factor_expressions.txt"
    with open(expr_path, "w") as f:
        for fac in factors:
            f.write(f"{fac['rank']}. {fac['expression']} "
                    f"(IC={fac['ic_mean']:.4f}, IR={fac['ic_ir']:.4f}, "
                    f"pos={fac['ic_positive_ratio']:.2f})\n")
    logger.info("Saved: %s", expr_path)

    print("\n" + "=" * 70)
    print("TOP 20 MINED FACTORS:")
    print("=" * 70)
    for fac in factors[:20]:
        print(f"  {fac['rank']:2d}. {fac['expression']}")
        print(f"       IC={fac['ic_mean']:+.4f}  IR={fac['ic_ir']:+.4f}  "
              f"pos={fac['ic_positive_ratio']:.2f}  complexity={fac['complexity']}")
    print("=" * 70)
    print(f"Elapsed: {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="增强版周级因子挖掘")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--population", type=int, default=150)
    parser.add_argument("--generations", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--min-ic", type=float, default=0.01)
    parser.add_argument("--output", default="data_cache/temp/mining_results_v4")
    args = parser.parse_args()
    t0 = time.time()

    logger.info("Loading data: %s to %s", args.start, args.end)
    panel_raw = load_weekly_factors(args.start, args.end)
    panel = build_ml_factor_panel(panel_raw)
    logger.info("Panel shape: %s", panel.shape)

    factor_cols = [c for c in panel.columns if c != "returns"]
    logger.info("Base factors: %d", len(factor_cols))

    miner = EnhancedGeneticMiner(
        base_factors=factor_cols,
        data=panel,
        return_column="returns",
        population_size=args.population,
        n_generations=args.generations,
        cx_prob=0.7,
        mut_prob=0.4,
        max_depth=6,
        early_stop_patience=10,
        elite_size=10,
    )

    logger.info("Starting GA: pop=%d gen=%d", args.population, args.generations)
    result = miner.run()

    best = [
        f for f in result["best_factors"]
        if abs(f.get("ic_mean", 0)) >= args.min_ic
    ]
    best = sorted(best, key=lambda x: abs(x.get("ic_mean", 0)), reverse=True)

    elapsed = time.time() - t0
    save_results(best[: args.top_k], args.output, elapsed)
    print(f"\nTotal: {elapsed:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
