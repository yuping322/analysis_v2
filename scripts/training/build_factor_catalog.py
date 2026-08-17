"""从 factors/*.py 反射抽取因子 metadata → train_v0/factors.jsonl

提取策略：遍历 analysis_v2.factors 下所有 .py 模块，
查找 FactorBase 的子类，抽 name/doc/module 为结构化记录。

输出: train_v0/factors.jsonl (433+ records)
Schema: {id, name, module, doc}
"""

from __future__ import annotations

import importlib
import inspect
import json
import pkgutil
from pathlib import Path

import analysis_v2.factors as factors_pkg
from analysis_v2.factors.base import FactorBase

# 不包含因子业务语义的模块（工具/第三方/子包）
SKIP_MODULES = {
    "expression",
    "qlib",
    "api",
    "commercial",
    "external",
    "_vectorize",
    "_panel_ctx",
    "task_plan",
    "run_validation",
    "pipeline",
    "factory",
    "panel_base",
    "preprocess",
    "processors",
    "context",
    "factor_doc_tool",
    "champion_factors",
    "ai_gen_factors",
    "guosheng",
    "gs_quant_factors",
    "compound",
    "cross_sectional",
    "commercial_bridge",
    "northbound",
    "pca_factors",
    "portfolio_composite",
    "portfolio_dividend",
    "portfolio_industry_momentum",
    "portfolio_info_asymmetry",
    "portfolio_theme",
    "macro_base",
    "intraday_utils",
    "news_sentiment_factor",
    "sector_news_factors",
    "base",
    "custom",
    "analyst",
}


def extract_all(output_path: str = "train_v0/factors.jsonl") -> int:
    """Extract factor metadata from factors/*.py into JSONL."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    seen: set[str] = set()
    records: list[dict] = []

    for mod_info in pkgutil.walk_packages(
        factors_pkg.__path__,  # pyright: ignore[arg-type]
        prefix="analysis_v2.factors.",
    ):
        if mod_info.ispkg:
            continue
        if any(s in mod_info.name for s in SKIP_MODULES):
            continue

        try:
            mod = importlib.import_module(mod_info.name)
        except Exception:
            continue

        for obj_name, obj in inspect.getmembers(mod):
            if obj_name.startswith("_") or obj_name in seen:
                continue
            if not inspect.isclass(obj):
                continue
            try:
                if not (issubclass(obj, FactorBase) and obj is not FactorBase):
                    continue
            except TypeError:
                continue

            fname = (
                getattr(obj, "name", None)
                or getattr(obj, "factor_name", None)
                or obj_name
            )
            doc = inspect.getdoc(obj)
            records.append(
                {
                    "id": f"factor_{obj_name}",
                    "name": fname if isinstance(fname, str) else obj_name,
                    "module": mod_info.name,
                    "doc": doc[:300] if doc else None,
                }
            )
            seen.add(obj_name)

    with open(output, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)

    print(f"Wrote {len(records)} records to {output}")
    return len(records)


if __name__ == "__main__":
    extract_all()
