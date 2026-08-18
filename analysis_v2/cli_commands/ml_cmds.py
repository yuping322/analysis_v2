"""CLI for the causal ML factor mainline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis_v2.factor_batch.publisher import publish_ml_score
from analysis_v2.ml import MLInference, MLService, ModelRegistry, TrainingSpec
from analysis_v2.ml.promotion import PromotionSpec, validate_promotion


def _load_spec(path: str) -> TrainingSpec:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return TrainingSpec.model_validate(payload)


def _cmd_train(args: argparse.Namespace) -> int:
    from analysis_v2.core.run_context import get_run_context

    ctx = get_run_context()
    result = MLService().train(_load_spec(args.config), run_id=ctx.run_id)
    payload = result.model_dump(mode="json")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    panel = MLInference().predict(
        args.name,
        version=args.version,
        start=args.start,
        end=args.end,
        as_of=args.as_of,
    )
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(args.output)
    published = None
    if args.publish:
        published = str(publish_ml_score(panel, args.name, args.version))
    print(
        json.dumps(
            {
                "dates": len(panel),
                "symbols": len(panel.columns),
                "published": published,
            },
            indent=2,
        )
    )
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    registry = ModelRegistry()
    entry = registry.get_entry(args.name, args.version)
    validate_promotion(
        entry.metrics,
        PromotionSpec(min_oof_dates=args.min_oof_dates),
    )
    registry.promote(args.name, args.version)
    print(
        json.dumps({"name": args.name, "version": args.version, "status": "champion"})
    )
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    entries = ModelRegistry().list_models(args.name)
    print(
        json.dumps(
            [entry.__dict__ for entry in entries],
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    registry = ModelRegistry()
    entry = registry.get_entry(args.name, args.version)
    print(json.dumps(entry.__dict__, indent=2, ensure_ascii=False, default=str))
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("ml", help="因果 ML 因子训练、推理与模型注册")
    actions = parser.add_subparsers(dest="ml_action", required=True)

    train = actions.add_parser("train", help="按 JSON 配置训练并生成 OOF")
    train.add_argument("--config", required=True)
    train.set_defaults(handler=_cmd_train)

    predict = actions.add_parser("predict", help="使用已注册模型生成预测因子")
    predict.add_argument("--name", required=True)
    predict.add_argument("--version", default="champion")
    predict.add_argument("--start", default="1900-01-01")
    predict.add_argument("--end", default="2100-01-01")
    predict.add_argument("--as-of", default=None)
    predict.add_argument("--output", default=None)
    predict.add_argument(
        "--publish",
        action="store_true",
        help="将 score 写入 data_cache/ml_data/predictions/<name>/<version>/",
    )
    predict.set_defaults(handler=_cmd_predict)

    promote = actions.add_parser("promote", help="将 candidate 指定为 champion")
    promote.add_argument("--name", required=True)
    promote.add_argument("--version", required=True)
    promote.add_argument("--min-oof-dates", type=int, default=252)
    promote.set_defaults(handler=_cmd_promote)

    listing = actions.add_parser("list", help="列出模型版本")
    listing.add_argument("--name", default=None)
    listing.set_defaults(handler=_cmd_list)

    inspect = actions.add_parser("inspect", help="查看模型 manifest")
    inspect.add_argument("--name", required=True)
    inspect.add_argument("--version", required=True)
    inspect.set_defaults(handler=_cmd_inspect)
