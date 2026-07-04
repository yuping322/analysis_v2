"""StockDB 命令行入口。"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from stockdb._core import DEFAULT_DB_PATH, DEFAULT_HOST, DEFAULT_PORT
from stockdb.client import StockDBClient
from stockdb.server import run_server
from stockdb.storage import init
from stockdb.updater import Updater


def cmd_server(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO)
    run_server(host=args.host, port=args.port, db_path=args.db)
    return 0


def cmd_get(args: argparse.Namespace) -> int:
    db = init(args.db)
    value = db.get_one(args.table, args.k1, args.k2)
    print(json.dumps(value, ensure_ascii=False, default=str))
    return 0


def cmd_vals(args: argparse.Namespace) -> int:
    db = init(args.db)
    values = db.vals(args.table, args.k1, args.k2)
    print(json.dumps(values, ensure_ascii=False, default=str))
    return 0


def cmd_keys(args: argparse.Namespace) -> int:
    db = init(args.db)
    keys = db.keys(args.table, args.k1, args.k2)
    print(json.dumps(keys, ensure_ascii=False))
    return 0


def cmd_set(args: argparse.Namespace) -> int:
    db = init(args.db)
    k1 = args.k1.removeprefix("key:")
    k2 = args.k2.removeprefix("key:")
    key = f"{args.table}:{k1}:{k2}"
    value = json.loads(args.value)
    db.put(key, value)
    print("ok")
    return 0


def cmd_delete(args: argparse.Namespace) -> int:
    db = init(args.db)
    k1 = args.k1.removeprefix("key:")
    k2 = args.k2.removeprefix("key:")
    key = f"{args.table}:{k1}:{k2}"
    db.delete(key)
    print("ok")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO)
    updater = Updater(args.db)
    updater.update_codes()
    symbols = None
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]
    if args.minute and symbols:
        updater.update_minute(symbols, args.date)
    else:
        updater.update_all(symbols, args.start, args.end)
    return 0


def cmd_get_data(args: argparse.Namespace) -> int:
    client = StockDBClient(host=args.host, port=args.port)
    codes = [c.strip() for c in args.code.split(",")]
    result = client.get_data(
        codes[0] if len(codes) == 1 else codes,
        start=args.start,
        end=args.end,
        frequency=args.frequency,
        fields=args.fields,
        limit=args.limit,
        desc=args.desc,
        fq=args.fq,
    )
    if args.as_df:
        print(result.to_json(orient="records", force_ascii=False))  # type: ignore[union-attr]
    else:
        print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stockdb", description="StockDB 开源复刻版")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="LevelDB 目录")
    sub = parser.add_subparsers(dest="command", required=True)

    p_server = sub.add_parser("server", help="启动 HTTP 服务")
    p_server.add_argument("--host", default=DEFAULT_HOST)
    p_server.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_server.set_defaults(func=cmd_server)

    p_get = sub.add_parser("get", help="读取单条")
    p_get.add_argument("table")
    p_get.add_argument("k1")
    p_get.add_argument("k2", nargs="?", default="*")
    p_get.set_defaults(func=cmd_get)

    p_vals = sub.add_parser("vals", help="范围读取")
    p_vals.add_argument("table")
    p_vals.add_argument("k1", default="all:")
    p_vals.add_argument("k2", default="*")
    p_vals.set_defaults(func=cmd_vals)

    p_keys = sub.add_parser("keys", help="列出 key")
    p_keys.add_argument("table")
    p_keys.add_argument("k1", default="all:")
    p_keys.add_argument("k2", default="*")
    p_keys.set_defaults(func=cmd_keys)

    p_set = sub.add_parser("set", help="写入单条")
    p_set.add_argument("table")
    p_set.add_argument("k1")
    p_set.add_argument("k2")
    p_set.add_argument("value")
    p_set.set_defaults(func=cmd_set)

    p_delete = sub.add_parser("delete", help="删除单条")
    p_delete.add_argument("table")
    p_delete.add_argument("k1")
    p_delete.add_argument("k2")
    p_delete.set_defaults(func=cmd_delete)

    p_update = sub.add_parser("update", help="更新数据")
    p_update.add_argument("--symbols", help="逗号分隔代码")
    p_update.add_argument("--start", default="20200101")
    p_update.add_argument("--end", default=None)
    p_update.add_argument("--minute", action="store_true")
    p_update.add_argument("--date", default=None)
    p_update.set_defaults(func=cmd_update)

    p_data = sub.add_parser("get-data", help="高级 K 线查询")
    p_data.add_argument("code")
    p_data.add_argument("--start")
    p_data.add_argument("--end")
    p_data.add_argument("--frequency", default="1d")
    p_data.add_argument("--fields")
    p_data.add_argument("--limit", type=int)
    p_data.add_argument("--desc", action="store_true")
    p_data.add_argument("--fq", default="qfq")
    p_data.add_argument("--host", default=DEFAULT_HOST)
    p_data.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_data.add_argument("--as-df", action="store_true")
    p_data.set_defaults(func=cmd_get_data)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
