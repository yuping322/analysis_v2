"""StockDB HTTP 服务器，监听 127.0.0.1:7899。

支持闭源版命令：
    GET /?cmd=get&t=日k&k1=key:600633&k2=key:20260625
    GET /?cmd=vals&t=日k&k1=600633&k2=20260620<20260626
    GET /?cmd=keys&t=日k&k1=6*&k2=*
    GET /?cmd=len&t=日k&k1=all:&k2=*
    GET /?cmd=set&t=日k&k1=key:600633&k2=key:20260625&v=...
    GET /?cmd=delete&t=日k&k1=key:600633&k2=key:20260625
"""
from __future__ import annotations

import json
import logging
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from stockdb._core import DEFAULT_DB_PATH, DEFAULT_HOST, DEFAULT_PORT
from stockdb.storage import StockDB

logger = logging.getLogger(__name__)


def _json_response(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")


class StockDBHandler(BaseHTTPRequestHandler):
    _db: StockDB | None = None

    @property
    def db(self) -> StockDB:
        if self._db is None:
            self._db = StockDB(DEFAULT_DB_PATH)
        return self._db

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug(format, *args)

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = _json_response(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _parse_query(self) -> dict[str, str]:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        return {k: v[0] for k, v in qs.items()}

    def _key_from_parts(self, table: str, k1: str, k2: str) -> str:
        k1 = k1.removeprefix("key:")
        k2 = k2.removeprefix("key:")
        return f"{table}:{k1}:{k2}"

    def do_GET(self) -> None:
        params = self._parse_query()
        cmd = params.get("cmd", "")
        table = params.get("t", "")
        k1 = params.get("k1", "")
        k2 = params.get("k2", "*")

        if self.path == "/health":
            return self._send_json({"status": "ok"})

        try:
            if not cmd or not table:
                return self._send_json(
                    {"error": "missing cmd or t parameter"}, 400
                )

            if cmd == "keys":
                return self._send_json(self.db.keys(table, k1, k2))
            if cmd == "vals":
                return self._send_json(self.db.vals(table, k1, k2))
            if cmd == "get":
                return self._send_json(self.db.get_one(table, k1, k2))
            if cmd == "len":
                return self._send_json(self.db.len(table, k1, k2))
            if cmd == "set":
                value = params.get("v")
                if value is None:
                    return self._send_json(
                        {"error": "missing v parameter"}, 400
                    )
                try:
                    decoded = json.loads(value)
                except json.JSONDecodeError:
                    decoded = value
                self.db.put(self._key_from_parts(table, k1, k2), decoded)
                return self._send_json({"ok": True})
            if cmd == "delete":
                self.db.delete(self._key_from_parts(table, k1, k2))
                return self._send_json({"ok": True})

            return self._send_json({"error": f"unknown command: {cmd}"}, 400)
        except Exception as exc:
            logger.exception("http error")
            return self._send_json({"error": str(exc)}, 500)


def run_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    db_path = Path(db_path)
    StockDBHandler._db = StockDB(db_path)
    server = HTTPServer((host, port), StockDBHandler)
    logger.info("StockDB server listening on http://%s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_server()
