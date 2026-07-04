"""StockDB MCP Server，纯标准库实现，零第三方依赖。"""
from __future__ import annotations

import asyncio
import inspect
import json
import sys
import traceback
from collections.abc import Callable
from typing import Any, TypeVar

from stockdb.client import StockDBClient

F = TypeVar("F", bound=Callable[..., Any])


class NativeMCP:
    """简化版 MCP 服务器。"""

    def __init__(self, name: str):
        self.name = name
        self._tools: dict[str, dict[str, Any]] = {}
        self._stdout_lock = asyncio.Lock()
        self._shutdown = False

    def tool(self, func=None, **kwargs: Any):
        def decorator(f):
            self._tools[f.__name__] = {
                "name": f.__name__,
                "description": inspect.getdoc(f) or "",
                "inputSchema": self._build_schema(f),
                "func": f,
            }
            return f

        return decorator(func) if func else decorator

    @staticmethod
    def _build_schema(func):
        sig = inspect.signature(func)
        props: dict[str, Any] = {}
        required: list[str] = []
        for name, param in sig.parameters.items():
            if param.default is inspect.Parameter.empty:
                required.append(name)
            props[name] = {"type": "string"}
        schema = {"type": "object", "properties": props, "additionalProperties": False}
        if required:
            schema["required"] = required
        return schema

    async def send(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        async with self._stdout_lock:
            sys.stdout.buffer.write(body + b"\n")
            sys.stdout.buffer.flush()

    async def run(self) -> None:
        while not self._shutdown:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:
                break
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                continue
            await self._handle(req)

    async def _handle(self, req: dict[str, Any]) -> None:
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "initialize" and req_id is not None:
            await self.send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": self.name, "version": "1.0"},
                    },
                }
            )
            return

        if method == "tools/list" and req_id is not None:
            tools = [
                {"name": t["name"], "description": t["description"], "inputSchema": t["inputSchema"]}
                for t in self._tools.values()
            ]
            await self.send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}})
            return

        if method == "tools/call" and req_id is not None:
            name: str = (params.get("arguments") or {}).get("name") or params.get("name") or ""
            args = (params.get("arguments") or {}).get("arguments") or params.get("arguments") or {}
            tool = self._tools.get(name)
            if tool is None:
                await self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Tool {name} not found"},
                    }
                )
                return
            try:
                if asyncio.iscoroutinefunction(tool["func"]):
                    out = await tool["func"](**args)
                else:
                    out = tool["func"](**args)
                text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                await self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": text}]},
                    }
                )
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                await self.send(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32000, "message": str(exc)},
                    }
                )
            return

        if req_id is not None:
            await self.send(
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method {method} not found"}}
            )


mcp = NativeMCP("StockDB-MCP-Server")
client = StockDBClient()


@mcp.tool()  # type: ignore[misc]
async def get_market_kline(
    code: str,
    start: str = "",
    end: str = "",
    frequency: str = "1d",
    fields: str = "date,code,open,high,low,close,volume",
    limit: int = 100,
) -> str:
    """获取 A 股 K 线数据。frequency 可选 1d/1m/5m/15m/30m/60m/1w/1M。"""
    data = await client.get_data_async(
        code=code,
        start=start or None,
        end=end or None,
        frequency=frequency,
        fields=fields,
        limit=limit,
    )
    return json.dumps(data, ensure_ascii=False)


async def main() -> None:
    await mcp.run()


if __name__ == "__main__":
    asyncio.run(main())
