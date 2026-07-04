# StockDB 开源复刻版

与闭源 StockDB API 兼容的本地 A 股 K 线数据库。

## 与闭源版差异

| 项目 | 闭源 StockDB | 开源复刻版 |
|------|--------------|-----------|
| 服务端 | `stockdb.exe`（闭源） | `stockdb/server.py`（开源） |
| 数据更新 | `数据更新.exe` 连 `gu.123128.xyz:2082` | `stockdb/updater.py` 用 akshare |
| Python 扩展 | `stockdb.pyd`（闭源） | 纯 Python `stockdb` 包 |
| 回连行为 | `a.123128.xyz` 版本校验 | 无回连，纯本地 |

## 安装

```bash
# 已在当前仓库 venv 中预装
uv pip install -e .

# macOS Python 3.12 用户：leveldb 包需 patch 后编译，已提供脚本
python scripts/build_leveldb_macos.py
```

## 快速开始

```bash
# 1. 更新股票代码列表与日线数据
stockdb update --symbols 600633,000001 --start 20240101 --end 20260704

# 2. 启动 HTTP 服务
stockdb server --port 7899

# 3. 查询
stockdb get 日k key:600633 key:20260625
stockdb vals 日k 600633 20260620<20260626

# 4. Python SDK
python -c "
from stockdb import StockDBClient
c = StockDBClient()
print(c.get_data('600633', start='20260620', end='20260626', frequency='1d'))
"
```

## HTTP API

```text
GET /?cmd=keys&t=日k&k1=6*&k2=*
GET /?cmd=vals&t=日k&k1=600633&k2=20260620<20260626
GET /?cmd=get&t=日k&k1=key:600633&k2=key:20260625
GET /?cmd=set&t=日k&k1=key:600633&k2=key:20260625&v={...}
GET /?cmd=delete&t=日k&k1=key:600633&k2=key:20260625
```

## 目录结构

```
stockdb/
├── __init__.py        # init, rd, StockDBClient
├── storage.py         # LevelDB 存储层
├── query.py           # k1/k2 查询解析
├── server.py          # HTTP 服务
├── client.py          # Python SDK
├── fq.py              # 前/后复权
├── resample.py        # 周期聚合
├── updater.py         # 数据更新器
├── cli.py             # 命令行入口
├── web/index.html     # 网页版
├── excel/wps_macro.js # WPS 宏
└── mcp/server.py      # MCP Server
```

## 数据安全

闭源版 `stockdb.exe` / `数据更新.exe` 会访问 `123128.xyz` 并读取 Windows 硬件 ID。
本复刻版无回连、无授权、无硬件指纹，所有数据均来自公开数据源并存储在本地 LevelDB。
