"""
timing_engine 快捷入口 — 直接调用 timing_engine/cli.py 的主函数。

支持 --mode once|scan|replay|calibrate 及所有自定义参数。

用法:
    python -m analysis_v2.timing_engine --mode once --symbol 000001.SZ
    python -m analysis_v2.timing_engine --mode calibrate --symbol 000001.SZ --days 20
    python -m analysis_v2.timing_engine --mode once --symbol 000001.SZ --config ./calibration.json
"""
from __future__ import annotations

from .cli import main as cli_main, cli_run  # noqa: F401

if __name__ == "__main__":
    cli_main()
