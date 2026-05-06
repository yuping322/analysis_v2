"""
timing_engine 快捷入口 — 等价于 `analysis-v2 time <sub>`.

直接 `python -m analysis_v2.timing_engine --mode once` 会被转发到
`analysis-v2 time scan --scan-type ...`。
"""
from ..cli import main as cli_main
import sys

# 转发: python -m analysis_v2.timing_engine --mode once ...
# → sys.argv = ['__main__.py', '--mode', 'once', ...]
# 转为: analysis-v2 time scan --scan-type pre_market ...
if __name__ == "__main__":
    args = sys.argv[1:] if len(sys.argv) > 1 else ["--help"]
    # 简单解析 --mode 映射
    mode_map = {"once": "scan", "scan": "live"}
    mode_target = "scan"
    for i, a in enumerate(args):
        if a == "--mode" and i + 1 < len(args):
            mode_target = mode_map.get(args[i + 1], "scan")
            break
    sys.argv = ["analysis-v2", "time", mode_target] + [a for a in args if not a.startswith("--mode")]
    cli_main()
