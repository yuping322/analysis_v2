"""环境变量优先于 .env（回归：原来是反的）。

原实现 `load_dotenv(..., override=True)` 会让 `.env` 盖掉调用方已经导出的
环境变量，于是 `ANALYSIS_TUSHARE_TOKEN=xxx uv run analysis-v2 data sync ...`
这种"临时换个 token 试一下"的写法静默无效——跑的还是 `.env` 里的旧值，
报错却是"您的token不对"，极易误判成新 token 有问题。

环境变量优先于配置文件是通行约定，也是 python-dotenv 的默认行为。

子进程跑，避免 analysis_v2.core.config 已被本进程 import 过导致 .env 只加载一次。
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

_SNIPPET = textwrap.dedent(
    """
    import os
    import analysis_v2.core.config  # noqa: F401  触发 .env 加载
    print(os.environ.get("ANALYSIS_TUSHARE_TOKEN", "<unset>"))
    """
)


def _run_with_env(env_file: str, exported: str | None) -> str:
    env = dict(os.environ)
    env.pop("ANALYSIS_ENV_FILE", None)
    if exported is None:
        env.pop("ANALYSIS_TUSHARE_TOKEN", None)
    else:
        env["ANALYSIS_TUSHARE_TOKEN"] = exported
    out = subprocess.run(
        [sys.executable, "-c", _SNIPPET],
        capture_output=True,
        text=True,
        cwd=env_file,
        env=env,
        check=False,
    )
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""


def test_exported_env_var_wins_over_dotenv(tmp_path):
    (tmp_path / ".env").write_text("ANALYSIS_TUSHARE_TOKEN=from_dotenv\n")
    got = _run_with_env(str(tmp_path), "from_export")
    assert got == "from_export", (
        f"显式导出的环境变量被 .env 覆盖了（拿到 {got!r}）——"
        "ANALYSIS_TUSHARE_TOKEN=xxx <cmd> 这种写法会静默失效"
    )


def test_dotenv_fills_in_when_not_exported(tmp_path):
    """没导出时 .env 仍然要生效，否则等于把配置文件废了。"""
    (tmp_path / ".env").write_text("ANALYSIS_TUSHARE_TOKEN=from_dotenv\n")
    assert _run_with_env(str(tmp_path), None) == "from_dotenv"
