"""打包与安装路径解析测试 —— 锁定 P0 四项修复，防止回归。

背景：docs/design/install_and_extension_research_20260728.md

- P0-1 wheel 数据文件完整性：``[tool.setuptools.package-data]`` 此前
  只写了顶层包名 ``analysis_v2 = [...]``，不递归到子包，导致 34 个
  yaml/json/txt/md 文件在 wheel 里全部丢失（其中
  ``evaluation/protocol/v1.yaml`` 缺失会让 ``load_protocol()`` 在安装态
  必然 ``FileNotFoundError``）。
- P0-2 路径解析：安装到 site-packages 后 ``PROJECT_ROOT``
  （及派生的 ``CACHE_DIR``/``LOG_DIR``/``OUTPUT_DIR``）不得落在
  site-packages 内；须支持 ``ANALYSIS_HOME`` 显式覆盖，未覆盖且不是
  源码 checkout 时回退到 ``~/.analysis_v2``。
- P0-3 ``.env`` 查找：``ANALYSIS_ENV_FILE`` 显式覆盖优先，否则从当前
  工作目录向上查找，不再固定绑死仓库根目录（下游项目的 ``.env``
  之前永远读不到）。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from analysis_v2.core.config import (
    ENV_PREFIX,
    _looks_like_repo_root,
    _resolve_project_root,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# ── P0-1: wheel 数据文件完整性 ──────────────────────────────────────

DATA_GLOBS = ("*.yaml", "*.yml", "*.json", "*.txt", "*.md")


def _expected_data_files() -> set[str]:
    """源码树里实际存在的非 .py 数据文件（wheel 相对路径）。

    动态扫描而非硬编码列表：新增数据文件时测试自动纳入覆盖，不需要
    回来维护这份清单。
    """
    pkg_root = REPO_ROOT / "analysis_v2"
    found: set[str] = set()
    for pattern in DATA_GLOBS:
        for path in pkg_root.rglob(pattern):
            if "__pycache__" in path.parts:
                continue
            found.add(str(path.relative_to(REPO_ROOT)).replace(os.sep, "/"))
    return found


# 构建产物目录名——必须从源码拷贝里排除，否则 setuptools 会缓存上一次构建
# 的 SOURCES.txt / egg-info 元数据，导致 wheel 内容与当前 pyproject.toml
# 脱节（曾实测踩到：仓库根目录残留 build/ + *.egg-info/ 后，即使把
# package-data 改回旧的坏配置重新构建，缓存的元数据仍让测试"意外通过"）。
_BUILD_ARTIFACT_DIRS = frozenset(
    {".git", ".venv", "build", "dist", "data_cache", "logs", "output", "tmp"}
)


def _copy_source_tree(dst: Path) -> None:
    """把仓库拷贝到干净目录再构建，既避免复用 REPO_ROOT 里的构建缓存，
    也避免测试在真实仓库目录里留下 build/ 产物。"""

    def _ignore(dir_path: str, names: list[str]) -> set[str]:
        skip = {n for n in names if n in _BUILD_ARTIFACT_DIRS}
        skip |= {n for n in names if n == "__pycache__" or n.endswith(".egg-info")}
        return skip

    shutil.copytree(REPO_ROOT, dst, ignore=_ignore, symlinks=True)


@pytest.mark.slow
def test_wheel_contains_all_data_files(tmp_path):
    if shutil.which("uv") is None:
        pytest.skip("uv 不可用，跳过 wheel 构建测试")

    expected = _expected_data_files()
    assert expected, "动态扫描未找到任何数据文件——扫描逻辑本身可能坏了"

    src_dir = tmp_path / "src"
    _copy_source_tree(src_dir)

    out_dir = tmp_path / "dist"
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out_dir), str(src_dir)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr

    wheels = list(out_dir.glob("*.whl"))
    assert len(wheels) == 1, f"expected exactly 1 wheel, got {wheels}"

    with zipfile.ZipFile(wheels[0]) as z:
        names = set(z.namelist())

    missing = expected - names
    assert not missing, f"wheel 缺失数据文件: {sorted(missing)}"


# ── P0-2: PROJECT_ROOT 路径解析 ─────────────────────────────────────


def test_looks_like_repo_root_true_for_actual_repo():
    assert _looks_like_repo_root(REPO_ROOT)


def test_looks_like_repo_root_false_for_arbitrary_dir(tmp_path):
    assert not _looks_like_repo_root(tmp_path)


def test_looks_like_repo_root_false_for_dir_with_unrelated_pyproject(tmp_path):
    """site-packages 上层偶然存在别的 pyproject.toml 不应被误判为仓库根。"""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "something_else"\n')
    assert not _looks_like_repo_root(tmp_path)


def test_resolve_project_root_env_override_wins(monkeypatch, tmp_path):
    override_dir = tmp_path / "custom_home"
    monkeypatch.setenv(f"{ENV_PREFIX}HOME", str(override_dir))
    root = _resolve_project_root()
    assert root == override_dir.resolve()


def test_resolve_project_root_dev_checkout_unchanged(monkeypatch):
    """开发环境（源码 checkout）下解析结果必须与改动前完全一致。"""
    monkeypatch.delenv(f"{ENV_PREFIX}HOME", raising=False)
    root = _resolve_project_root()
    assert root == REPO_ROOT


def test_resolve_project_root_installed_fallback_avoids_site_packages(
    monkeypatch, tmp_path
):
    """模拟安装到 site-packages（无 pyproject.toml）且未设 ANALYSIS_HOME。"""
    monkeypatch.delenv(f"{ENV_PREFIX}HOME", raising=False)
    fake_site_packages = tmp_path / "site-packages"
    fake_config_file = fake_site_packages / "analysis_v2" / "core" / "config.py"
    fake_config_file.parent.mkdir(parents=True)

    fake_home = tmp_path / "home"
    root = _resolve_project_root(module_file=fake_config_file, home=fake_home)

    assert root == fake_home / ".analysis_v2"
    assert "site-packages" not in str(root)


# ── P0-3: .env 查找 ──────────────────────────────────────────────


def _run_isolated(code: str, *, cwd: Path, extra_env: dict[str, str]) -> str:
    """在干净子进程里 import analysis_v2.core.config，避免污染当前测试进程
    里已缓存的 config 模块（config 在模块加载时执行路径/环境解析副作用，
    reload 不安全，这里改用子进程隔离验证 import-time 行为）。
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIX)}
    env.update(extra_env)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_env_file_explicit_override(tmp_path):
    custom_env = tmp_path / "custom.env"
    custom_env.write_text(f"{ENV_PREFIX}TUSHARE_TOKEN=explicit_value\n")
    out = _run_isolated(
        "from analysis_v2.core import config; print(config.TUSHARE_TOKEN)",
        cwd=tmp_path,
        extra_env={f"{ENV_PREFIX}ENV_FILE": str(custom_env)},
    )
    assert out.strip() == "explicit_value"


def test_env_file_discovered_from_cwd(tmp_path):
    (tmp_path / ".env").write_text(f"{ENV_PREFIX}TUSHARE_TOKEN=from_cwd\n")
    out = _run_isolated(
        "from analysis_v2.core import config; print(config.TUSHARE_TOKEN)",
        cwd=tmp_path,
        extra_env={},
    )
    assert out.strip() == "from_cwd"


def test_env_file_missing_does_not_crash(tmp_path):
    """cwd 及其上级都没有 .env 时（且没有 ANALYSIS_ENV_FILE）不应报错。"""
    isolated_cwd = tmp_path / "no_env_here"
    isolated_cwd.mkdir()
    out = _run_isolated(
        "from analysis_v2.core import config; print('OK')",
        cwd=isolated_cwd,
        extra_env={},
    )
    assert out.strip() == "OK"
