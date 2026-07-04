"""
OSS 文件下载工具 — 从 v2/data_download 迁移。

原 analysis_v2.ml.v2.data_download.download_oss 的 download_file + 凭证加载。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import oss2
from dotenv import load_dotenv

from analysis_v2.core.config import PROJECT_ROOT

# 配置日志
LOGGER = logging.getLogger(__name__)


def _load_oss_credentials():
    """从 .env 文件加载 OSS 凭证，只读取一次并缓存。"""
    current_file = Path(__file__).resolve()
    current_dir = current_file.parent

    env_file = current_dir / ".env"
    if not env_file.exists():
        search_dir = current_dir
        while search_dir.parent != search_dir:
            if (search_dir / ".git").exists() or (search_dir / "README.md").exists():
                env_file = search_dir / ".env"
                break
            search_dir = search_dir.parent
        else:
            env_file = current_dir / ".env"

    if env_file.exists():
        load_dotenv(env_file, override=True)
        LOGGER.info(f"已从 .env 文件加载配置: {env_file}")
    else:
        LOGGER.warning(f"未找到 .env 文件: {env_file}，将使用环境变量")

    return (
        os.getenv("OSS_ACCESS_KEY_ID"),
        os.getenv("OSS_ACCESS_KEY_SECRET"),
        os.getenv("OSS_ENDPOINT", "https://oss-cn-hangzhou.aliyuncs.com"),
        os.getenv("OSS_BUCKET_NAME"),
    )


# 模块加载时缓存凭证
_OSS_ACCESS_KEY_ID, _OSS_ACCESS_KEY_SECRET, _OSS_ENDPOINT, _OSS_BUCKET_NAME = (
    _load_oss_credentials()
)

if not _OSS_ACCESS_KEY_ID or not _OSS_ACCESS_KEY_SECRET:
    LOGGER.warning("OSS 访问凭证未配置，相关函数将无法访问 OSS 资源")
    auth = None
    bucket = None
elif not _OSS_BUCKET_NAME:
    LOGGER.warning("OSS_BUCKET_NAME 未配置，相关函数将无法访问 OSS 资源")
    auth = None
    bucket = None
else:
    auth = oss2.Auth(_OSS_ACCESS_KEY_ID, _OSS_ACCESS_KEY_SECRET)
    bucket = oss2.Bucket(auth, _OSS_ENDPOINT, _OSS_BUCKET_NAME)
    LOGGER.info(f"OSS 已初始化: endpoint={_OSS_ENDPOINT}, bucket={_OSS_BUCKET_NAME}")


def download_file(oss_path: str, local_path: str) -> bool:
    """从 OSS 下载单个文件。"""
    if bucket is None:
        LOGGER.error("OSS 未初始化，无法下载文件")
        return False

    try:
        local_dir = Path(local_path).parent
        local_dir.mkdir(parents=True, exist_ok=True)
        bucket.get_object_to_file(oss_path, local_path)
        LOGGER.info(f"已下载: {oss_path} -> {local_path}")
        return True
    except Exception as e:
        LOGGER.error(f"下载失败 {oss_path}: {e}")
        return False
