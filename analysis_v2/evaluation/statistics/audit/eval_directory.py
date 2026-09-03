from __future__ import annotations

import json
import pathlib
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class BatchState:
    batch_id: str
    status: str
    created_at: str = ""
    updated_at: str = ""
    source: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        now = datetime.now(timezone.utc).isoformat()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now


class EvalDirectory:
    INCOMING = "incoming"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"

    def __init__(self, root: str | pathlib.Path):
        self.root = pathlib.Path(root)
        for sub in [self.INCOMING, self.PROCESSING, self.COMPLETED, self.FAILED]:
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def incoming_path(self, batch_id: str) -> pathlib.Path:
        return self.root / self.INCOMING / batch_id

    def processing_path(self, batch_id: str) -> pathlib.Path:
        return self.root / self.PROCESSING / batch_id

    def completed_path(self, batch_id: str) -> pathlib.Path:
        return self.root / self.COMPLETED / batch_id

    def failed_path(self, batch_id: str) -> pathlib.Path:
        return self.root / self.FAILED / batch_id

    def list_batches(self, status: str | None = None) -> list[BatchState]:
        if status:
            return self._list_dir(self.root / status)
        result = []
        for sub in [self.INCOMING, self.PROCESSING, self.COMPLETED, self.FAILED]:
            result.extend(self._list_dir(self.root / sub))
        return result

    def _list_dir(self, directory: pathlib.Path) -> list[BatchState]:
        if not directory.exists():
            return []
        batches = []
        for entry in sorted(directory.iterdir()):
            if entry.is_dir():
                state = self._read_state(entry)
                if state:
                    batches.append(state)
        return batches

    def _read_state(self, batch_dir: pathlib.Path) -> BatchState | None:
        state_file = batch_dir / ".state.json"
        if state_file.exists():
            with state_file.open() as f:
                data = json.load(f)
            return BatchState(**data)
        return BatchState(
            batch_id=batch_dir.name,
            status=batch_dir.parent.name,
        )

    def _write_state(self, batch_dir: pathlib.Path, state: BatchState) -> None:
        state.updated_at = datetime.now(timezone.utc).isoformat()
        state_path = batch_dir / ".state.json"
        with state_path.open("w") as f:
            json.dump(
                {
                    "batch_id": state.batch_id,
                    "status": state.status,
                    "created_at": state.created_at,
                    "updated_at": state.updated_at,
                    "source": state.source,
                    "error": state.error,
                    "metadata": state.metadata,
                },
                f,
                indent=2,
                default=str,
            )

    def place_incoming(
        self,
        batch_id: str,
        source: str = "qsearch",
        metadata: dict[str, Any] | None = None,
    ) -> pathlib.Path:
        path = self.incoming_path(batch_id)
        path.mkdir(parents=True, exist_ok=True)
        state = BatchState(
            batch_id=batch_id,
            status=self.INCOMING,
            source=source,
            metadata=metadata or {},
        )
        self._write_state(path, state)
        return path

    def pick_next_incoming(self) -> str | None:
        """挑一个 incoming 批次转入 processing。

        用 `rename`（同一文件系统下的原子操作）取代旧的
        "list → mkdir → 逐文件 copy2 → rmtree(src)"：多个调用者（比如两个
        CLI 进程同时轮询同一个 `--eval-root`）会在 `list_batches()` 之后
        看到同一个候选，旧实现里两边都会去 copy、都会对同一个 `src` 目录
        `rmtree`——窗口期内可能重复处理这个批次，或者后一个 `rmtree` 撞见
        目录已被对方删掉而抛 `FileNotFoundError`。`rename` 后只有一个进程
        能成功抢到这个批次，另一个在捕获到失败时继续尝试下一个候选，而不是
        整体失败。
        """
        for batch in self.list_batches(self.INCOMING):
            src = self.incoming_path(batch.batch_id)
            dst = self.processing_path(batch.batch_id)
            try:
                src.rename(dst)
            except OSError:
                # 已被另一个进程抢先 rename 走，或目标目录非空冲突——
                # 跳到下一个候选，而不是让整个 pick 失败。
                continue
            state = self._read_state(dst) or BatchState(
                batch_id=batch.batch_id, status=self.PROCESSING
            )
            state.status = self.PROCESSING
            state.source = batch.source
            self._write_state(dst, state)
            return batch.batch_id
        return None

    def complete_batch(
        self,
        batch_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> pathlib.Path:
        src = self.processing_path(batch_id)
        dst = self.completed_path(batch_id)
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            for item in src.iterdir():
                if item.is_file():
                    shutil.copy2(item, dst / item.name)
            shutil.rmtree(src)
        state = self._read_state(dst) or BatchState(
            batch_id=batch_id, status=self.COMPLETED
        )
        state.status = self.COMPLETED
        state.metadata.update(metadata or {})
        self._write_state(dst, state)
        return dst

    def fail_batch(
        self,
        batch_id: str,
        error: str,
        metadata: dict[str, Any] | None = None,
    ) -> pathlib.Path:
        src = self.processing_path(batch_id)
        dst = self.failed_path(batch_id)
        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            for item in src.iterdir():
                if item.is_file():
                    shutil.copy2(item, dst / item.name)
            shutil.rmtree(src)
        state = self._read_state(dst) or BatchState(
            batch_id=batch_id, status=self.FAILED
        )
        state.status = self.FAILED
        state.error = error
        state.metadata.update(metadata or {})
        self._write_state(dst, state)
        return dst

    def has_batch(self, batch_id: str) -> bool:
        for sub in [self.INCOMING, self.PROCESSING, self.COMPLETED, self.FAILED]:
            if (self.root / sub / batch_id).exists():
                return True
        return False

    def get_batch_dir(self, batch_id: str) -> pathlib.Path | None:
        for sub in [self.INCOMING, self.PROCESSING, self.COMPLETED, self.FAILED]:
            p = self.root / sub / batch_id
            if p.exists():
                return p
        return None
