"""Cross-process and cross-thread write lock for a vault."""

from __future__ import annotations

import threading
from pathlib import Path
from types import TracebackType
from typing import Self

from filelock import FileLock


class VaultLock:
    """Reentrant vault write lock backed by an OS advisory file lock.

    A process-local :class:`threading.RLock` is acquired before the file lock so
    that threads in the same process are excluded deterministically, regardless
    of how the platform's file-lock implementation behaves.
    """

    def __init__(self, lock_path: Path, timeout: float = 30.0) -> None:
        self.lock_path = Path(lock_path)
        self.timeout = timeout
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread_lock = threading.RLock()
        self._file_lock = FileLock(str(self.lock_path), timeout=timeout, thread_local=True)

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()

    @property
    def is_locked(self) -> bool:
        """Whether the current thread holds this lock."""

        return bool(self._file_lock.is_locked)

    def acquire(self, timeout: float | None = None) -> None:
        """Block until the lock is held, raising :class:`TimeoutError` on timeout."""

        wait = self.timeout if timeout is None else timeout
        if not self._thread_lock.acquire(timeout=wait):
            raise TimeoutError(f"timed out after {wait}s waiting for vault lock {self.lock_path}")
        try:
            self._file_lock.acquire(timeout=wait)
        except BaseException:
            self._thread_lock.release()
            raise

    def release(self) -> None:
        """Release the lock (one reentrant level)."""

        try:
            self._file_lock.release()
        finally:
            self._thread_lock.release()
