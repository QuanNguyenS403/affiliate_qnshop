"""Cross-platform OS-level non-blocking process file lock."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any


class ProcessLockError(RuntimeError):
    """Raised when an exclusive process file lock is already held by another process."""


class ProcessFileLock:
    """Non-blocking exclusive OS file lock context manager (Windows msvcrt / POSIX fcntl)."""

    def __init__(self, lock_path: str | Path, purpose: str = "process"):
        self.lock_path = Path(lock_path)
        self.purpose = purpose
        self._fd: int | None = None

    def acquire(self) -> ProcessFileLock:
        if self._fd is not None:
            return self

        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_RDWR
        fd = os.open(str(self.lock_path), flags, 0o666)
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            existing_info = ""
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                existing_info = os.read(fd, 256).decode("utf-8", errors="ignore").strip()
            except OSError:
                existing_info = ""
            finally:
                os.close(fd)
            detail = f" ({existing_info})" if existing_info else ""
            raise ProcessLockError(
                f"Cannot acquire {self.purpose} lock at {self.lock_path}: already held by another process{detail}"
            ) from exc

        self._fd = fd
        try:
            metadata = (
                f"0\n"
                f"purpose={self.purpose}\n"
                f"pid={os.getpid()}\n"
                f"acquired_at={datetime.now(timezone.utc).isoformat()}\n"
            ).encode("utf-8")
            os.lseek(fd, 0, os.SEEK_SET)
            os.ftruncate(fd, 0)
            os.write(fd, metadata)
        except OSError:
            pass
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        fd = self._fd
        self._fd = None
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> ProcessFileLock:
        return self.acquire()

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.release()
