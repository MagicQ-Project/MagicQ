"""Background threads whose failures reach the test that started them."""

from __future__ import annotations

import threading
import time
from typing import Callable

import pytest

TIMEOUT = 60.0  # seconds; generous for slow CI machines


class Worker(threading.Thread):
    """Runs work() in a daemon thread and keeps any exception it raises.

    finish() waits a bounded time, fails the test if the thread is still running and
    re-raises the thread's exception in the calling test.
    """

    def __init__(self, work: Callable[[], object]):
        super().__init__(daemon=True)
        self._work = work
        self.start_time = 0.0  # not _started, which threading.Thread uses internally
        self.failure: BaseException | None = None

    def start(self) -> None:
        self.start_time = time.monotonic()
        super().start()

    def run(self) -> None:
        try:
            self._work()
        except BaseException as error:  # handed to finish(), never lost
            self.failure = error

    def finish(self, timeout: float = TIMEOUT) -> None:
        self.join(timeout)
        if self.is_alive():
            elapsed = time.monotonic() - self.start_time
            pytest.fail(f"background thread still running {elapsed:.1f} s after it started")
        if self.failure is not None:
            raise self.failure


def run_all(work: Callable[[], object], count: int, timeout: float = TIMEOUT) -> None:
    """Run work() in count threads at once and re-raise the first failure."""
    workers = [Worker(work) for _ in range(count)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.finish(timeout)
