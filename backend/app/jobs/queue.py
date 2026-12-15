"""In-process background job queue for analysis jobs.

One daemon worker thread takes analysis ids from a FIFO queue and runs them in
order. Job state lives in the ``analyses`` table, so the queue does not hold
results in memory and a restart can clean up. No broker or extra service is
needed on Windows.
"""

from __future__ import annotations

import queue as queue_module
import threading

from app.core.logging import get_logger

log = get_logger(__name__)


class JobQueue:
    """Single worker thread that processes analysis jobs in order."""

    def __init__(self) -> None:
        self._queue: queue_module.Queue[str | None] | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def _start_thread_locked(self) -> None:
        work_queue: queue_module.Queue[str | None] = queue_module.Queue()
        thread = threading.Thread(
            target=self._run, args=(work_queue,), name="neuroguard-jobs", daemon=True
        )
        self._queue = work_queue
        self._thread = thread
        thread.start()

    def start(self) -> None:
        """Start the worker and recover jobs left in the database."""
        with self._lock:
            started = self._thread is None or not self._thread.is_alive()
            if started:
                self._start_thread_locked()
        if not started:
            return
        from app.jobs.worker import recover_pending

        recover_pending(self.submit)

    def _run(self, work_queue: queue_module.Queue[str | None]) -> None:
        from app.jobs.worker import process_analysis

        while True:
            analysis_id = work_queue.get()
            try:
                if analysis_id is None:
                    return
                process_analysis(analysis_id)
            except Exception:  # pragma: no cover - defensive
                log.exception("Unhandled error in the analysis job queue")
            finally:
                work_queue.task_done()

    def submit(self, analysis_id: str) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._start_thread_locked()
            assert self._queue is not None
            self._queue.put(analysis_id)

    def stop(self, timeout: float = 10.0) -> None:
        with self._lock:
            queue_ref = self._queue
            thread_ref = self._thread
            self._queue = None
            self._thread = None
        if queue_ref is not None:
            queue_ref.put(None)
        if thread_ref is not None:
            thread_ref.join(timeout=timeout)


job_queue = JobQueue()
