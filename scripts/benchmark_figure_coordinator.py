"""Serialized scheduling for live benchmark figure rendering.

This module deliberately knows nothing about Matplotlib or the dashboard.  It
coordinates an injected renderer, which makes the timing and lifecycle policy
testable without writing artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Iterable, Mapping


RunKey = tuple[str, str]


@dataclass(frozen=True)
class RenderRequest:
    run_id: str
    stage_id: str
    completed_count: int
    target_count: int
    payload: Any
    final: bool = False
    formats: tuple[str, ...] = ("png",)


@dataclass
class _State:
    completed_count: int = 0
    target_count: int = 0
    last_rendered_count: int = 0
    first_unrendered_at: float | None = None
    payload: Any = None
    rendering: bool = False
    queued: bool = False
    dirty_while_rendering: bool = False
    terminal: bool = False
    final_requested: bool = False
    retry_after_failure: bool = False


class FigureRenderCoordinator:
    """Globally serialize renders and coalesce updates per run/stage."""

    def __init__(
        self,
        render: Callable[[RenderRequest], Any],
        *,
        clock: Callable[[], float] = time.monotonic,
        sample_batch: int = 5,
        max_delay_seconds: float = 30.0,
        on_success: Callable[[RenderRequest, Any], None] | None = None,
        on_error: Callable[[RenderRequest, BaseException], None] | None = None,
        start_worker: bool = True,
    ) -> None:
        if sample_batch < 1 or max_delay_seconds <= 0:
            raise ValueError("sample_batch and max_delay_seconds must be positive")
        self._render = render
        self._clock = clock
        self._batch = sample_batch
        self._delay = max_delay_seconds
        self._on_success = on_success
        self._on_error = on_error
        self._states: dict[RunKey, _State] = {}
        self._queue: list[RunKey] = []
        self._condition = threading.Condition()
        self._closed = False
        self._worker: threading.Thread | None = None
        if start_worker:
            self._worker = threading.Thread(target=self._worker_loop, name="figure-renderer", daemon=True)
            self._worker.start()

    def submit_progress(
        self, run_id: str, stage_id: str, completed_count: int,
        target_count: int, payload: Any,
    ) -> bool:
        """Record validated progress; return whether a render was queued."""
        if completed_count < 0 or target_count < 0 or completed_count > target_count:
            raise ValueError("invalid completed/target counts")
        key = (run_id, stage_id)
        with self._condition:
            state = self._states.setdefault(key, _State())
            if state.terminal:
                return False
            if completed_count < state.completed_count:
                raise ValueError("completed_count must be monotonic per run/stage")
            changed = completed_count > state.completed_count
            state.completed_count = completed_count
            state.target_count = target_count
            state.payload = payload
            if changed and completed_count > state.last_rendered_count:
                state.retry_after_failure = False
                if state.first_unrendered_at is None:
                    state.first_unrendered_at = self._clock()
                if state.rendering:
                    state.dirty_while_rendering = True
            return self._queue_if_due_locked(key, state)

    def process_due(self) -> int:
        """Queue elapsed timers. Useful for event loops and deterministic clocks."""
        queued = 0
        with self._condition:
            for key, state in self._states.items():
                queued += int(self._queue_if_due_locked(key, state))
        return queued

    def submit_final(self, run_id: str, stage_id: str, completed_count: int,
                     target_count: int, payload: Any) -> bool:
        """Queue a validated successful report with publication formats."""
        key = (run_id, stage_id)
        with self._condition:
            state = self._states.setdefault(key, _State())
            if completed_count < state.completed_count or completed_count > target_count:
                raise ValueError("invalid final counts")
            state.completed_count = completed_count
            state.target_count = target_count
            state.payload = payload
            state.final_requested = True
            state.first_unrendered_at = None
            if state.rendering:
                state.dirty_while_rendering = True
                return False
            return self._enqueue_locked(key, state)

    def mark_terminal(self, run_id: str, stage_id: str) -> None:
        """Cancel pending work for a failed/cancelled stage, preserving old artifacts."""
        key = (run_id, stage_id)
        with self._condition:
            state = self._states.setdefault(key, _State())
            state.terminal = True
            state.first_unrendered_at = None
            state.dirty_while_rendering = False
            if state.queued:
                self._queue = [item for item in self._queue if item != key]
                state.queued = False
            self._condition.notify_all()

    def discover_completed(self, reports: Iterable[Mapping[str, Any]]) -> int:
        """Queue missing final artifacts discovered at startup."""
        count = 0
        for report in reports:
            count += int(self.submit_final(
                str(report["run_id"]), str(report["stage_id"]),
                int(report["completed_count"]), int(report["target_count"]), report,
            ))
        return count

    def wait_idle(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._queue or any(s.rendering for s in self._states.values()):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def close(self, timeout: float = 5.0) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        if self._worker is not None:
            self._worker.join(timeout)

    def _queue_if_due_locked(self, key: RunKey, state: _State) -> bool:
        delta = state.completed_count - state.last_rendered_count
        elapsed = (state.first_unrendered_at is not None and
                   self._clock() - state.first_unrendered_at >= self._delay)
        batch_due = delta >= self._batch and not state.retry_after_failure
        if not state.terminal and not state.rendering and delta > 0 and (batch_due or elapsed):
            return self._enqueue_locked(key, state)
        return False

    def _enqueue_locked(self, key: RunKey, state: _State) -> bool:
        if state.queued or state.terminal:
            return False
        state.queued = True
        self._queue.append(key)
        self._condition.notify_all()
        return True

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                while not self._queue and not self._closed:
                    self._condition.wait()
                if self._closed and not self._queue:
                    return
                key = self._queue.pop(0)
                state = self._states[key]
                state.queued = False
                if state.terminal:
                    continue
                state.rendering = True
                snapshot_count = state.completed_count
                final = state.final_requested
                state.final_requested = False
                request = RenderRequest(
                    key[0], key[1], snapshot_count, state.target_count, state.payload,
                    final=final, formats=("png", "svg", "pdf") if final else ("png",),
                )
            succeeded = False
            try:
                result = self._render(request)
            except BaseException as exc:  # renderer failures must not kill coordinator
                if self._on_error:
                    self._on_error(request, exc)
            else:
                succeeded = True
                if self._on_success:
                    self._on_success(request, result)
            finally:
                with self._condition:
                    state = self._states[key]
                    state.rendering = False
                    if succeeded:
                        state.last_rendered_count = max(state.last_rendered_count, snapshot_count)
                        state.retry_after_failure = False
                    state.first_unrendered_at = None
                    dirty = state.dirty_while_rendering or state.completed_count > snapshot_count
                    state.dirty_while_rendering = False
                    if not succeeded and final:
                        state.final_requested = True
                    if not succeeded:
                        state.retry_after_failure = True
                    if (dirty or not succeeded) and not state.terminal:
                        state.first_unrendered_at = self._clock()
                        if dirty:
                            self._enqueue_locked(key, state)
                    self._condition.notify_all()


__all__ = ["FigureRenderCoordinator", "RenderRequest"]
