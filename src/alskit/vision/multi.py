"""Concurrent multi-camera pipeline runner (e.g., downward + forward cameras)."""

from __future__ import annotations

import threading
from typing import Dict, Mapping, Optional, Tuple

from alskit.core.types import Frame, TargetState
from alskit.vision.pipeline import Pipeline


class MultiCamera:
    """Runs multiple named vision Pipelines concurrently on separate daemon threads."""

    def __init__(self, pipelines: Mapping[str, Pipeline]):
        self.pipelines: Dict[str, Pipeline] = dict(pipelines)
        self._lock = threading.Lock()
        self._latest: Dict[str, Tuple[Frame, TargetState]] = {}
        self._running = False
        self._threads: Dict[str, threading.Thread] = {}

    def _run_one(self, name: str, pipe: Pipeline) -> None:
        try:
            while self._running:
                res = pipe.step()
                if res is None:
                    break
                with self._lock:
                    self._latest[name] = res
        finally:
            pipe.close()

    def start(self) -> "MultiCamera":
        if self._running:
            return self
        self._running = True
        self._threads = {}
        for name, pipe in self.pipelines.items():
            th = threading.Thread(target=self._run_one, args=(name, pipe), daemon=True)
            self._threads[name] = th
            th.start()
        return self

    def wait(self, timeout: Optional[float] = None) -> None:
        for th in self._threads.values():
            th.join(timeout=timeout)

    def run_until_done(self) -> None:
        """Start all camera pipelines and block until all finish (or KeyboardInterrupt)."""
        self.start()
        try:
            self.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def latest(self, name: str) -> Optional[Tuple[Frame, TargetState]]:
        with self._lock:
            return self._latest.get(name)

    def latest_target(self, name: str) -> Optional[TargetState]:
        item = self.latest(name)
        return item[1] if item is not None else None

    def stop(self) -> None:
        self._running = False
        self.wait(timeout=1.0)
        for pipe in self.pipelines.values():
            try:
                pipe.close()
            except Exception:
                pass

    def __enter__(self) -> "MultiCamera":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()
