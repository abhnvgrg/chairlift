"""Runs the engine on its own thread and gives async code a stream per request."""

from __future__ import annotations

import asyncio
import itertools
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable

from .engine import Engine, Output
from .metrics import GAP_BUCKETS, TTFT_BUCKETS, Histogram
from .sampling import SamplingParams


class EngineDied(RuntimeError):
    pass


class Busy(RuntimeError):
    pass


class Worker:
    """Only the worker thread touches the engine. Everyone else leaves a note in the inbox.

    ``max_requests`` limits how many can be running or waiting. Past that a new one is refused at
    once, because joining a queue that takes minutes to clear helps nobody.
    """

    def __init__(self, engine: Engine, max_requests: int | None = None):
        self.engine = engine
        self.max_requests = max_requests
        self.error: BaseException | None = None
        self._open = 0
        self.ttft = Histogram(TTFT_BUCKETS)
        self.gap = Histogram(GAP_BUCKETS)
        self.on_change: Callable[[Engine], None] | None = None  # after a step or a cancellation
        self._ids = itertools.count(1)
        self._admission = threading.Lock()
        self._stopped = False
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()
        self._streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._clock: dict[str, float] = {}  # when each request arrived or last got a token
        self._thread = threading.Thread(target=self._run, name="chairlift", daemon=True)
        self._thread.start()

    async def stream(self, prompt: list[int], params: SamplingParams) -> AsyncIterator[Output]:
        """Yield tokens as they are made. Leaving the loop early cancels the request."""
        with self._admission:
            if self._stopped:
                raise EngineDied("the engine has stopped") from self.error
            if self.max_requests and self._open >= self.max_requests:
                raise Busy(f"{self._open} requests are already running or waiting, try again soon")
            id = f"req-{next(self._ids)}"
            out: asyncio.Queue = asyncio.Queue()
            self._inbox.put(("add", id, prompt, params, asyncio.get_running_loop(), out))
            self._open += 1
        done = False
        try:
            while not done:
                item = await out.get()
                if isinstance(item, BaseException):
                    done = True
                    raise item
                done = item.finish_reason is not None
                yield item
        finally:
            with self._admission:
                self._open -= 1
                if not done and not self._stopped:
                    self._inbox.put(("cancel", id))

    def close(self) -> None:
        self._inbox.put(("close",))
        self._thread.join(timeout=10)

    # Everything below runs on the worker thread.

    def _run(self) -> None:
        try:
            while self._read_inbox(wait=not self.engine.has_work):
                for o in self.engine.step():
                    self._deliver(o)
                self._look()
            self._fail_all(EngineDied("the server is shutting down"))
        except BaseException as e:
            # Better to fail every request loudly than to leave clients waiting forever.
            self.error = e
            self._fail_all(EngineDied(f"the engine has stopped: {e!r}"))

    def _look(self) -> None:
        if self.on_change:
            self.on_change(self.engine)

    def _fail_all(self, error: EngineDied) -> None:
        # Close admission before draining: a request may have arrived during the last step.
        with self._admission:
            self._stopped = True
        while True:
            try:
                note = self._inbox.get_nowait()
            except queue.Empty:
                break
            if note[0] == "add":
                _, id, _, _, loop, out = note
                self._streams[id] = (loop, out)
        for id in list(self._streams):
            self._send(id, error)
            self._forget(id)

    def _read_inbox(self, wait: bool) -> bool:
        """Handle every note. Sleeps when there is nothing to run. False means shut down."""
        while True:
            try:
                note = self._inbox.get(block=wait)
            except queue.Empty:
                return True
            wait = False
            kind, *rest = note
            if kind == "close":
                return False
            if kind == "cancel":
                self._forget(rest[0])
                self.engine.cancel(rest[0])
                self._look()
                wait = not self.engine.has_work
                continue
            id, prompt, params, loop, out = rest
            self._streams[id] = (loop, out)
            try:
                self.engine.add(id, prompt, params)
                self._clock[id] = time.perf_counter()
            except ValueError as e:
                self._send(id, e)
                self._forget(id)
                wait = not self.engine.has_work

    def _deliver(self, o: Output) -> None:
        now = time.perf_counter()
        last = self._clock.get(o.id)
        if last is not None:
            (self.ttft if o.first else self.gap).observe(now - last)
            self._clock[o.id] = now
        self._send(o.id, o)
        if o.finish_reason:
            self._forget(o.id)

    def _send(self, id: str, item) -> None:
        if id in self._streams:
            loop, out = self._streams[id]
            try:
                loop.call_soon_threadsafe(out.put_nowait, item)
            except RuntimeError:  # the client's event loop is gone
                self._forget(id)
                self.engine.cancel(id)

    def _forget(self, id: str) -> None:
        self._streams.pop(id, None)
        self._clock.pop(id, None)
