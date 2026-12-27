"""Feeds the live page: who is in the batch and which cache blocks they hold."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator

from .engine import Engine
from .worker import Worker

FRAME = 0.1  # seconds


def number(id: str) -> int:
    """7 for "req-7"."""
    last = id.rsplit("-", 1)[-1]
    return int(last) if last.isdigit() else 0


def snapshot(engine: Engine) -> dict:
    """Counts only. What people wrote and what they were told stays out of it."""
    pool, sched = engine.pool, engine.scheduler
    owners: dict[int, list[int]] = {}
    riders = []
    for seq in list(sched.running):
        n = number(seq.id)
        riders.append(
            {
                "n": n,
                "prompt": seq.num_prompt,
                "computed": min(seq.computed, seq.num_prompt),
                "reused": seq.reused,
                "output": seq.num_output,
                "max": seq.params.max_tokens,
            }
        )
        for b in seq.blocks:
            owners.setdefault(b, []).append(n)
    s = engine.stats
    # Per block: who holds it, or -1 if it is free but still holds a cached prefix, or 0 if empty.
    blocks = [owners.get(b) or -int(pool.is_cached(b)) for b in range(pool.num_blocks)]
    return {
        "riders": riders,
        "waiting": [number(seq.id) for seq in list(sched.waiting)],
        "blocks": blocks,
        "steps": s.steps,
        "output": s.output_tokens,
        "prompt": s.prompt_tokens,
        "reused": s.reused_tokens,
        "preemptions": s.preemptions,
    }


class LiveView:
    """Keeps the latest picture of the engine. Costs nothing while nobody is watching.

    ``about`` holds facts that never change, such as the model's name. It is sent once.
    """

    def __init__(self, worker: Worker, about: dict):
        self._worker = worker
        self._about = about
        self._watchers = 0
        self._latest: dict | None = None
        self._taken = 0.0
        self._lock = threading.Lock()
        worker.on_change = self._changed

    def _changed(self, engine: Engine) -> None:  # on the worker thread
        now = time.perf_counter()
        # Always take the last picture, or the page would freeze mid-ride.
        if self._watchers and (now - self._taken >= FRAME or not engine.has_work):
            picture = snapshot(engine)
            with self._lock:
                self._latest, self._taken = picture, now

    async def events(self) -> AsyncIterator[str]:
        self._watchers += 1
        sent = None
        try:
            yield f"event: about\ndata: {json.dumps(self._about)}\n\n"
            yield f"data: {json.dumps(snapshot(self._worker.engine))}\n\n"
            quiet = 0.0
            while True:
                await asyncio.sleep(FRAME)
                with self._lock:
                    picture = self._latest
                if picture is not None and picture is not sent:
                    sent, quiet = picture, 0.0
                    yield f"data: {json.dumps(picture)}\n\n"
                else:
                    quiet += FRAME
                    if quiet > 15:  # keeps proxies from closing an idle connection
                        quiet = 0.0
                        yield ": still here\n\n"
        finally:
            self._watchers -= 1
