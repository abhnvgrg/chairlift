"""Shared pieces: a model to time, a way to replay traffic, and the numbers people care about."""

from __future__ import annotations

import platform
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from chairlift import Engine, ModelConfig, SamplingParams, Transformer
from chairlift.cli import find_model

# The shape of HuggingFaceTB/SmolLM2-135M. How long a forward pass takes depends on the shape and
# not on what the weights say, so timing runs work without downloading anything.
SMOL = ModelConfig(
    vocab_size=49152,
    hidden_size=576,
    intermediate_size=1536,
    num_layers=30,
    num_heads=9,
    num_kv_heads=3,
    head_dim=64,
    max_position=8192,
    rope_theta=100_000.0,
)


def load(name: str | None, device: str, dtype: str) -> Transformer:
    kind = getattr(torch, dtype)
    if name:
        return Transformer.from_dir(find_model(name), dtype=kind, device=device)
    torch.manual_seed(0)
    return Transformer(SMOL).to(device, kind).eval().requires_grad_(False)


def machine(model: Transformer) -> dict:
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.exists():
        names = [
            x.split(":")[1].strip() for x in info.read_text().splitlines() if "model name" in x
        ]
        cpu = names[0] if names else cpu
    gpu = torch.cuda.get_device_name() if model.device.type == "cuda" else None
    return {
        "cpu": cpu,
        "threads": torch.get_num_threads(),
        "gpu": gpu,
        "torch": torch.__version__,
        "dtype": str(model.dtype).removeprefix("torch."),
        "parameters": sum(p.numel() for p in model.parameters()),
    }


@dataclass
class Job:
    at: float  # seconds after the start
    prompt: list[int]
    output: int


@dataclass
class Trace:
    asked: float
    on: float = 0.0  # start of the step that let it into the batch
    times: list[float] = field(default_factory=list)  # one entry per token

    @property
    def first(self) -> float:
        return self.times[0] - self.asked

    @property
    def gaps(self) -> list[float]:
        return [b - a for a, b in zip(self.times, self.times[1:])]


def replay(engine: Engine, jobs: list[Job]) -> tuple[list[Trace], float]:
    """Send every job at its time and write down when each token came out."""
    todo = sorted(enumerate(jobs), key=lambda x: x[1].at)
    traces: dict[str, Trace] = {}
    start = time.perf_counter()
    while todo or engine.has_work:
        now = time.perf_counter() - start
        while todo and todo[0][1].at <= now:
            i, job = todo.pop(0)
            engine.add(str(i), job.prompt, SamplingParams(max_tokens=job.output, ignore_eos=True))
            traces[str(i)] = Trace(job.at)
        if not engine.has_work:
            time.sleep(max(0.0, todo[0][1].at - (time.perf_counter() - start)))
            continue
        waiting = {seq.id for seq in engine.scheduler.waiting}
        before = time.perf_counter() - start
        for o in engine.step():
            now = time.perf_counter() - start
            traces[o.id].times += [now] * len(o.tokens)
        for id in waiting - {seq.id for seq in engine.scheduler.waiting}:
            traces[id].on = before
    return [traces[str(i)] for i in range(len(jobs))], time.perf_counter() - start


def rides(traces: list[Trace]) -> list[dict]:
    """Who sat where, and when. Everyone takes the lowest seat that is free when they get on."""
    seats: list[float] = []  # when each seat becomes free
    out = []
    for i, t in sorted(enumerate(traces), key=lambda x: (x[1].on, x[0])):
        free = [n for n, until in enumerate(seats) if until <= t.on]
        seat = free[0] if free else len(seats)
        seats[seat : seat + 1] = [t.times[-1]]
        ride = {"on": t.on, "first": t.times[0], "off": t.times[-1]}
        ride = {k: round(v, 3) for k, v in ride.items()}
        out.append({"request": i, "seat": seat, **ride, "tokens": len(t.times)})
    return out


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p / 100 * len(ordered)))]


def summary(traces: list[Trace], seconds: float) -> dict:
    first = [t.first for t in traces]
    gaps = [g for t in traces for g in t.gaps]
    tokens = sum(len(t.times) for t in traces)
    return {
        "seconds": round(seconds, 2),
        "output_tokens_per_second": round(tokens / seconds, 1),
        "ttft_p50": round(statistics.median(first), 3),
        "ttft_p95": round(percentile(first, 95), 3),
        "gap_p50": round(statistics.median(gaps), 4) if gaps else None,
        "gap_p99": round(percentile(gaps, 99), 4) if gaps else None,
        "gap_max": round(max(gaps), 4) if gaps else None,
        "finished_mean": round(statistics.mean(t.times[-1] - t.asked for t in traces), 2),
    }


def words(r: random.Random, n: int, vocab: int) -> list[int]:
    return [r.randrange(100, vocab) for _ in range(n)]


def output_length(r: random.Random) -> int:
    """Most answers are short and a few are long, which is what makes static batching waste time."""
    return max(4, min(192, int(r.lognormvariate(3.4, 0.9))))
