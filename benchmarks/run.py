"""Each function answers one question and prints one table. See benchmarks/README.md."""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from benchmarks.common import (
    Job,
    load,
    machine,
    output_length,
    percentile,
    replay,
    rides,
    summary,
    words,
)
from chairlift import Engine, Transformer
from chairlift.kv_cache import BlockPool, KVStore
from chairlift.model import Row, gather


@dataclass(frozen=True)
class Load:
    """How much to ask for. The defaults suit a small CPU, a GPU needs more to be busy."""

    repeat: int = 3
    seats: int = 8
    requests: int = 32
    rates: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)  # requests per second

    @property
    def policies(self) -> dict[str, dict]:
        full = {"max_batch": self.seats, "max_step_tokens": max(256, 32 * self.seats)}
        return {
            "one at a time": {"max_batch": 1},
            # Not cut into chunks, so that a fixed batch can fill all its seats in one step.
            f"static batches of {self.seats}": {**full, "gang": True, "chunked": False},
            f"continuous, up to {self.seats}": full,
        }


def median_of(runs: list[dict]) -> dict:
    keys = [k for k, v in runs[0].items() if isinstance(v, (int, float))]
    return {k: round(statistics.median(r[k] for r in runs), 4) for k in keys}


def batching(model: Transformer, load: Load) -> dict:
    """All requests are there at the start. How long until everyone has their answer?"""
    out = {}
    for name, options in load.policies.items():
        runs = []
        for _ in range(load.repeat):
            r = random.Random(0)
            vocab = model.cfg.vocab_size
            jobs = [
                Job(0.0, words(r, r.randint(16, 128), vocab), output_length(r))
                for _ in range(load.requests)
            ]
            engine = Engine(model, num_blocks=64 * load.seats, prefix_caching=False, **options)
            traces, seconds = replay(engine, jobs)
            taken = sum(t.times[-1] - t.on for t in traces) / (seconds * options["max_batch"])
            runs.append({**summary(traces, seconds), "seats_taken": taken, "rides": rides(traces)})
        middle = sorted(runs, key=lambda x: x["seconds"])[len(runs) // 2]
        out[name] = {**median_of(runs), "rides": middle["rides"]}
    return out


def load_curve(model: Transformer, load: Load) -> dict:
    """Requests arrive at random moments. How long do people wait as it gets busier?"""
    out = {}
    for name, options in load.policies.items():
        out[name] = {}
        for rate in load.rates:
            first, gaps = [], []
            for seed in range(load.repeat):
                r = random.Random(seed)
                at, jobs = 0.0, []
                for _ in range(load.requests):
                    at += r.expovariate(rate)
                    prompt = words(r, r.randint(16, 128), model.cfg.vocab_size)
                    jobs.append(Job(at, prompt, output_length(r)))
                engine = Engine(model, num_blocks=64 * load.seats, prefix_caching=False, **options)
                traces, _ = replay(engine, jobs)
                first += [t.first for t in traces]
                gaps += [g for t in traces for g in t.gaps]
            out[name][str(rate)] = {
                "ttft_p50": round(statistics.median(first), 3),
                "ttft_p95": round(percentile(first, 95), 3),
                "gap_p95": round(percentile(gaps, 95), 4),
                "first_token_within_1s": round(sum(x <= 1 for x in first) / len(first), 3),
            }
            print(name, rate, out[name][str(rate)], flush=True)
    return out


def prefix(model: Transformer, load: Load) -> dict:
    """Every request starts with the same 512-token instructions, then asks something short."""
    out = {}
    for name, on in (("without prefix cache", False), ("with prefix cache", True)):
        runs = []
        for _ in range(load.repeat):
            r = random.Random(0)
            shared = words(r, 512, model.cfg.vocab_size)
            at, jobs = 0.0, []
            for _ in range(20):
                jobs.append(Job(at, shared + words(r, 32, model.cfg.vocab_size), 16))
                at += r.expovariate(0.8)
            engine = Engine(model, prefix_caching=on, num_blocks=1024, max_batch=8)
            traces, seconds = replay(engine, jobs)
            result = summary(traces, seconds)
            share = engine.stats.reused_tokens / engine.stats.prompt_tokens
            runs.append({**result, "prompt_tokens_reused": share})
        out[name] = median_of(runs)
    return out


def chunking(model: Transformer, load: Load) -> dict:
    """Four people are reading along when somebody pastes a 1500-token document."""
    out = {}
    options = {
        "whole prompt at once": {"chunked": False},
        "chunks of up to 256": {"max_step_tokens": 256},
        "chunks of up to 64": {"max_step_tokens": 64},
    }
    for name, option in options.items():
        runs = []
        for _ in range(load.repeat):
            r = random.Random(0)
            vocab = model.cfg.vocab_size
            jobs = [Job(0.0, words(r, 32, vocab), 160) for _ in range(4)]
            jobs.append(Job(1.5, words(r, 1500, vocab), 8))
            engine = Engine(model, prefix_caching=False, max_batch=8, **option)
            traces, _ = replay(engine, jobs)
            gaps = [g for t in traces[:4] for g in t.gaps]
            runs.append(
                {
                    "longest_pause_for_readers": max(gaps),
                    "typical_gap_for_readers": statistics.median(gaps),
                    "wait_for_the_document": traces[4].first,
                }
            )
        out[name] = median_of(runs)
    return out


def timed(f, device: torch.device, times: int) -> float:
    """Median milliseconds for one call, after one call to warm up."""

    def wait() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    f()
    took = []
    for _ in range(times):
        wait()
        start = time.perf_counter()
        f()
        wait()
        took.append((time.perf_counter() - start) * 1000)
    return statistics.median(took)


def writers(model: Transformer, batch: int, context: int) -> tuple[list[Row], KVStore]:
    """A batch in the middle of its answers, with cache blocks scattered all over the memory."""
    size = 16
    each = context // size + 1
    pool = BlockPool(batch * each, size)
    blocks = pool.allocate(pool.num_blocks)
    random.Random(0).shuffle(blocks)
    rows = [Row([5], context, blocks[i * each : (i + 1) * each]) for i in range(batch)]
    return rows, KVStore(model.cfg, pool, model.dtype, model.device)


def copy_blocks(store: KVStore, table: torch.Tensor) -> None:
    """The gathering part of one forward pass and nothing else."""
    for memory in store.kv:
        gather(memory, table)


def paging(model: Transformer, load: Load) -> dict:
    """What does gathering scattered blocks cost, as a share of one decoding step?"""
    out = {}
    device, times = model.device, 8 * load.repeat
    for batch, context in ((1, 128), (8, 128), (8, 512), (8, 1024), (16, 512)):
        rows, store = writers(model, batch, context)
        table = torch.tensor([row.blocks for row in rows], device=device)
        step = timed(partial(model, rows, store), device, times)
        copies = timed(partial(copy_blocks, store, table), device, times)
        out[f"batch {batch}, context {context}"] = {
            "step_ms": round(step, 1),
            "gather_ms": round(copies, 1),
            "share": round(copies / step, 3),
        }
    return out


def operations(model: Transformer, load: Load) -> dict:
    """How many operations does one decoding step start on the GPU, and how long is it busy?"""
    if model.device.type != "cuda":
        return {}
    out = {}
    for batch in (1, load.seats):
        step = partial(model, *writers(model, batch, 512))
        took = timed(step, model.device, 8 * load.repeat)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            for _ in range(10):
                step()
            torch.cuda.synchronize()
        starts = ("cudaLaunchKernel", "cudaMemcpy", "cudaMemset")
        started = sum(e.name.startswith(starts) for e in trace.events())
        busy = sum(e.device_time for e in trace.events() if e.device_type == DeviceType.CUDA)
        out[f"batch {batch}, context 512"] = {
            "operations": round(started / 10),
            "step_ms": round(took, 1),
            "gpu_busy_ms": round(busy / 10 / 1000, 1),
        }
    return out


BENCHMARKS = {
    "batching": batching,
    "load_curve": load_curve,
    "prefix": prefix,
    "chunking": chunking,
    "paging": paging,
    "operations": operations,
}


def as_table(results: dict) -> str:
    keys = [k for k, v in next(iter(results.values())).items() if not isinstance(v, (list, dict))]
    rows = [["", *keys], *[[n, *[str(v[k]) for k in keys]] for n, v in results.items()]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", help=f"any of {', '.join(BENCHMARKS)} (default: all)")
    p.add_argument("--model", help="checkpoint to use instead of random weights")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--repeat", type=int, default=Load.repeat)
    p.add_argument("--seats", type=int, default=Load.seats, help="largest batch")
    p.add_argument("--requests", type=int, default=Load.requests)
    p.add_argument("--rates", type=float, nargs="+", default=Load.rates, help="for load_curve")
    p.add_argument("--save", default="benchmarks/results")
    args = p.parse_args()
    for name in args.names:
        if name not in BENCHMARKS:
            p.error(f"no benchmark called {name}")
    model = load(args.model, args.device, args.dtype)
    amount = Load(args.repeat, args.seats, args.requests, tuple(args.rates))
    Path(args.save).mkdir(parents=True, exist_ok=True)
    for name in args.names or BENCHMARKS:
        f = BENCHMARKS[name]
        print(f"\n{name}: {f.__doc__}")
        results = f(model, amount)
        if not results:
            print("needs a GPU")
            continue
        if name != "load_curve":
            print(as_table(results))
        about = {**machine(model), "model": args.model or "random weights"}
        body = {"question": f.__doc__, "machine": about, "load": asdict(amount), "results": results}
        (Path(args.save) / f"{name}.json").write_text(json.dumps(body, indent=2) + "\n")


if __name__ == "__main__":
    main()
