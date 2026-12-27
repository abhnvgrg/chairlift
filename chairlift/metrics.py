"""Counters and histograms in the Prometheus text format."""

from __future__ import annotations

from bisect import bisect_left

TTFT_BUCKETS = (0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
GAP_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1, 2.5)


class Histogram:
    def __init__(self, buckets: tuple[float, ...]):
        self.buckets = buckets
        self.counts = [0] * (len(buckets) + 1)
        self.total = 0.0

    def observe(self, value: float) -> None:
        self.counts[bisect_left(self.buckets, value)] += 1
        self.total += value

    def lines(self, name: str) -> list[str]:
        out, seen = [f"# TYPE {name} histogram"], 0
        for edge, count in zip((*self.buckets, "+Inf"), self.counts):
            seen += count
            out.append(f'{name}_bucket{{le="{edge}"}} {seen}')
        return [*out, f"{name}_sum {self.total:.6f}", f"{name}_count {seen}"]


def render(engine, ttft: Histogram, gap: Histogram) -> str:
    s, pool, sched = engine.stats, engine.pool, engine.scheduler
    counters = {
        "prompt_tokens": s.prompt_tokens,
        "prompt_tokens_reused": s.reused_tokens,
        "output_tokens": s.output_tokens,
        "steps": s.steps,
        "preemptions": s.preemptions,
        "cache_evictions": pool.evictions,
        "draft_tokens": s.drafted_tokens,
        "draft_tokens_accepted": s.accepted_tokens,
    }
    gauges = {
        "requests_running": len(sched.running),
        "requests_waiting": len(sched.waiting),
        "cache_blocks": pool.num_blocks,
        "cache_blocks_in_use": pool.num_blocks - pool.num_free,
    }
    out = []
    for name, value in counters.items():
        out += [f"# TYPE chairlift_{name}_total counter", f"chairlift_{name}_total {value}"]
    for name, value in gauges.items():
        out += [f"# TYPE chairlift_{name} gauge", f"chairlift_{name} {value}"]
    out.append("# TYPE chairlift_requests_finished_total counter")
    for reason, n in sorted(s.finished.items()):
        out.append(f'chairlift_requests_finished_total{{reason="{reason}"}} {n}')
    out += ttft.lines("chairlift_time_to_first_token_seconds")
    out += gap.lines("chairlift_time_between_tokens_seconds")
    return "\n".join(out) + "\n"
