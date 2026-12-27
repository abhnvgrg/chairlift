import random

import pytest

from chairlift.kv_cache import BlockPool
from chairlift.sampling import SamplingParams
from chairlift.scheduler import Scheduler, Sequence


def seq(name: str, n: int, max_tokens: int = 50) -> Sequence:
    return Sequence(name, list(range(n)), n, SamplingParams(max_tokens=max_tokens))


def run(plan) -> None:
    """Pretend the model ran: everything fed is now cached and finished prompts get a token."""
    for s, _ in plan.decode:
        s.computed += 1
        s.tokens.append(0)
    for s, n in plan.prefill:
        s.computed += n
        if s.remaining == 0:
            s.tokens.append(0)


def names(items) -> list[str]:
    return [s.id for s, _ in items]


def test_a_long_prompt_is_cut_up_and_does_not_stop_the_others():
    sched = Scheduler(BlockPool(100, 4), max_batch=4, max_step_tokens=10)
    sched.add(seq("short", 3))
    run(sched.plan())
    sched.add(seq("long", 40))
    chunks = []
    while True:
        plan = sched.plan()
        assert "short" in names(plan.decode), "a running stream missed a step"
        if not plan.prefill:
            break
        chunks += [n for _, n in plan.prefill]
        run(plan)
    assert chunks == [9, 9, 9, 9, 4]


def test_without_chunking_the_prompt_runs_whole():
    sched = Scheduler(BlockPool(100, 4), max_batch=4, max_step_tokens=10, chunked=False)
    sched.add(seq("long", 40))
    assert [n for _, n in sched.plan().prefill] == [40]


def test_requests_join_while_others_are_running():
    sched = Scheduler(BlockPool(100, 4), max_batch=2, max_step_tokens=64)
    a, b, c = seq("a", 4), seq("b", 4), seq("c", 4)
    for s in (a, b, c):
        sched.add(s)
    run(sched.plan())
    assert sched.running == [a, b]
    sched.remove(a)
    plan = sched.plan()
    assert names(plan.decode) == ["b"] and names(plan.prefill) == ["c"]


def test_gang_mode_waits_for_the_whole_batch():
    sched = Scheduler(BlockPool(100, 4), max_batch=2, max_step_tokens=64, gang=True)
    a, b, c = seq("a", 4), seq("b", 4), seq("c", 4)
    for s in (a, b, c):
        sched.add(s)
    run(sched.plan())
    sched.remove(a)
    run(sched.plan())
    assert sched.running == [b]
    sched.remove(b)
    assert names(sched.plan().prefill) == ["c"]


def test_the_newest_sequence_is_the_one_sent_back():
    sched = Scheduler(BlockPool(6, 2, prefix_caching=False), max_batch=3, max_step_tokens=64)
    old, new = seq("old", 3, 8), seq("new", 3, 8)
    sched.add(old)
    sched.add(new)
    for _ in range(6):
        run(sched.plan())
        if new.preempted:
            break
    assert new.preempted == 1 and old.preempted == 0
    assert sched.waiting[0] is new and new.blocks == []
    assert old in sched.running


def test_a_budget_that_would_starve_prompts_is_refused():
    with pytest.raises(ValueError, match="starve"):
        Scheduler(BlockPool(10, 4), max_batch=8, max_step_tokens=8)


@pytest.mark.parametrize("seed", range(20))
def test_there_is_always_something_to_do_and_everything_finishes(seed):
    r = random.Random(seed)
    pool = BlockPool(r.randint(8, 30), 2)
    sched = Scheduler(pool, max_batch=r.randint(1, 5), max_step_tokens=r.randint(6, 40))
    todo = [seq(str(i), r.randint(1, 8), r.randint(1, 9)) for i in range(15)]
    left = len(todo)
    for _ in range(5000):
        if todo and r.random() < 0.4:
            sched.add(todo.pop())
        if not (sched.running or sched.waiting):
            if not todo:
                break
            continue
        plan = sched.plan()
        assert plan, "work is waiting but the plan is empty"
        assert len(plan.decode) + sum(n for _, n in plan.prefill) <= sched.max_step_tokens
        run(plan)
        for s in list(sched.running):
            if s.num_output >= s.params.max_tokens:
                sched.remove(s)
                left -= 1
    assert left == 0
    assert pool.num_free == pool.num_blocks
