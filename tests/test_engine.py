"""The main promise: no scheduling trick may change what the model says."""

import random

import pytest
import torch

from chairlift import Engine, SamplingParams

from .conftest import VOCAB


def random_prompt(r: random.Random, longest: int = 40) -> list[int]:
    # Half the prompts repeat themselves, so the drafter has something to find.
    n = r.randint(1, longest)
    if r.random() < 0.5:
        unit = [r.randrange(VOCAB) for _ in range(r.randint(1, 6))]
        return (unit * n)[:n]
    return [r.randrange(VOCAB) for _ in range(n)]


def workload(seed: int):
    """Random prompts, some sharing a prefix, and random limits."""
    r = random.Random(seed)
    shared = random_prompt(r, 30)
    prompts = [
        (shared if r.random() < 0.6 else []) + random_prompt(r) for _ in range(r.randint(3, 9))
    ]
    return prompts, [SamplingParams(max_tokens=r.randint(1, 24)) for _ in prompts]


def random_engine(model, seed: int, prompts, params) -> Engine:
    """Any legal settings, down to a cache that barely fits the largest request."""
    r = random.Random(seed + 1000)
    block_size = r.choice([1, 2, 3, 4, 8, 16])
    largest = max(-(-(len(p) + s.max_tokens - 1) // block_size) for p, s in zip(prompts, params))
    max_batch = r.randint(1, 8)
    return Engine(
        model,
        block_size=block_size,
        num_blocks=largest + r.choice([0, 1, 5, 200]),
        max_batch=max_batch,
        max_step_tokens=max_batch + r.choice([1, 3, 16, 200]),
        prefix_caching=r.random() < 0.7,
        chunked=r.random() < 0.8,
        gang=r.random() < 0.2,
        draft_tokens=r.choice([0, 0, 2, 5]),
    )


def assert_nothing_leaked(engine: Engine) -> None:
    assert engine.pool.num_free == engine.pool.num_blocks
    assert not engine.scheduler.running and not engine.scheduler.waiting


def test_the_reference_models_are_worth_comparing_with(chaotic, loops):
    """If these ever become trivial, every other test in this file means nothing."""
    r = random.Random(0)
    for _ in range(5):
        prompt = [r.randrange(VOCAB) for _ in range(20)]
        other = [(prompt[0] + 1) % VOCAB, *prompt[1:]]
        assert chaotic.greedy(prompt, 20) != chaotic.greedy(other, 20), "ignores its context"
    assert 2 <= len(set(loops.greedy(loops.greedy([5, 9, 2], 200), 40))) <= 10, "does not loop"


@pytest.mark.parametrize("seed", range(60))
def test_output_never_depends_on_the_settings(pair, seed):
    prompts, params = workload(seed)
    engine = random_engine(pair.ours, seed, prompts, params)
    got = engine.generate(prompts, params)
    assert got == [pair.greedy(p, s.max_tokens) for p, s in zip(prompts, params)]
    assert_nothing_leaked(engine)


def test_requests_that_arrive_later_change_nothing(chaotic):
    r = random.Random(5)
    prompts = [random_prompt(r) for _ in range(12)]
    engine = Engine(chaotic.ours, block_size=4, num_blocks=40, max_batch=4, max_step_tokens=12)
    got: dict[str, list[int]] = {}
    pending = list(enumerate(prompts))
    while pending or engine.has_work:
        if pending and r.random() < 0.3:
            i, p = pending.pop(0)
            engine.add(str(i), p, SamplingParams(max_tokens=20))
        for o in engine.step():
            got.setdefault(o.id, []).extend(o.tokens)
    assert [got[str(i)] for i in range(12)] == [chaotic.greedy(p, 20) for p in prompts]
    assert_nothing_leaked(engine)


def test_preemption_really_happens_and_is_invisible(chaotic):
    r = random.Random(1)
    prompts = [random_prompt(r, 10) for _ in range(6)]
    engine = Engine(chaotic.ours, block_size=2, num_blocks=26, max_batch=6, max_step_tokens=64)
    got = engine.generate(prompts, SamplingParams(max_tokens=30))
    assert engine.stats.preemptions > 0
    assert got == [chaotic.greedy(p, 30) for p in prompts]


def test_a_sequence_that_was_sent_back_is_cached_again_afterwards(chaotic):
    engine = Engine(chaotic.ours, block_size=2, num_blocks=20)
    engine.add("a", [1, 2, 3, 4, 5, 6, 7], SamplingParams(max_tokens=6))
    engine.step()
    [seq] = engine.scheduler.running
    engine.scheduler._preempt(seq)
    engine.pool.release(engine.pool.allocate(20))  # someone else used the whole cache since
    assert engine.pool.num_cached == 0
    while engine.has_work:
        engine.step()
    assert len(engine.pool.lookup(seq.hash_up_to(6, 2))) == 6


def test_a_shared_prefix_is_computed_once(loops):
    prefix = [i % VOCAB for i in range(32)]
    engine = Engine(loops.ours, block_size=8, num_blocks=32)
    engine.generate([prefix + [1]], SamplingParams(max_tokens=2))
    assert engine.stats.reused_tokens == 0
    engine.generate([prefix + [2]], SamplingParams(max_tokens=2))
    assert engine.stats.reused_tokens == 32


def test_the_same_prompt_twice_still_runs_its_last_token(loops):
    prompt = [i % VOCAB for i in range(16)]
    engine = Engine(loops.ours, block_size=8, num_blocks=32)
    first = engine.generate([prompt], SamplingParams(max_tokens=5))
    second = engine.generate([prompt], SamplingParams(max_tokens=5))
    assert first == second
    assert engine.stats.reused_tokens == 8  # not 16: the block with the last token is redone


def test_a_follow_up_turn_reuses_the_previous_answer(loops):
    engine = Engine(loops.ours, block_size=4, num_blocks=64)
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    [answer] = engine.generate([prompt], SamplingParams(max_tokens=9))
    engine.generate([prompt + answer + [7]], SamplingParams(max_tokens=1))
    assert engine.stats.reused_tokens == 16


def test_drafting_saves_steps_on_repetitive_text(loops):
    # Generate until this random model falls into a loop, then hand it its own loop as a prompt.
    prompt = loops.greedy([1, 2, 3], 80)
    plain = Engine(loops.ours)
    drafted = Engine(loops.ours, draft_tokens=6)
    params = SamplingParams(max_tokens=60)
    assert plain.generate([prompt], params) == drafted.generate([prompt], params)
    assert drafted.stats.accepted_tokens > 0
    assert drafted.stats.steps < plain.stats.steps / 4


def test_cancel_frees_everything_and_leaves_the_rest_alone(chaotic):
    engine = Engine(chaotic.ours, block_size=4, num_blocks=64, max_batch=2)
    for i in range(4):
        engine.add(str(i), [i + 1] * 9, SamplingParams(max_tokens=15))
    got: dict[str, list[int]] = {"0": [], "3": []}
    for step in range(100):
        if step == 3:
            engine.cancel("1")  # running
            engine.cancel("2")  # still waiting
            engine.cancel("nobody")
        for o in engine.step():
            if o.id in got:
                got[o.id] += o.tokens
    assert got["0"] == chaotic.greedy([1] * 9, 15)
    assert got["3"] == chaotic.greedy([4] * 9, 15)
    assert_nothing_leaked(engine)


@pytest.mark.parametrize("draft_tokens", [0, 5])
def test_stops_at_a_stop_token_and_does_not_show_it(loops, draft_tokens):
    prompt = loops.greedy([1, 2, 3], 80)
    full = loops.greedy(prompt, 40)
    stop = full[25]
    cut = full.index(stop)
    engine = Engine(loops.ours, block_size=1, num_blocks=200, draft_tokens=draft_tokens)
    engine.add("a", prompt, SamplingParams(max_tokens=40, stop_token_ids=(stop,)))
    out = []
    while engine.has_work:
        out += engine.step()
    assert [t for o in out for t in o.tokens] == full[:cut]
    assert out[-1].finish_reason == "stop"
    assert_nothing_leaked(engine)
    # An accepted draft can run past the stop token. None of that may be kept for reuse.
    assert engine.pool.num_cached <= len(prompt) + cut + 1


@pytest.mark.parametrize(
    ("prompt", "max_tokens", "message"),
    [
        ([], 5, "empty"),
        ([VOCAB], 5, "vocabulary"),
        ([-1], 5, "vocabulary"),
        ([1] * 500, 13, "limit of 512"),
        ([1] * 60, 6, "cache blocks"),
    ],
)
def test_impossible_requests_are_refused(loops, prompt, max_tokens, message):
    engine = Engine(loops.ours, block_size=8, num_blocks=8)
    with pytest.raises(ValueError, match=message):
        engine.add("a", prompt, SamplingParams(max_tokens=max_tokens))
    assert not engine.has_work


def test_a_request_that_exactly_fills_the_cache_runs(loops):
    engine = Engine(loops.ours, block_size=8, num_blocks=8)
    [got] = engine.generate([[1] * 60], SamplingParams(max_tokens=5))
    assert got == loops.greedy([1] * 60, 5)


def test_a_seed_gives_the_same_answer_whoever_else_is_there(chaotic):
    params = SamplingParams(max_tokens=20, temperature=1.0, seed=7)
    alone = Engine(chaotic.ours).generate([[1, 2, 3]], params)
    r = random.Random(0)
    crowd = [random_prompt(r) for _ in range(7)]
    others = [SamplingParams(max_tokens=20, temperature=1.0) for _ in crowd]
    together = Engine(chaotic.ours, max_batch=3).generate([[1, 2, 3], *crowd], [params, *others])
    assert together[0] == alone[0]


@pytest.mark.parametrize("budget", [8, 9, 13, 50])
def test_reading_a_prompt_in_pieces_uses_no_random_numbers(chaotic, budget):
    prompt = random_prompt(random.Random(3)) * 6
    params = SamplingParams(max_tokens=20, temperature=1.0, seed=7)
    [whole] = Engine(chaotic.ours).generate([prompt], params)
    [pieces] = Engine(chaotic.ours, max_batch=4, max_step_tokens=budget).generate([prompt], params)
    assert pieces == whole


def test_runs_in_half_precision_too(loops):
    model = type(loops.ours).from_dir(loops.path, dtype=torch.bfloat16)
    engine = Engine(model)
    assert engine.store.kv[0].dtype == torch.bfloat16
    [got] = engine.generate([[1, 2, 3]], SamplingParams(max_tokens=8))
    assert len(got) == 8
