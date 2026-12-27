import math

import pytest
import torch

from chairlift.sampling import (
    NgramDrafter,
    SamplingParams,
    accept_greedy,
    accept_sampled,
    distribution,
)

LOGITS = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0])


def odds(**settings) -> torch.Tensor:
    return distribution(LOGITS[None], [SamplingParams(**settings)])[0]


def test_top_k_keeps_k_tokens():
    p = odds(temperature=1.0, top_k=2)
    assert (p > 0).tolist() == [True, True, False, False, False]
    assert p.sum().item() == pytest.approx(1)


def test_top_p_keeps_the_smallest_set_that_reaches_p():
    plain = odds(temperature=1.0)
    p = odds(temperature=1.0, top_p=plain[:2].sum().item() + 1e-6)
    assert (p > 0).tolist() == [True, True, True, False, False]
    p = odds(temperature=1.0, top_p=0.01)
    assert (p > 0).tolist() == [True, False, False, False, False]


def test_low_temperature_approaches_greedy():
    p = odds(temperature=0.01)
    assert p[0].item() == pytest.approx(1)


@pytest.mark.parametrize(
    "bad",
    [{"max_tokens": 0}, {"temperature": -1}, {"top_p": 0}, {"top_p": 1.1}, {"top_k": -1}],
)
def test_bad_parameters_are_refused(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)


@pytest.mark.parametrize(
    ("best", "draft", "want"),
    [
        ([5], [], [5]),
        ([5, 6, 7], [5, 6], [5, 6, 7]),  # all kept, plus one
        ([5, 6, 7], [5, 9], [5, 6]),  # second is wrong, the model's own token replaces it
        ([5, 6, 7], [9, 6], [5]),
    ],
)
def test_greedy_keeps_the_part_of_the_draft_that_is_right(best, draft, want):
    assert accept_greedy(best, draft) == want


def test_lines_with_different_settings_do_not_mix():
    settings = [
        {"temperature": 1.0},
        {"temperature": 0.5, "top_k": 3},
        {"temperature": 2.0, "top_p": 0.8},
        {"temperature": 1.0, "top_k": 4, "top_p": 0.9},
    ]
    together = distribution(LOGITS.repeat(4, 1), [SamplingParams(**s) for s in settings])
    assert torch.equal(together, torch.stack([odds(**s) for s in settings]))


@pytest.mark.parametrize("settings", [{}, {"top_k": 3}, {"top_p": 0.8}])
@pytest.mark.parametrize("draft", [[], *[[d] for d in range(5)]])
def test_drafting_does_not_change_the_odds(draft, settings):
    """Whatever gets drafted, the first token must still follow the model's distribution."""
    n = 20_000
    params = SamplingParams(temperature=1.0, **settings)
    rng = torch.Generator().manual_seed(sum(draft))
    lines = LOGITS.repeat(n * (len(draft) + 1), 1)
    picked = accept_sampled(lines, [draft] * n, [params] * n, [rng] * n)
    counts = [0] * 5
    for tokens in picked:
        counts[tokens[0]] += 1
    p = odds(temperature=1.0, **settings).tolist()
    assert all(c == 0 for c, q in zip(counts, p) if q == 0)
    chi2 = sum((c - n * q) ** 2 / (n * q) for c, q in zip(counts, p) if q)
    assert chi2 < 23.5, f"p < 0.0001 for 4 degrees of freedom: {counts}"


def test_an_accepted_draft_earns_a_bonus_token():
    sure = torch.tensor([[0.0, 50.0], [50.0, 0.0], [0.0, 50.0]])
    params = SamplingParams(temperature=1.0)
    rng = torch.Generator().manual_seed(0)
    assert accept_sampled(sure, [[1, 0]], [params], [rng]) == [[1, 0, 1]]
    assert accept_sampled(sure, [[1, 1]], [params], [rng]) == [[1, 0]]  # the second is wrong


def test_drafter_continues_the_latest_match():
    d = NgramDrafter(max_draft=3, longest=2, shortest=2)
    #                 v match         v later match
    assert d.propose([1, 2, 7, 7, 7, 1, 2, 8, 9, 5, 1, 2], limit=10) == [8, 9, 5]


def test_drafter_can_copy_past_the_end_of_the_text():
    d = NgramDrafter(max_draft=5)
    assert d.propose([8, 1, 1, 1], limit=5) == [1, 1, 1, 1, 1]
    assert d.propose([1, 2, 3, 1, 2, 3], limit=5) == [1, 2, 3, 1, 2]


def test_drafter_prefers_a_longer_match():
    d = NgramDrafter(max_draft=1, longest=3, shortest=2)
    assert d.propose([4, 1, 2, 8, 0, 1, 2, 9, 4, 1, 2], limit=1) == [8]


def test_drafter_stays_quiet_without_a_match():
    d = NgramDrafter(max_draft=4)
    assert d.propose([1, 2, 3, 4, 5], limit=4) == []
    assert d.propose([1], limit=4) == []
    assert d.propose([1, 2, 1, 2, 1, 2], limit=0) == []


def test_distribution_is_exact_not_just_close():
    p = odds(temperature=2.0)
    z = sum(math.exp(x / 2) for x in LOGITS.tolist())
    assert p.tolist() == pytest.approx([math.exp(x / 2) / z for x in LOGITS.tolist()])
