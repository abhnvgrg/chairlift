"""Turning logits into tokens, with or without a draft to check."""

from __future__ import annotations

import math
from collections.abc import Sequence as Seq
from dataclasses import dataclass, field
from itertools import accumulate, islice

import torch
from torch import Tensor


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 0.0  # 0 means always take the most likely token
    top_k: int = 0  # 0 means no limit
    top_p: float = 1.0
    seed: int | None = None
    stop_token_ids: tuple[int, ...] = field(default=())
    ignore_eos: bool = False

    def __post_init__(self):
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0:
            raise ValueError("temperature cannot be negative")
        if self.top_k < 0:
            raise ValueError("top_k cannot be negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0


def distribution(logits: Tensor, params: Seq[SamplingParams]) -> Tensor:
    """The probabilities each token is drawn from after temperature, top-k and top-p.

    One line per draw, each with its own settings, so that a whole batch is one sort on the GPU.
    """

    def column(values: list[float]) -> Tensor:
        return torch.tensor(values, dtype=torch.float64, device=logits.device)[:, None]

    logits = logits.double() / column([p.temperature for p in params])
    if all(p.top_k == 0 and p.top_p == 1 for p in params):
        return logits.softmax(-1)
    ranked, order = logits.sort(descending=True)
    place = torch.arange(logits.shape[-1], device=logits.device)
    ranked = ranked.masked_fill(place >= column([p.top_k or math.inf for p in params]), -math.inf)
    probs = ranked.softmax(-1)
    # Keep a token if the ones ranked above it do not reach top_p yet.
    above = probs.cumsum(-1) - probs
    keep = above < column([p.top_p if p.top_p < 1 else math.inf for p in params])
    probs = torch.zeros_like(probs).scatter_(-1, order, probs * keep)
    return probs / probs.sum(-1, keepdim=True)


def uniform(rng: torch.Generator | None) -> float:
    return torch.rand((), generator=rng, dtype=torch.float64).item()


def draw(weights: Tensor, at: list[float]) -> list[int]:
    """One token per line: the first whose running total passes ``at``, a number from 0 to 1."""
    total = weights.cumsum(-1)
    goal = torch.tensor(at, dtype=total.dtype, device=total.device)[:, None] * total[:, -1:]
    return torch.searchsorted(total, goal, right=True).squeeze(-1).tolist()


def accept_greedy(best: Seq[int], draft: Seq[int]) -> list[int]:
    """Keep the draft while it equals the most likely token, then add the model's own token.

    ``best`` has one entry for the current position and one for each drafted token, so the result
    is exactly what the model would have produced one token at a time.
    """
    kept = 0
    while kept < len(draft) and draft[kept] == best[kept]:
        kept += 1
    return list(best[: kept + 1])


def accept_sampled(
    logits: Tensor,
    drafts: Seq[Seq[int]],
    params: Seq[SamplingParams],
    rngs: Seq[torch.Generator | None],
) -> list[list[int]]:
    """The same for sampling, for several requests at once. Drafting does not change the odds.

    A draft from a lookup is a distribution with all its mass on one token d. Speculative sampling
    (Leviathan et al. 2023) then says: keep d with probability p(d), otherwise draw from p with d
    removed. The two cases together give exactly p.

    ``logits`` holds each request's lines one after another, one more than it has drafted tokens.
    Random numbers come from the request's own generator, so the rest of the batch has no say.
    """
    starts = [0, *accumulate(len(d) + 1 for d in drafts)]
    probs = distribution(logits, [p for p, d in zip(params, drafts) for _ in range(len(d) + 1)])
    kept = [0] * len(drafts)
    if any(drafts):
        lines = [start + i for start, d in zip(starts, drafts) for i in range(len(d))]
        odds = iter(probs[lines, [token for d in drafts for token in d]].tolist())
        for n, (draft, rng) in enumerate(zip(drafts, rngs)):
            chances = list(islice(odds, len(draft)))
            while kept[n] < len(draft) and uniform(rng) < chances[kept[n]]:
                kept[n] += 1
            if kept[n] < len(draft):
                probs[starts[n] + kept[n], draft[kept[n]]] = 0
    last = [start + k for start, k in zip(starts, kept)]
    new = draw(probs[last], [uniform(rng) for rng in rngs])
    return [[*draft[:k], token] for draft, k, token in zip(drafts, kept, new)]


class NgramDrafter:
    """Guess the next tokens by finding the last few tokens earlier in the text.

    Costs no second model. Works when the output repeats its input: extraction, summaries, code
    edits. When nothing matches it proposes nothing and the step is an ordinary one.
    """

    def __init__(self, max_draft: int, longest: int = 3, shortest: int = 2):
        if max_draft < 1 or shortest < 1 or longest < shortest:
            raise ValueError("need max_draft >= 1 and longest >= shortest >= 1")
        self.max_draft, self.longest, self.shortest = max_draft, longest, shortest

    def propose(self, tokens: list[int], limit: int) -> list[int]:
        limit = min(limit, self.max_draft)
        if limit < 1:
            return []
        for n in range(self.longest, self.shortest - 1, -1):
            if len(tokens) <= n:
                continue
            tail = tokens[-n:]
            for i in range(len(tokens) - n - 1, -1, -1):
                if tokens[i : i + n] == tail:
                    # The copy may run past the end of the text and into itself, as in LZ77. In a
                    # loop the latest match is one lap back, and without this a one-token loop
                    # would only ever get one token ahead.
                    draft: list[int] = []
                    for j in range(i + n, i + n + limit):
                        draft.append(tokens[j] if j < len(tokens) else draft[j - len(tokens)])
                    return draft
        return []
