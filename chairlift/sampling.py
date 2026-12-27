"""Turning logits into tokens, with or without a draft to check."""

from __future__ import annotations

from collections.abc import Sequence as Seq
from dataclasses import dataclass, field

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


def distribution(logits: Tensor, p: SamplingParams) -> Tensor:
    """The probabilities a token is drawn from after temperature, top-k and top-p."""
    logits = logits.double() / p.temperature
    if 0 < p.top_k < logits.shape[-1]:
        floor = logits.topk(p.top_k).values[-1]
        logits = logits.masked_fill(logits < floor, float("-inf"))
    probs = logits.softmax(-1)
    if p.top_p < 1:
        ranked, order = probs.sort(descending=True)
        # Keep a token if the ones ranked above it do not reach top_p yet.
        keep = ranked.cumsum(-1) - ranked < p.top_p
        probs = torch.zeros_like(probs).scatter_(-1, order, ranked * keep)
        probs /= probs.sum()
    return probs


def draw(probs: Tensor, rng: torch.Generator | None) -> int:
    return int(torch.multinomial(probs, 1, generator=rng))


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
    logits: Tensor, draft: Seq[int], p: SamplingParams, rng: torch.Generator | None
) -> list[int]:
    """The same for sampling, without changing the distribution that tokens are drawn from.

    A draft from a lookup is a distribution with all its mass on one token d. Speculative sampling
    (Leviathan et al. 2023) then says: keep d with probability p(d), otherwise draw from p with d
    removed. The two cases together give exactly p.
    """
    out: list[int] = []
    for line, d in zip(logits, draft):
        probs = distribution(line, p)
        if torch.rand((), generator=rng).item() < probs[d].item():
            out.append(d)
            continue
        probs[d] = 0
        out.append(draw(probs / probs.sum(), rng))
        return out
    out.append(draw(distribution(logits[len(draft)], p), rng))
    return out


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
