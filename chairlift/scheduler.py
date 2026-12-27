"""Decides, before every forward pass, which sequences take part and with how many tokens."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch

from .kv_cache import ROOT, BlockPool, chain_hash
from .sampling import NgramDrafter, SamplingParams


@dataclass(eq=False)
class Sequence:
    id: str
    tokens: list[int]  # prompt, then output
    num_prompt: int
    params: SamplingParams
    arrived: float = 0.0
    rng: torch.Generator | None = None
    blocks: list[int] = field(default_factory=list)
    computed: int = 0  # tokens whose keys and values are in the cache
    reused: int = 0  # prompt tokens the prefix cache already had on first admission
    preempted: int = 0
    published: int = 0  # full blocks already filed in the prefix cache
    hashes: list[bytes] = field(default_factory=list)  # one per full block of tokens

    @property
    def output(self) -> list[int]:
        return self.tokens[self.num_prompt :]

    @property
    def num_output(self) -> int:
        return len(self.tokens) - self.num_prompt

    @property
    def remaining(self) -> int:
        """Tokens not in the cache yet. A sequence that is generating has exactly one."""
        return len(self.tokens) - self.computed

    def hash_up_to(self, num_blocks: int, block_size: int) -> list[bytes]:
        while len(self.hashes) < num_blocks:
            i = len(self.hashes) * block_size
            parent = self.hashes[-1] if self.hashes else ROOT
            self.hashes.append(chain_hash(parent, self.tokens[i : i + block_size]))
        return self.hashes[:num_blocks]


@dataclass
class Stats:
    steps: int = 0
    prompt_tokens: int = 0  # prompt tokens of admitted requests
    reused_tokens: int = 0  # how many of those the prefix cache already had
    output_tokens: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    preemptions: int = 0
    finished: dict[str, int] = field(default_factory=dict)  # by finish reason


@dataclass
class Plan:
    decode: list[tuple[Sequence, list[int]]] = field(default_factory=list)  # with drafted tokens
    prefill: list[tuple[Sequence, int]] = field(default_factory=list)  # with chunk length

    def __bool__(self) -> bool:
        return bool(self.decode or self.prefill)


class Scheduler:
    """Continuous batching with a token budget.

    Sequences that are generating go first and cost one token each. Whatever budget is left goes
    to prompts, cut into chunks, so a long prompt cannot stall everyone else's next token.

    ``gang=True`` turns this into old-style static batching: nobody joins until the whole batch
    has finished. It exists so the benchmark can compare the two. Use it with ``chunked=False``,
    or the token budget may start a batch before all its seats are taken.
    """

    def __init__(
        self,
        pool: BlockPool,
        max_batch: int = 16,
        max_step_tokens: int = 256,
        chunked: bool = True,
        gang: bool = False,
        drafter: NgramDrafter | None = None,
    ):
        if max_batch < 1:
            raise ValueError("max_batch must be at least 1")
        if chunked and max_step_tokens <= max_batch:
            raise ValueError("max_step_tokens must be larger than max_batch, or prompts starve")
        self.pool = pool
        self.max_batch = max_batch
        self.max_step_tokens = max_step_tokens
        self.chunked = chunked
        self.gang = gang
        self.drafter = drafter
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # in order of admission
        self.stats = Stats()

    def add(self, seq: Sequence) -> None:
        # The last token is returned to the user and never fed back, so it needs no room.
        need = self.pool.blocks_for(seq.num_prompt + seq.params.max_tokens - 1)
        if need > self.pool.num_blocks:
            raise ValueError(
                f"request needs {need} cache blocks and the pool has {self.pool.num_blocks}"
            )
        self.waiting.append(seq)

    def remove(self, seq: Sequence) -> None:
        """Take a sequence out for good, whether it finished or was cancelled."""
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        self.pool.release(seq.blocks)
        seq.blocks = []

    def plan(self) -> Plan:
        plan = Plan()
        budget = self.max_step_tokens if self.chunked else float("inf")
        may_join = not (self.gang and self.running)

        # Iterate over a copy: making room can push newer sequences off the end of the list.
        ready = [
            seq
            for seq in list(self.running)
            if seq.remaining == 1 and seq in self.running and self._make_room(seq)
        ]
        plan.decode = [(seq, self._draft(seq)) for seq in ready]
        budget -= len(ready)

        for seq in self.running:
            if seq.remaining > 1 and budget > 0:
                budget -= self._chunk(seq, budget, plan)

        while may_join and self.waiting and len(self.running) < self.max_batch and budget > 0:
            seq = self.waiting[0]
            if not self._admit(seq):
                break
            self.waiting.popleft()
            self.running.append(seq)
            budget -= self._chunk(seq, budget, plan)
        return plan

    def _chunk(self, seq: Sequence, budget: float, plan: Plan) -> int:
        n = int(min(seq.remaining, budget))
        plan.prefill.append((seq, n))
        return n

    def _admit(self, seq: Sequence) -> bool:
        """Reuse what the cache already has for this prompt and reserve blocks for the rest."""
        size = self.pool.block_size
        # At least one token has to go through the model, or there are no logits to sample from.
        full = (len(seq.tokens) - 1) // size
        hit = self.pool.lookup(seq.hash_up_to(full, size)) if self.pool.prefix_caching else []
        self.pool.acquire(hit)
        # One spare token, so a sequence that just fits is not pushed out on its first step.
        want = min(self.pool.blocks_for(len(seq.tokens) + 1), self.pool.num_blocks)
        if want - len(hit) > self.pool.num_free:
            self.pool.release(hit)
            return False
        seq.blocks = hit + self.pool.allocate(want - len(hit))
        seq.computed = len(hit) * size
        if not seq.preempted:
            seq.reused = seq.computed
            self.stats.prompt_tokens += seq.num_prompt
            self.stats.reused_tokens += seq.reused
        return True

    def _make_room(self, seq: Sequence) -> bool:
        """Give ``seq`` a block for its next token, evicting newer sequences if it must."""
        while len(seq.blocks) < self.pool.blocks_for(seq.computed + 1):
            if self.pool.num_free:
                seq.blocks += self.pool.allocate(1)
                continue
            victim = self.running[-1]
            self._preempt(victim)
            if victim is seq:
                return False
        return True

    def _preempt(self, seq: Sequence) -> None:
        """Send a sequence back to the queue. Its keys and values are recomputed later.

        Full blocks stay published, so if nobody takes them the restart is mostly a cache hit.
        """
        self.running.remove(seq)
        self.pool.release(seq.blocks)
        seq.blocks = []
        seq.computed = seq.published = 0
        seq.preempted += 1
        self.stats.preemptions += 1
        self.waiting.appendleft(seq)

    def _draft(self, seq: Sequence) -> list[int]:
        """Guess ahead, but only into blocks that are free anyway."""
        if self.drafter is None:
            return []
        left = seq.params.max_tokens - seq.num_output - 1
        draft = self.drafter.propose(seq.tokens, left)
        extra = self.pool.blocks_for(seq.computed + 1 + len(draft)) - len(seq.blocks)
        if extra > 0:
            seq.blocks += self.pool.allocate(min(extra, self.pool.num_free))
        room = len(seq.blocks) * self.pool.block_size - seq.computed - 1
        return draft[:room]
