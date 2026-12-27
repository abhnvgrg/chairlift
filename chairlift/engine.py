"""The loop: plan a step, run the model, turn logits into tokens, repeat."""

from __future__ import annotations

import time
from collections.abc import Sequence as Seq
from dataclasses import dataclass

import torch

from .kv_cache import BlockPool, KVStore
from .model import Row, Transformer
from .sampling import NgramDrafter, SamplingParams, accept_greedy, accept_sampled
from .scheduler import Scheduler, Sequence, Stats


@dataclass
class Output:
    id: str
    tokens: list[int]  # new since the last output for this request
    finish_reason: str | None = None  # "stop" or "length" on the last one
    reused: int = 0  # prompt tokens that came from the prefix cache
    first: bool = False  # this holds the request's first token


class Engine:
    def __init__(
        self,
        model: Transformer,
        *,
        num_blocks: int = 512,
        block_size: int = 16,
        max_batch: int = 16,
        max_step_tokens: int = 256,
        prefix_caching: bool = True,
        chunked: bool = True,
        gang: bool = False,
        draft_tokens: int = 0,
    ):
        self.model = model
        self.pool = BlockPool(num_blocks, block_size, prefix_caching)
        self.store = KVStore(model.cfg, self.pool, model.dtype, model.device)
        self.scheduler = Scheduler(
            self.pool,
            max_batch=max_batch,
            max_step_tokens=max_step_tokens,
            chunked=chunked,
            gang=gang,
            drafter=NgramDrafter(draft_tokens) if draft_tokens else None,
        )
        self._seqs: dict[str, Sequence] = {}

    def add(self, id: str, prompt: Seq[int], params: SamplingParams = SamplingParams()) -> None:
        cfg = self.model.cfg
        if id in self._seqs:
            raise ValueError(f"request id {id!r} is already in use")
        if not prompt:
            raise ValueError("the prompt is empty")
        if min(prompt) < 0 or max(prompt) >= cfg.vocab_size:
            raise ValueError("the prompt has a token outside the vocabulary")
        if len(prompt) + params.max_tokens > cfg.max_position:
            raise ValueError(
                f"{len(prompt)} prompt tokens plus {params.max_tokens} new ones is more than "
                f"the model's limit of {cfg.max_position}"
            )
        rng = None
        if not params.greedy:
            # Each request has its own generator, so what it samples does not depend on who else
            # happens to be in the batch.
            rng = torch.Generator()
            rng.manual_seed(params.seed) if params.seed is not None else rng.seed()
        seq = Sequence(id, list(prompt), len(prompt), params, arrived=time.perf_counter(), rng=rng)
        self.scheduler.add(seq)
        self._seqs[id] = seq

    def cancel(self, id: str) -> None:
        """Stop a request and free its blocks. Unknown ids are ignored."""
        seq = self._seqs.pop(id, None)
        if seq is not None:
            self.scheduler.remove(seq)

    @property
    def stats(self) -> Stats:
        return self.scheduler.stats

    @property
    def has_work(self) -> bool:
        return bool(self._seqs)

    def step(self) -> list[Output]:
        plan = self.scheduler.plan()
        if not plan:
            if self.has_work:
                raise RuntimeError("requests are waiting but none of them can run")
            return []
        self.stats.steps += 1
        out: list[Output] = []

        if plan.decode:
            rows = [
                Row([seq.tokens[-1], *draft], seq.computed, seq.blocks, all_logits=True)
                for seq, draft in plan.decode
            ]
            chosen = self._choose(self.model(rows, self.store), plan.decode)
            for (seq, draft), new in zip(plan.decode, chosen):
                self.stats.drafted_tokens += len(draft)
                self.stats.accepted_tokens += len(new) - 1
                # Fed: the previous token plus the drafts. Valid: the previous token plus the
                # drafts we kept, which is len(new). Entries after that are simply overwritten.
                seq.computed += len(new)
                out.append(self._emit(seq, new))

        if plan.prefill:
            rows = [
                Row(seq.tokens[seq.computed : seq.computed + n], seq.computed, seq.blocks)
                for seq, n in plan.prefill
            ]
            logits = self.model(rows, self.store)
            done = []
            for i, (seq, n) in enumerate(plan.prefill):
                seq.computed += n
                if seq.remaining:
                    self._publish(seq)
                else:
                    done.append((i, seq))
            if done:
                chosen = self._choose(logits[[i for i, _ in done]], [(seq, []) for _, seq in done])
                out += [self._emit(seq, new) for (_, seq), new in zip(done, chosen)]
        return out

    def _choose(
        self, logits: torch.Tensor, who: Seq[tuple[Sequence, list[int]]]
    ) -> list[list[int]]:
        """New tokens for each sequence: the drafted ones that hold up, and one more.

        ``logits`` has a line for every token that was fed, sequence after sequence.
        """
        new: list[list[int]] = [[] for _ in who]
        lines, at = [], 0
        for _, draft in who:
            lines.append(range(at, at + len(draft) + 1))
            at += len(draft) + 1

        greedy = [i for i, (seq, _) in enumerate(who) if seq.params.greedy]
        if greedy:
            best = logits.argmax(-1).tolist()
            for i in greedy:
                new[i] = accept_greedy([best[n] for n in lines[i]], who[i][1])

        sampled = [i for i, (seq, _) in enumerate(who) if not seq.params.greedy]
        if sampled:
            seqs, drafts = zip(*[who[i] for i in sampled])
            picked = accept_sampled(
                logits[[n for i in sampled for n in lines[i]]],
                drafts,
                [seq.params for seq in seqs],
                [seq.rng for seq in seqs],
            )
            for i, tokens in zip(sampled, picked):
                new[i] = tokens
        return new

    def _emit(self, seq: Sequence, new: list[int]) -> Output:
        stops = seq.params.stop_token_ids
        if not seq.params.ignore_eos:
            stops += self.model.cfg.eos_token_ids
        shown: list[int] = []
        reason = None
        first = seq.num_output == 0
        for token in new:
            seq.tokens.append(token)
            if token in stops:
                reason = "stop"
                break
            shown.append(token)
            if seq.num_output >= seq.params.max_tokens:
                reason = "length"
                break
        # Stopping inside an accepted draft leaves cache entries past the end of the text.
        seq.computed = min(seq.computed, len(seq.tokens))
        self._publish(seq)
        self.stats.output_tokens += len(shown)
        if reason:
            self.stats.finished[reason] = self.stats.finished.get(reason, 0) + 1
            self.scheduler.remove(seq)
            del self._seqs[seq.id]
        return Output(seq.id, shown, reason, seq.reused, first)

    def _publish(self, seq: Sequence) -> None:
        size = self.pool.block_size
        full = seq.computed // size
        if self.pool.prefix_caching and full > seq.published:
            hashes = seq.hash_up_to(full, size)
            for i in range(seq.published, full):
                self.pool.publish(seq.blocks[i], hashes[i])
            seq.published = full

    def generate(
        self, prompts: Seq[Seq[int]], params: SamplingParams | Seq[SamplingParams]
    ) -> list[list[int]]:
        """Run a list of prompts to completion and return their output tokens."""
        many = [params] * len(prompts) if isinstance(params, SamplingParams) else list(params)
        ids = [f"generate-{i}" for i in range(len(prompts))]
        for id, prompt, p in zip(ids, prompts, many, strict=True):
            self.add(id, prompt, p)
        result: dict[str, list[int]] = {id: [] for id in ids}
        while self.has_work:
            for o in self.step():
                result[o.id] += o.tokens
        return [result[id] for id in ids]
