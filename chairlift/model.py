"""Llama-style transformer that reads and writes a paged KV cache.

Parameter names match Hugging Face checkpoints, except that each layer's query, key and value
matrices are joined into one. Starting any operation on a GPU costs PyTorch about 20 microseconds of
CPU time, however small it is, and in a small model that adds up to more than the GPU's own work. So
the attention code prefers one large operation to several small ones.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence as Seq
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import ModelConfig
from .kv_cache import KVStore


@dataclass
class Row:
    """One sequence's share of a forward pass."""

    tokens: Seq[int]  # tokens to feed
    start: int  # position of the first one
    blocks: Seq[int]  # the sequence's block table
    all_logits: bool = False  # score every token instead of only the last


@dataclass
class Batch:
    tokens: Tensor  # [B, Q], padded with 0
    positions: Tensor  # [B, Q]
    real: Tensor  # which of the B * Q places hold a token and not padding
    write_block: Tensor  # where the keys and values of those tokens go
    write_offset: Tensor
    table: Tensor  # [B, N] block ids to read
    mask: Tensor  # [B, 1, heads per kv head * Q, N * block_size], 0 to look, -inf to look away
    pick_row: Tensor  # where to compute logits
    pick_col: Tensor

    @classmethod
    def build(
        cls, rows: Seq[Row], block_size: int, group: int, dtype: torch.dtype, device: torch.device
    ) -> Batch:
        width = max(len(r.tokens) for r in rows)
        depth = max(-(-(r.start + len(r.tokens)) // block_size) for r in rows)
        tokens, positions, real, table = [], [], [], []
        write_block, write_offset, pick_row, pick_col = [], [], [], []
        for i, r in enumerate(rows):
            n = len(r.tokens)
            pad = width - n
            pos = range(r.start, r.start + n)
            tokens.append([*r.tokens, *[0] * pad])
            # Padding points at position 0. It attends to one real token, which avoids NaN, and
            # its output is thrown away.
            positions.append([*pos, *[0] * pad])
            real += range(i * width, i * width + n)
            used = list(r.blocks[: -(-(r.start + n) // block_size)])
            table.append(used + [0] * (depth - len(used)))
            write_block += [r.blocks[p // block_size] for p in pos]
            write_offset += [p % block_size for p in pos]
            cols = range(n) if r.all_logits else (n - 1,)
            pick_row += [i] * len(cols)
            pick_col += cols

        def t(x):
            return torch.tensor(x, device=device)

        pos_t = t(positions)
        reach = torch.arange(depth * block_size, device=device)
        # A query sees its own position and everything before it. That also hides the padding in
        # the block table, which always comes later.
        visible = reach[None, None, :] <= pos_t[:, :, None]
        mask = torch.where(visible, 0.0, -math.inf).to(dtype)
        return cls(
            tokens=t(tokens),
            positions=pos_t,
            real=t(real),
            write_block=t(write_block),
            write_offset=t(write_offset),
            table=t(table),
            mask=mask.repeat(1, group, 1)[:, None],
            pick_row=t(pick_row),
            pick_col=t(pick_col),
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotary embedding: turn every pair ``(x[i], x[i + dim / 2])`` by its angle."""
    return torch.addcmul(x * cos, x.roll(x.shape[-1] // 2, dims=-1), sin)


def gather(memory: Tensor, table: Tensor) -> Tensor:
    """Copy each sequence's scattered blocks into one padded batch: ``[B, T, 2 * kv_heads, dim]``.

    This copy is the price of paging without a custom attention kernel. ``memory[table]`` would do
    the same and takes twice as long. See "What paging costs" in docs/design.md.
    """
    B, N = table.shape
    size, heads, dim = memory.shape[1:]
    return memory.index_select(0, table.flatten()).view(B, N * size, heads, dim)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.heads, self.kv_heads, self.dim = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.group = cfg.num_heads // cfg.num_kv_heads
        width = (self.heads + 2 * self.kv_heads) * self.dim
        self.qkv_proj = nn.Linear(cfg.hidden_size, width, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(self.heads * self.dim, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, b: Batch, memory: Tensor) -> Tensor:
        B, Q, _ = x.shape
        qkv = self.qkv_proj(x).view(B, Q, -1, self.dim)
        qk, v = qkv.split((self.heads + self.kv_heads, self.kv_heads), dim=2)
        q, k = rotate(qk, cos, sin).split((self.heads, self.kv_heads), dim=2)

        kv = torch.cat((k, v), dim=2).flatten(0, 1).index_select(0, b.real)
        memory[b.write_block, b.write_offset] = kv
        k, v = gather(memory, b.table).transpose(1, 2).chunk(2, dim=1)  # [B, kv_heads, T, dim]

        # Query heads in one group read the same keys and values, so line them up as extra query
        # rows instead of copying K and V once per head.
        q = q.transpose(1, 2).reshape(B, self.kv_heads, self.group * Q, self.dim)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=b.mask)
        out = out.reshape(B, self.heads, Q, self.dim).transpose(1, 2).reshape(B, Q, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, b: Batch, memory: Tensor) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, b, memory)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.lm_head.weight.dtype

    def rope(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        d = self.cfg.head_dim
        steps = torch.arange(0, d, 2, dtype=torch.float32, device=positions.device) / d
        angle = positions[..., None].float() * (1.0 / self.cfg.rope_theta**steps)
        cos, sin = angle.cos(), angle.sin()
        cos = torch.cat((cos, cos), dim=-1)[:, :, None]  # [B, Q, 1, dim]
        sin = torch.cat((-sin, sin), dim=-1)[:, :, None]
        return cos.to(self.dtype), sin.to(self.dtype)

    @torch.inference_mode()
    def forward(self, rows: Seq[Row], store: KVStore) -> Tensor:
        """Run the rows as one batch.

        Returns logits as ``[n, vocab]``: one line per row, or one per fed token for rows that
        asked for ``all_logits``, in order.
        """
        block_size = store.kv[0].shape[1]
        group = self.cfg.num_heads // self.cfg.num_kv_heads
        b = Batch.build(rows, block_size, group, self.dtype, self.device)
        cos, sin = self.rope(b.positions)
        x = self.model.embed_tokens(b.tokens)
        for layer, memory in zip(self.model.layers, store.kv):
            x = layer(x, cos, sin, b, memory)
        return self.lm_head(self.model.norm(x[b.pick_row, b.pick_col]))

    @classmethod
    def from_dir(cls, path: str | Path, dtype=torch.float32, device="cpu") -> Transformer:
        """Load a Hugging Face checkpoint folder (safetensors, one file or sharded)."""
        from safetensors.torch import load_file

        path = Path(path)
        index = path / "model.safetensors.index.json"
        if index.exists():
            files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        else:
            files = ["model.safetensors"]
        with torch.device("meta"):
            model = cls(ModelConfig.from_dir(path))
        state: dict[str, Tensor] = {}
        for f in files:
            state.update(load_file(path / f, device=str(device)))
        state = {k: v.to(dtype) for k, v in state.items()}
        for n in range(model.cfg.num_layers):
            attention = f"model.layers.{n}.self_attn."
            for kind in ("weight", "bias") if model.cfg.qkv_bias else ("weight",):
                parts = [state.pop(f"{attention}{name}_proj.{kind}") for name in "qkv"]
                state[f"{attention}qkv_proj.{kind}"] = torch.cat(parts)
        if model.cfg.tie_embeddings:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        model.load_state_dict(state, assign=True)
        if model.cfg.tie_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        return model.eval().requires_grad_(False)
