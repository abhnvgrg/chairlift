"""Paged KV cache.

The cache is cut into fixed-size blocks. A sequence owns a list of block ids, so its keys and
values can sit anywhere in memory and grow one block at a time. Full blocks are also filed under
a hash of everything up to and including them, which lets a later request with the same prefix
reuse them instead of running the model again.

``BlockPool`` does the bookkeeping and never touches a tensor. ``KVStore`` holds the tensors.
"""

from __future__ import annotations

import hashlib
from array import array
from collections import OrderedDict
from collections.abc import Iterable
from collections.abc import Sequence as Seq

import torch

from .config import ModelConfig

ROOT = b"\0" * 32


class OutOfBlocks(Exception):
    pass


def chain_hash(parent: bytes, tokens: Seq[int]) -> bytes:
    """Hash of a block given the hash of the block before it.

    Including the parent means two blocks match only if their whole prefixes match. SHA-256 keeps
    one user from crafting a prompt that collides with another user's cached block.
    """
    return hashlib.sha256(parent + array("q", tokens).tobytes()).digest()


class BlockPool:
    def __init__(self, num_blocks: int, block_size: int, prefix_caching: bool = True):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self.evictions = 0
        self._refs = [0] * num_blocks
        self._hash: list[bytes | None] = [None] * num_blocks
        self._cached: dict[bytes, int] = {}
        # Blocks nobody is using, least recently used first. One of these may still hold a cached
        # prefix. It stays findable until it is handed out again.
        self._free: OrderedDict[int, None] = OrderedDict.fromkeys(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_cached(self) -> int:
        return len(self._cached)

    def refs(self, block: int) -> int:
        return self._refs[block]

    def is_cached(self, block: int) -> bool:
        return self._hash[block] is not None

    def blocks_for(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    def lookup(self, hashes: Iterable[bytes]) -> list[int]:
        """The longest run of cached blocks that starts at the beginning of the prompt."""
        found = []
        for h in hashes:
            block = self._cached.get(h)
            if block is None:
                break
            found.append(block)
        return found

    def acquire(self, blocks: Iterable[int]) -> None:
        """Add a user to blocks that already hold data."""
        for b in blocks:
            if self._refs[b] == 0:
                del self._free[b]
            self._refs[b] += 1

    def allocate(self, n: int) -> list[int]:
        """Hand out ``n`` empty blocks, forgetting whatever they had cached."""
        if n > len(self._free):
            raise OutOfBlocks(f"need {n} blocks, {len(self._free)} free")
        out = []
        for _ in range(n):
            b, _ = self._free.popitem(last=False)
            old = self._hash[b]
            if old is not None:
                del self._cached[old]
                self._hash[b] = None
                self.evictions += 1
            self._refs[b] = 1
            out.append(b)
        return out

    def release(self, blocks: Seq[int]) -> None:
        """Drop one user from each block.

        Goes from the last block to the first, so the end of a prompt is evicted before its start:
        a shared system prompt sits at the start and is the part worth keeping. Blocks that were
        never published cannot be reused, so they go to the front of the queue.
        """
        for b in reversed(blocks):
            if self._refs[b] <= 0:
                raise RuntimeError(f"block {b} released more often than it was acquired")
            self._refs[b] -= 1
            if self._refs[b] == 0:
                self._free[b] = None
                if self._hash[b] is None:
                    self._free.move_to_end(b, last=False)

    def publish(self, block: int, h: bytes) -> None:
        """Make a full block findable by its hash.

        If another block already has this content, this one stays private and simply goes back to
        the pool when its owner is done.
        """
        if self.prefix_caching and h not in self._cached and self._hash[block] is None:
            self._cached[h] = block
            self._hash[block] = h


class KVStore:
    """Keys and values for every block: ``kv[layer][block, offset, head, head_dim]``.

    The first half of the heads are keys and the second half values. They are always written and
    read together, so they share a tensor.
    """

    def __init__(self, cfg: ModelConfig, pool: BlockPool, dtype: torch.dtype, device: torch.device):
        shape = (pool.num_blocks, pool.block_size, 2 * cfg.num_kv_heads, cfg.head_dim)
        self.kv = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_layers)]

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.kv)
