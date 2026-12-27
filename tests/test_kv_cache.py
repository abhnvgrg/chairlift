import random

import pytest

from chairlift.kv_cache import ROOT, BlockPool, OutOfBlocks, chain_hash


def chain(tokens, size):
    out, parent = [], ROOT
    for i in range(0, len(tokens) // size * size, size):
        parent = chain_hash(parent, tokens[i : i + size])
        out.append(parent)
    return out


def store(pool: BlockPool, tokens) -> list[int]:
    """Allocate and publish blocks for these tokens, the way the engine does."""
    hashes = chain(tokens, pool.block_size)
    blocks = pool.allocate(len(hashes))
    for b, h in zip(blocks, hashes):
        pool.publish(b, h)
    return blocks


def test_same_block_after_a_different_prefix_does_not_match():
    a, b = chain([1, 2, 3, 4], 2), chain([9, 9, 3, 4], 2)
    assert a[1] != b[1]


def test_a_released_prefix_can_be_found_again():
    pool = BlockPool(8, 2)
    blocks = store(pool, [1, 2, 3, 4, 5, 6])
    pool.release(blocks)
    assert pool.num_free == 8
    hit = pool.lookup(chain([1, 2, 3, 4, 7, 7], 2))
    assert hit == blocks[:2]
    pool.acquire(hit)
    assert pool.num_free == 6


def test_shared_blocks_are_freed_only_by_the_last_user():
    pool = BlockPool(4, 2)
    blocks = store(pool, [1, 2, 3, 4])
    pool.acquire(blocks)
    pool.release(blocks)
    assert pool.num_free == 2
    pool.release(blocks)
    assert pool.num_free == 4


def test_the_end_of_a_prompt_is_evicted_before_its_start():
    pool = BlockPool(3, 2)
    hashes = chain([1, 2, 3, 4, 5, 6], 2)
    pool.release(store(pool, [1, 2, 3, 4, 5, 6]))
    pool.allocate(1)
    assert len(pool.lookup(hashes)) == 2
    pool.allocate(1)
    assert len(pool.lookup(hashes)) == 1
    assert pool.evictions == 2


def test_least_recently_used_prefix_goes_first():
    pool = BlockPool(2, 2)
    old, new = store(pool, [1, 1]), store(pool, [2, 2])
    pool.release(old)
    pool.release(new)
    pool.acquire(old)  # used again, so now it is the recent one
    pool.release(old)
    pool.allocate(1)
    assert pool.lookup(chain([1, 1], 2)) == old
    assert pool.lookup(chain([2, 2], 2)) == []


def test_unpublished_blocks_are_handed_out_before_cached_ones():
    pool = BlockPool(2, 2)
    cached, scratch = store(pool, [1, 1]), pool.allocate(1)
    pool.release(cached)
    pool.release(scratch)
    assert pool.allocate(1) == scratch
    assert pool.evictions == 0


def test_running_out_is_an_error_and_changes_nothing():
    pool = BlockPool(3, 2)
    pool.allocate(2)
    with pytest.raises(OutOfBlocks):
        pool.allocate(2)
    assert pool.num_free == 1


def test_releasing_twice_is_caught():
    pool = BlockPool(2, 2)
    blocks = pool.allocate(1)
    pool.release(blocks)
    with pytest.raises(RuntimeError, match="released more often"):
        pool.release(blocks)


@pytest.mark.parametrize("seed", range(20))
def test_random_traffic_against_a_simple_model(seed):
    """Replay random requests and compare the pool with a dictionary that cannot be wrong."""
    r = random.Random(seed)
    pool = BlockPool(12, 2)
    content: dict[int, bytes] = {}  # what each published block really holds
    users: list[list[int]] = []
    for _ in range(400):
        if users and r.random() < 0.5:
            pool.release(users.pop(r.randrange(len(users))))
        else:
            hashes = chain([r.randrange(2) for _ in range(2 * r.randint(1, 4))], 2)
            hit = pool.lookup(hashes)
            assert [content[b] for b in hit] == hashes[: len(hit)]
            pool.acquire(hit)
            if len(hashes) - len(hit) > pool.num_free:
                pool.release(hit)
                continue
            fresh = pool.allocate(len(hashes) - len(hit))
            in_use = {b for blocks in users for b in blocks}
            assert not in_use & set(fresh), "handed out a block that is still in use"
            for b, h in zip(fresh, hashes[len(hit) :]):
                content[b] = h
                pool.publish(b, h)
            users.append(hit + fresh)
        held = {b for blocks in users for b in blocks}
        assert pool.num_free == pool.num_blocks - len(held)
        for b in range(pool.num_blocks):
            assert pool.refs(b) == sum(blocks.count(b) for blocks in users)
    for blocks in users:
        pool.release(blocks)
    assert pool.num_free == pool.num_blocks
