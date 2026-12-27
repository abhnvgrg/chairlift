import json
import random
from pathlib import Path

import pytest
import torch

from chairlift import ModelConfig, Transformer
from chairlift.kv_cache import BlockPool, KVStore
from chairlift.model import Row

from .conftest import VOCAB


def tokens(n: int, seed: int = 0) -> list[int]:
    r = random.Random(seed)
    return [r.randrange(VOCAB) for _ in range(n)]


def cache(model: Transformer, num_blocks: int = 32, block_size: int = 4):
    pool = BlockPool(num_blocks, block_size)
    return pool, KVStore(model.cfg, pool, model.dtype, model.device)


def reference(pair, prompt):
    with torch.no_grad():
        return pair.theirs(torch.tensor([prompt])).logits[0]


def test_logits_match_hugging_face(pair):
    prompt = tokens(41)
    pool, store = cache(pair.ours)
    blocks = pool.allocate(pool.blocks_for(len(prompt)))
    got = pair.ours([Row(prompt, 0, blocks, all_logits=True)], store)
    torch.testing.assert_close(got, reference(pair, prompt), atol=1e-5, rtol=0)


def test_feeding_in_pieces_gives_the_same_logits(pair):
    prompt = tokens(41, seed=1)
    pool, store = cache(pair.ours)
    blocks = pool.allocate(pool.blocks_for(len(prompt)))
    random.Random(0).shuffle(blocks)  # blocks do not have to be next to each other
    got, at = [], 0
    for n in (1, 7, 2, 16, 3, 1, 11):
        got.append(pair.ours([Row(prompt[at : at + n], at, blocks, all_logits=True)], store))
        at += n
    assert at == len(prompt)
    torch.testing.assert_close(torch.cat(got), reference(pair, prompt), atol=1e-5, rtol=0)


def test_neighbours_in_a_batch_do_not_affect_each_other(pair):
    prompts = [tokens(n, seed=n) for n in (3, 17, 1, 30)]
    pool, store = cache(pair.ours)
    rows = [Row(p, 0, pool.allocate(pool.blocks_for(len(p)))) for p in prompts]
    got = pair.ours(rows, store)
    for line, p in zip(got, prompts):
        torch.testing.assert_close(line, reference(pair, p)[-1], atol=1e-5, rtol=0)


def test_loads_a_sharded_checkpoint(pair, tmp_path):
    pair.theirs.save_pretrained(tmp_path, max_shard_size="40KB")
    assert (tmp_path / "model.safetensors.index.json").exists()
    again = Transformer.from_dir(tmp_path, dtype=torch.float64)
    for (name, a), (_, b) in zip(pair.ours.named_parameters(), again.named_parameters()):
        assert torch.equal(a, b), name


@pytest.mark.parametrize(
    "change", [{"model_type": "mamba"}, {"rope_parameters": {"rope_type": "yarn", "factor": 2}}]
)
def test_refuses_models_it_would_get_wrong(pair, change):
    raw = json.loads(Path(pair.path, "config.json").read_text())
    with pytest.raises(ValueError, match="not supported"):
        ModelConfig.from_dict({**raw, **change})
