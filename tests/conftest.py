"""Tiny random models. The weights are noise, which is fine: the tests compare numbers, not prose.

Everything runs in float64 so that two ways of computing the same logits cannot disagree about
which token is the most likely one.

The size of the noise matters more than it looks. With the usual 0.02 and tied embeddings a random
model just repeats its last token, so it would agree with almost any broken cache. ``chaotic`` uses
larger weights: change one early token and everything after it changes. ``loops`` falls into short
cycles, which is what the drafter needs to have something to copy.
"""

from dataclasses import dataclass

import pytest
import torch
import transformers

from chairlift import Transformer

VOCAB = 61


@dataclass
class Pair:
    ours: Transformer
    theirs: transformers.PreTrainedModel
    path: str

    def greedy(self, prompt: list[int], n: int) -> list[int]:
        """What Hugging Face generates for this prompt."""
        ids = torch.tensor([prompt])
        out = self.theirs.generate(
            ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False
        )
        return out[0, len(prompt) :].tolist()


MODELS = {
    "chaotic": ("llama", {"tie_word_embeddings": True, "initializer_range": 0.3}),
    "loops": ("llama", {"tie_word_embeddings": False, "initializer_range": 0.02}),
    "qwen2": ("qwen2", {"tie_word_embeddings": False, "initializer_range": 0.3}),
}


def build(name: str, path) -> Pair:
    torch.manual_seed(0)
    kind, extra = MODELS[name]
    config, model = {
        "llama": (transformers.LlamaConfig, transformers.LlamaForCausalLM),
        "qwen2": (transformers.Qwen2Config, transformers.Qwen2ForCausalLM),
    }[kind]
    cfg = config(
        vocab_size=VOCAB,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=512,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
        **extra,
    )
    theirs = model(cfg).double().eval()
    theirs.save_pretrained(path)
    return Pair(Transformer.from_dir(path, dtype=torch.float64), theirs, str(path))


@pytest.fixture(scope="session", params=list(MODELS))
def pair(request, tmp_path_factory) -> Pair:
    return build(request.param, tmp_path_factory.mktemp(request.param))


@pytest.fixture(scope="session")
def loops(tmp_path_factory) -> Pair:
    return build("loops", tmp_path_factory.mktemp("loops-only"))


@pytest.fixture(scope="session")
def chaotic(tmp_path_factory) -> Pair:
    return build("chaotic", tmp_path_factory.mktemp("chaotic-only"))
