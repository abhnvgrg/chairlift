"""The same check as in test_engine.py, with a real checkpoint. Off by default, because it needs a
download:

    CHAIRLIFT_MODEL=Qwen/Qwen2.5-0.5B-Instruct pytest tests/test_real_model.py
"""

import os

import pytest
import torch

from chairlift import Engine, SamplingParams, Transformer
from chairlift.cli import find_model
from chairlift.tokenizer import Tokenizer

NAME = os.environ.get("CHAIRLIFT_MODEL")
QUESTIONS = [
    "Name three planets.",
    "Why is the sky blue?",
    "Write a haiku about snow.",
    "What is 17 times 23?",
    "Translate 'good morning' into French.",
    "List the first ten prime numbers.",
    "Explain what a hash table is in two sentences.",
    "Write a Python function that reverses a string.",
]


@pytest.mark.skipif(not NAME, reason="set CHAIRLIFT_MODEL to run this")
@pytest.mark.parametrize("draft_tokens", [0, 4])
def test_a_real_model_says_what_transformers_says(draft_tokens):
    from transformers import AutoModelForCausalLM

    path = find_model(NAME)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompts = [Tokenizer(path).chat([{"role": "user", "content": q}]) for q in QUESTIONS]
    params = SamplingParams(max_tokens=100, ignore_eos=True)

    ours = Transformer.from_dir(path, dtype=torch.float32, device=device)
    # 40 blocks are too few for eight answers, so some of them get sent back on the way.
    engine = Engine(ours, num_blocks=40, max_batch=8, draft_tokens=draft_tokens)
    got = engine.generate(prompts, params)
    assert engine.stats.preemptions

    theirs = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()
    theirs.generation_config.eos_token_id = None
    for prompt, tokens in zip(prompts, got):
        ids = torch.tensor([prompt], device=device)
        out = theirs.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=100,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=0,
        )
        assert tokens == out[0, len(prompt) :].tolist()
