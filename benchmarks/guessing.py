"""What does guessing ahead save? Needs a real model, because random text never repeats itself.

    python -m benchmarks.guessing Qwen/Qwen2.5-0.5B-Instruct --dtype float16

The questions come from databricks-dolly-15k and bring a text to read: extract something from it,
summarize it, or answer from it. Such answers copy phrases, and that is what the guesses are for.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from benchmarks.common import machine
from chairlift import Engine, SamplingParams, Transformer
from chairlift.cli import find_model
from chairlift.tokenizer import Tokenizer

KINDS = {"information_extraction", "summarization", "closed_qa"}


def questions(tok: Tokenizer, count: int) -> list[list[int]]:
    path = hf_hub_download(
        "databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset"
    )
    rows = [json.loads(line) for line in Path(path).read_text("utf-8").splitlines()]
    rows = [r for r in rows if r["category"] in KINDS and r["context"]]
    random.Random(0).shuffle(rows)
    prompts = []
    for row in rows:
        text = f"{row['context']}\n\n{row['instruction']}"
        prompt = tok.chat([{"role": "user", "content": text}])
        if len(prompt) <= 1024:
            prompts.append(prompt)
        if len(prompts) == count:
            break
    return prompts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--count", type=int, default=64, help="number of questions")
    p.add_argument("--seats", type=int, nargs="+", default=[1, 8])
    p.add_argument("--guesses", type=int, nargs="+", default=[0, 2, 4, 8])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--save", default="benchmarks/results/guessing.json")
    args = p.parse_args()

    path = find_model(args.model)
    tok = Tokenizer(path)
    model = Transformer.from_dir(path, dtype=getattr(torch, args.dtype), device=args.device)
    prompts = questions(tok, args.count)
    params = SamplingParams(max_tokens=128)
    results = {}
    for seats in args.seats:
        for guesses in args.guesses:
            runs = []
            for _ in range(args.repeat):
                engine = Engine(
                    model,
                    num_blocks=128 * seats,
                    max_batch=seats,
                    max_step_tokens=1024,
                    draft_tokens=guesses,
                    prefix_caching=False,
                )
                start = time.perf_counter()
                engine.generate(prompts, params)
                stats = engine.stats
                runs.append((time.perf_counter() - start, stats.output_tokens))
            seconds, tokens = sorted(runs)[len(runs) // 2]
            kept = stats.accepted_tokens / stats.drafted_tokens if guesses else 0.0
            result = {
                "seconds": round(seconds, 2),
                "output_tokens": tokens,
                "output_tokens_per_second": round(tokens / seconds, 1),
                "steps": stats.steps,
                "guesses_kept": round(kept, 3),
            }
            results[f"batch {seats}, up to {guesses} guesses"] = result
            print(f"batch {seats}, up to {guesses} guesses", result, flush=True)
    about = {**machine(model), "model": args.model}
    body = {"questions": len(prompts), "machine": about, "results": results}
    lengths = [len(prompt) for prompt in prompts]
    body["prompt_tokens_median"] = statistics.median(lengths)
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    Path(args.save).write_text(json.dumps(body, indent=2) + "\n")


if __name__ == "__main__":
    main()
