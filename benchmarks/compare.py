"""The same real questions through Chairlift, Hugging Face transformers and vLLM, on one GPU.

Run it once per system. Each needs the GPU for itself, and vLLM brings its own PyTorch, so it is
easiest to give vLLM its own environment:

    python -m benchmarks.compare chairlift
    python -m benchmarks.compare transformers
    python -m benchmarks.compare vllm

The questions come from databricks-dolly-15k. Every answer gets as many tokens as the reference
answer has, so all systems do exactly the same work.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoTokenizer

FILES = ["*.json", "*.safetensors", "*.jinja"]
Work = list[tuple[list[int], int]]  # prompt tokens, and how many to write


def questions(tok, count: int) -> Work:
    path = hf_hub_download(
        "databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset"
    )
    rows = [json.loads(line) for line in Path(path).read_text("utf-8").splitlines()]
    random.Random(0).shuffle(rows)
    work: Work = []
    for row in rows:
        message = {"role": "user", "content": f"{row['context']}\n\n{row['instruction']}".strip()}
        text = tok.apply_chat_template([message], tokenize=False, add_generation_prompt=True)
        prompt = tok(text, add_special_tokens=False)["input_ids"]
        answer = len(tok(row["response"], add_special_tokens=False)["input_ids"])
        if len(prompt) <= 1024 and 4 <= answer <= 512:
            work.append((prompt, answer))
        if len(work) == count:
            break
    return work


def chairlift(path: str, work: Work, seats: int, repeat: int) -> list[float]:
    from chairlift import Engine, SamplingParams, Transformer

    model = Transformer.from_dir(path, dtype=torch.float16, device="cuda")
    params = [SamplingParams(max_tokens=n, ignore_eos=True) for _, n in work]
    took = []
    for _ in range(repeat + 1):  # the first one warms up
        engine = Engine(model, num_blocks=4096, max_batch=seats, max_step_tokens=1024)
        start = time.perf_counter()
        engine.generate([prompt for prompt, _ in work], params)
        took.append(time.perf_counter() - start)
    return took[1:]


def transformers(path: str, work: Work, seats: int, repeat: int) -> list[float]:
    """Batches in the order the questions came, each as long as its longest answer."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16).to("cuda").eval()
    took = []
    for run in range(repeat + 1):
        todo = work if run else work[:seats]
        start = time.perf_counter()
        for i in range(0, len(todo), seats):
            batch = todo[i : i + seats]
            width = max(len(prompt) for prompt, _ in batch)
            ids = torch.tensor([[0] * (width - len(p)) + p for p, _ in batch], device="cuda")
            mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p, _ in batch])
            most = max(n for _, n in batch)
            model.generate(
                ids,
                attention_mask=mask.to("cuda"),
                max_new_tokens=most,
                min_new_tokens=most,
                do_sample=False,
                pad_token_id=0,
            )
        torch.cuda.synchronize()
        took.append(time.perf_counter() - start)
    return took[1:]


def vllm(path: str, work: Work, seats: int, repeat: int) -> list[float]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        path, dtype="half", max_num_seqs=seats, gpu_memory_utilization=0.6, max_model_len=2048
    )
    prompts = [{"prompt_token_ids": prompt} for prompt, _ in work]
    params = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True) for _, n in work]
    took = []
    for _ in range(repeat + 1):
        llm.reset_prefix_cache()
        start = time.perf_counter()
        llm.generate(prompts, params, use_tqdm=False)
        took.append(time.perf_counter() - start)
    return took[1:]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("system", choices=["chairlift", "transformers", "vllm"])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--seats", type=int, default=32, help="largest batch")
    p.add_argument("--count", type=int, default=256, help="number of questions")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--save", default="benchmarks/results/compare.json")
    args = p.parse_args()

    path = snapshot_download(args.model, allow_patterns=FILES)
    work = questions(AutoTokenizer.from_pretrained(path), args.count)
    tokens = sum(n for _, n in work)
    took = globals()[args.system](path, work, args.seats, args.repeat)
    seconds = statistics.median(took)
    result = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "batch": args.seats,
        "questions": len(work),
        "prompt_tokens": sum(len(prompt) for prompt, _ in work),
        "output_tokens": tokens,
        "seconds": round(seconds, 2),
        "all_runs": [round(t, 2) for t in took],
        "output_tokens_per_second": round(tokens / seconds, 1),
    }
    print(json.dumps(result, indent=2))
    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    everything = json.loads(save.read_text()) if save.exists() else {}
    everything[f"{args.system}, batch {args.seats}"] = result
    save.write_text(json.dumps(everything, indent=2) + "\n")


if __name__ == "__main__":
    main()
