"""Record a real run of the live page, so that it can be played back without a server.

    python -m benchmarks.record Qwen/Qwen2.5-1.5B-Instruct recording.json --dtype float16

Starts a server, sends it questions like a small crowd would, and writes down every picture the
live feed sends and every piece of text the clients get, each with its time.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
from pathlib import Path

import httpx
import torch
import uvicorn

from chairlift import Engine, SamplingParams, Transformer
from chairlift.cli import find_model
from chairlift.server import create_app
from chairlift.tokenizer import Tokenizer
from chairlift.worker import Worker

QUESTIONS = [
    ("Name three planets.", 40),
    ("Tell me a short story about a lighthouse.", 200),
    ("Why is the sky blue? Answer in two sentences.", 90),
    ("What is 7 times 8?", 24),
    ("Explain what a queue is to a child.", 120),
    ("Give me one tip for better sleep.", 60),
    ("Write four lines about snow.", 70),
    ("What does a chef do all day?", 130),
    ("How do airplanes stay up?", 170),
    ("Say hello in French, Hindi and Japanese.", 40),
    ("What is a prime number? Give two examples.", 80),
    ("Describe a busy train station in the morning.", 160),
    ("Which is heavier, a kilo of iron or a kilo of feathers?", 60),
    ("Give me a name for a cat that loves water.", 30),
    ("How do I boil an egg?", 120),
    ("What is the capital of Australia?", 24),
    ("Write a polite message asking a friend to return a book.", 90),
    ("Why do leaves change color in autumn?", 140),
    ("Summarize Romeo and Juliet in one sentence.", 60),
    ("What should I check before buying a used bicycle?", 170),
    ("Turn this into a question: The shop opens at nine.", 24),
    ("How does a zip fastener work?", 110),
    ("Give me three words that rhyme with light.", 30),
    ("What is the difference between weather and climate?", 120),
]


def ask(url: str, start: float, delay: float, text: str, limit: int, out: dict) -> None:
    time.sleep(max(0.0, start + delay - time.perf_counter()))
    body = {
        "messages": [{"role": "user", "content": text}],
        "max_tokens": limit,
        "temperature": 0.7,
        "top_p": 0.9,
        "seed": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    out |= {"question": text, "asked": round(time.perf_counter() - start, 3), "parts": []}
    with httpx.stream("POST", f"{url}/v1/chat/completions", json=body, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: ") or line.endswith("[DONE]"):
                continue
            now, data = round(time.perf_counter() - start, 3), json.loads(line[6:])
            out["n"] = int(data["id"].split("-")[2])
            for choice in data["choices"]:
                if choice["delta"].get("content"):
                    out["parts"].append([now, choice["delta"]["content"]])
            if data.get("usage"):
                out |= {"usage": data["usage"], "done": now}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("model")
    p.add_argument("out")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--seats", type=int, default=8)
    p.add_argument("--cache-tokens", type=int, default=3072)
    p.add_argument("--first", type=int, default=12, help="questions that arrive together")
    p.add_argument("--gap", type=float, default=0.8, help="mean seconds between the others")
    args = p.parse_args()

    path = find_model(args.model)
    model = Transformer.from_dir(path, dtype=getattr(torch, args.dtype), device=args.device)
    engine = Engine(model, num_blocks=args.cache_tokens // 16, max_batch=args.seats)
    engine.generate([[1, 2, 3]] * args.seats, SamplingParams(max_tokens=8))  # warm up
    engine = Engine(model, num_blocks=args.cache_tokens // 16, max_batch=args.seats)
    app = create_app(Worker(engine), Tokenizer(path), args.model)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.01)
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"

    r, at = random.Random(4), 0.0
    delays = [0.0] * args.first
    for _ in QUESTIONS[args.first :]:
        at += r.expovariate(1 / args.gap)
        delays.append(1.0 + at)

    start = time.perf_counter()
    answers = [{} for _ in QUESTIONS]
    clients = [
        threading.Thread(target=ask, args=(url, start, delay + 0.5, text, limit, out))
        for delay, (text, limit), out in zip(delays, QUESTIONS, answers)
    ]
    frames, about = [], None
    with httpx.stream("GET", f"{url}/events", timeout=300) as feed:
        for c in clients:
            c.start()
        for line in feed.iter_lines():
            if not line.startswith("data: "):
                continue
            data = json.loads(line[6:])
            if about is None:
                about = data
                continue
            frames.append({"t": round(time.perf_counter() - start, 3), **data})
            if not any(c.is_alive() for c in clients) and not data["riders"]:
                break
    if args.device == "cuda":
        about["gpu"] = torch.cuda.get_device_name()
    recording = {"about": about, "frames": frames, "answers": answers}
    Path(args.out).write_text(json.dumps(recording, separators=(",", ":"), ensure_ascii=False))
    print(f"{len(frames)} pictures, {len(answers)} answers, {frames[-1]['t']} seconds")


if __name__ == "__main__":
    main()
