from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .engine import Engine
from .model import Transformer
from .sampling import SamplingParams
from .tokenizer import TextStream, Tokenizer

FILES = ["*.json", "*.safetensors", "*.jinja"]


def find_model(name: str) -> Path:
    """A local folder, or a Hugging Face repo to download."""
    if Path(name).is_dir():
        return Path(name)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(name, allow_patterns=FILES, ignore_patterns=["onnx/*", "runs/*"]))


def build_engine(args: argparse.Namespace) -> tuple[Engine, Path]:
    path = find_model(args.model)
    dtype = getattr(torch, args.dtype)
    model = Transformer.from_dir(path, dtype=dtype, device=args.device)
    engine = Engine(
        model,
        num_blocks=args.cache_tokens // args.block_size,
        block_size=args.block_size,
        max_batch=args.max_batch,
        max_step_tokens=args.max_step_tokens,
        prefix_caching=not args.no_prefix_cache,
        draft_tokens=args.draft_tokens,
    )
    return engine, path


def serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .server import create_app
    from .worker import Worker

    engine, path = build_engine(args)
    mb = engine.store.nbytes / 1e6
    print(f"{args.model}: {engine.pool.num_blocks} cache blocks, {mb:.0f} MB")
    worker = Worker(engine, args.max_requests)
    name = path.name if Path(args.model).is_dir() else args.model
    app = create_app(worker, Tokenizer(path), name, args.max_output)
    print(f"Watch it work at http://{args.host}:{args.port}")
    # An open live page never hangs up by itself, so do not wait for it after Ctrl+C.
    uvicorn.run(
        app, host=args.host, port=args.port, log_level="warning", timeout_graceful_shutdown=2
    )


def generate(args: argparse.Namespace) -> None:
    engine, path = build_engine(args)
    tok = Tokenizer(path)
    if args.raw:
        ids = tok.encode(args.prompt)
    else:
        ids = tok.chat([{"role": "user", "content": args.prompt}])
    params = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature)
    engine.add("cli", ids, params)
    text = TextStream(tok)
    while engine.has_work:
        for o in engine.step():
            print(text.push(o.tokens, last=o.finish_reason is not None), end="", flush=True)
    print()


def main(argv: list[str] | None = None) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("model", help="folder or Hugging Face repo, Llama or Qwen2 architecture")
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    common.add_argument("--cache-tokens", type=int, default=8192, help="room in the KV cache")
    common.add_argument("--block-size", type=int, default=16)
    common.add_argument("--max-batch", type=int, default=16)
    common.add_argument("--max-step-tokens", type=int, default=256, help="budget per forward pass")
    common.add_argument("--no-prefix-cache", action="store_true")
    common.add_argument("--draft-tokens", type=int, default=0, help="speculative tokens per step")

    parser = argparse.ArgumentParser(prog="chairlift")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("serve", parents=[common], help="start the HTTP server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-output", type=int, help="most tokens one request may ask for")
    p.add_argument("--max-requests", type=int, help="answer 429 when this many are open")
    p.set_defaults(run=serve)

    p = sub.add_parser("generate", parents=[common], help="answer one prompt in the terminal")
    p.add_argument("prompt")
    p.add_argument("--raw", action="store_true", help="skip the chat template")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.0)
    p.set_defaults(run=generate)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
