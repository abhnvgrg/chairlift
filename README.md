# Chairlift

A small server for language models, written from scratch in PyTorch. It answers many people at once
with the same ideas vLLM is built on: continuous batching, a paged KV cache, prefix caching and
speculative decoding. The whole thing is about 1,800 lines of Python, short enough to read in an
afternoon.

![The same 32 requests with fixed batches and with continuous batching](docs/seats.svg)

A chairlift does not wait for a group to finish before it lets the next one on. As soon as a chair is
free, somebody sits down. Continuous batching does that with the seats in a batch: when one answer is
done, the next request takes its place in the very next step.

## Try it

```bash
pip install git+https://github.com/abhnvgrg/chairlift
chairlift serve HuggingFaceTB/SmolLM2-135M-Instruct
```

Open http://127.0.0.1:8000 and press **Send 12 at once** to watch requests get on and off, and the cache
fill up. Or use it from code. It speaks the OpenAI API:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name three planets."}], "max_tokens": 40, "stream": true}'
```

Any Llama or Qwen2 model from Hugging Face with standard rotary embeddings works, on a CPU or with
`--device cuda --dtype float16` on a GPU. SmolLM2-135M is tiny, so expect quick answers, not good ones.

## How fast is it?

256 real questions on one Tesla T4, the GPU that Google Colab gives away for free, with Qwen2.5-0.5B in
half precision and at most 32 questions at a time:

| | Time | Tokens per second |
| --- | --- | --- |
| Hugging Face transformers | 104.5 s | 187 |
| **Chairlift** | **20.7 s** | **944** |
| vLLM | 10.7 s | 1,832 |

[Where the time goes, and why vLLM is still faster](docs/design.md#where-the-time-goes-on-a-gpu).

What each part is worth on the same GPU:

| Part | What was measured | Without | With |
| --- | --- | --- | --- |
| Continuous batching | 128 requests at once, 32 seats: time until all have an answer | 14.2 s in fixed batches, 111.7 s one at a time | 6.9&nbsp;s |
| Prefix caching | 512 tokens of shared instructions: median wait for the first token | 69&nbsp;ms | 20&nbsp;ms |
| Prompts in pieces | A 1,500-token document arrives: longest pause for the others | 106&nbsp;ms | 37&nbsp;ms |
| Guessing ahead | 64 questions about a given text, 8 seats: time until all have an answer | 16.6&nbsp;s | 11.1&nbsp;s |

When requests keep coming, up to 16 a second, 95 of 100 still see their first token in less than a tenth of a
second:

![Wait for the first token as traffic grows](docs/load.svg)

[How these were measured, and how to run them](benchmarks/README.md), on your own machine or in
[a Colab notebook](https://colab.research.google.com/github/abhnvgrg/chairlift/blob/main/benchmarks/gpu.ipynb).

## How it works

Every step, a scheduler decides who gets to use the model:

1. Everyone who is in the middle of an answer writes one token, all in one batch.
2. The rest of the step's token budget goes to reading prompts, in pieces, so a long document cannot
   freeze everybody else.
3. Free seats go to whoever is next in line.

Keys and values live in blocks of 16 tokens that can lie anywhere in memory. A full block is filed under
a hash of everything up to that point, so the next prompt that starts the same way finds it and skips
that part. When memory runs out, the newest request gives up its seat and comes back later.

[docs/design.md](docs/design.md) explains each part, what it costs, and where vLLM does better. Or
[watch a recorded run](https://abhnvgrg.vercel.app/chairlift/) with 24 questions and eight seats.

| File | What it does |
| --- | --- |
| [`engine.py`](chairlift/engine.py) | The loop: plan a step, run the model, hand out tokens |
| [`scheduler.py`](chairlift/scheduler.py) | Who runs next, with how many tokens, and who has to make room |
| [`kv_cache.py`](chairlift/kv_cache.py) | Blocks, reference counts, prefix hashes |
| [`model.py`](chairlift/model.py) | A Llama and Qwen2 transformer that reads and writes those blocks |
| [`sampling.py`](chairlift/sampling.py) | Temperature, top-k, top-p, and checking guessed tokens |
| [`worker.py`](chairlift/worker.py), [`server.py`](chairlift/server.py) | One thread for the engine, and the HTTP API in front of it |

## Is it right?

None of these tricks may change an answer, only how soon it arrives. So the tests run random mixes of
requests under random settings, including a cache that is far too small, and compare every answer with
Hugging Face `transformers` token for token.

```bash
pip install -e ".[dev]"
pytest -q
```

## What it does not do

It is for learning and for small models, not for production. There is no support for several GPUs or
quantized weights, new prompts take a pass of their own, and there is no fairness between users beyond
first come, first served.

MIT licensed.
