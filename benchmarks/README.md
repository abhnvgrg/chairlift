# Benchmarks

```bash
python -m benchmarks.run                       # all of them, about 30 minutes on two CPU cores
python -m benchmarks.run batching prefix       # some of them
```

By default the model has the shape of SmolLM2-135M and random weights. How long a forward pass takes
depends on the shape of a model and not on what it has learned, so nothing has to be downloaded.
Prompts are random tokens for the same reason. `--model` takes a real checkpoint instead.

Each benchmark answers one question.

| Name | Question |
| --- | --- |
| `batching` | Many requests are waiting. How long until everyone has an answer, one at a time, in fixed batches, and with continuous batching? |
| `load_curve` | Requests arrive at random moments. How long do people wait for the first token as it gets busier? |
| `prefix` | Every request starts with the same 512 tokens. What does remembering them save? |
| `chunking` | Four people are reading along when someone pastes 1,500 tokens. How long do they freeze? |
| `paging` | What share of a decoding step goes to collecting scattered cache blocks? |
| `operations` | How many operations does one step start on the GPU, and how long is the GPU busy with them? |

Two more need a real model, so they are scripts of their own. `benchmarks.guessing` measures what guessing
ahead saves, and `benchmarks.compare` sends the same questions through Chairlift, transformers and vLLM.

## Where the numbers in the README come from

A free Colab T4 with Qwen2.5-0.5B in half precision, 32 seats and 128 requests.
[`gpu.ipynb`](gpu.ipynb) is the notebook that made them, and `results/` has them as JSON, together with the
machine and the settings. The picture of the seats is from a smaller run with 8 seats and 32 requests, so
that single requests can be seen. `python -m benchmarks.charts` draws both pictures.

## How to read them

- Answers have between 4 and 192 tokens, most of them short and a few long, drawn from a log-normal
  distribution. That spread is what makes static batching waste time. If every answer had the same
  length, the two would be almost equal.
- Each number is the median of three runs, or in `load_curve` a percentile over three runs together.
  The guessing table and the time for transformers are from one run.
- `ttft` is the time from sending a request to its first token, `gap` the time between two tokens.
- Time in HTTP and in the tokenizer is not included. The engine is called directly.
