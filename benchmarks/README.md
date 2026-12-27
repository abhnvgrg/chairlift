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
| `batching` | 32 requests are waiting. How long until everyone has an answer, one at a time, in fixed batches of 8, and with continuous batching? |
| `load_curve` | Requests arrive at random moments. How long do people wait for the first token as it gets busier? |
| `prefix` | Every request starts with the same 512 tokens. What does remembering them save? |
| `chunking` | Four people are reading along when someone pastes 1,500 tokens. How long do they freeze? |
| `paging` | What share of a decoding step goes to collecting scattered cache blocks? |

The numbers behind the README are in `results/`, as JSON with the machine they were measured on.

## On a GPU

[`gpu.ipynb`](gpu.ipynb) runs everything on a free Colab T4: the check against transformers with a real
model, these benchmarks at a size that keeps a GPU busy, and `compare.py`, which sends the same 256
questions through Chairlift, transformers and vLLM.

## How to read them

- Answers have between 4 and 192 tokens, most of them short and a few long, drawn from a log-normal
  distribution. That spread is what makes static batching waste time. If every answer had the same
  length, the two would be almost equal.
- Each number is the median of three runs, or in `load_curve` a percentile over three runs together.
- `ttft` is the time from sending a request to its first token, `gap` the time between two tokens.
- Time in HTTP and in the tokenizer is not included. The engine is called directly.
