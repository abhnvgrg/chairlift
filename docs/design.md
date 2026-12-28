# How Chairlift works

A language model writes one token at a time, and every token is a full pass through the network.
A GPU can do that pass for many people at once for little more than the cost of one: here, 15.7 ms for
one person and 16.7 ms for sixteen. So a server's job is mostly bookkeeping: keep the batch full, never
compute the same thing twice, and never let one person's request hold up everyone else's.

This page explains how each part does that, and where it stops short of a production server. All
times were measured on a Tesla T4 with Qwen2.5-0.5B in half precision, unless it says otherwise.

- [One step](#one-step)
- [Who rides next](#who-rides-next)
- [The cache is cut into blocks](#the-cache-is-cut-into-blocks)
- [Prompts that start the same way](#prompts-that-start-the-same-way)
- [What paging costs](#what-paging-costs)
- [Where the time goes on a GPU](#where-the-time-goes-on-a-gpu)
- [Running out of room](#running-out-of-room)
- [Guessing ahead](#guessing-ahead)
- [The HTTP side](#the-http-side)
- [How it is tested](#how-it-is-tested)
- [What a production server does that this one does not](#what-a-production-server-does-that-this-one-does-not)
- [Reading list](#reading-list)

## One step

`Engine.step()` is the whole server in one function:

1. The scheduler returns a plan: which sequences write a token now, and which prompts get read and
   how much of each.
2. Everyone who is writing goes through the model as one batch.
3. The pieces of prompt go through the model as a second batch.
4. New tokens go out. Whoever is finished gets off, and their blocks go back to the pool.

The next step starts with a new plan, so a seat that became free in step 4 is taken in the next
step 1. That is all continuous batching is. The older way, static batching, waits until the whole
batch has finished before anyone new gets on. `Engine(gang=True)` does it that way, so the
benchmarks can compare the two.

The difference is largest while requests keep coming. At 16 a second, 95 out of 100 got their first
token within 0.07 seconds. With fixed batches of the same size it took up to 4.9 seconds, because
whoever arrives just after a batch has started waits for all of it.

## Who rides next

Each step has a token budget (`max_step_tokens`, 256 by default). The scheduler spends it in this
order:

1. **People who are already reading an answer.** One token each. They notice a pause, so they are
   always first.
2. **Prompts that are partly read.** They get the next piece, as large as the budget allows.
3. **The line.** As long as there is budget, a free seat and enough memory, the next request gets on.

Rule 1 before rule 2 is the important part. Say four people are reading along, with a new token every
16 ms, when somebody pastes a document of 1,500 tokens:

| | Longest pause for the four readers | Wait for the document's first token |
| --- | --- | --- |
| Read in one go | 106 ms | 121 ms |
| In pieces of up to 256 tokens | 37 ms | 206 ms |
| In pieces of up to 64 tokens | 49 ms | 868 ms |

Pieces keep the reading smooth and make the document wait. Very small ones only make it wait: a step
costs the GPU about the same with 64 new tokens in it as with 256. The slower the machine, the more this
matters. On two CPU cores the document froze everybody for two seconds, and in pieces for 0.4.

The budget must be larger than the number of seats. Otherwise a full batch of writers would use all
of it and no prompt would ever be read, so the scheduler refuses that configuration.

## The cache is cut into blocks

To write token 501 the model needs the keys and values of the 500 tokens before it. Keeping them is
the difference between one token's work and 501 tokens' work, but they take room: 46 KB per token for
the 135-million-parameter model in the demo.

The simple approach reserves one long strip per request, long enough for the longest answer it may
give. Most answers are short, so most of the strip stays empty. Chairlift uses the idea from
PagedAttention instead. Memory is cut into blocks of 16 tokens, and a request holds a list of block
numbers, its block table. It takes a new block only when it has filled the last one, and the blocks
can lie anywhere.

`BlockPool` keeps the books: how many requests use each block, which blocks are free, and what each
one contains. It never touches a tensor, so its tests need no model. `KVStore` holds the tensors.

## Prompts that start the same way

Many requests start with the same instructions. Their keys and values are the same too, so reading
them once is enough.

Every full block is filed under a hash of its own 16 tokens **and the hash of the block before it**.
Two blocks therefore match only if everything from the start of the prompt matches. A new request
hashes its prompt block by block and takes blocks from the cache until the first miss.

The details that matter:

- **The last token is always computed.** Even when the whole prompt is cached, something has to
  produce the scores for the first new token. A fully cached prompt therefore still reads at least
  one token.
- **A finished request leaves its blocks behind.** They go to the end of the free list and can still
  be found there. They are wiped only when someone needs the room, least recently used first.
- **They are released back to front.** The end of a prompt is wiped before its beginning, because the
  beginning is what other prompts are likely to share.
- **Blocks that cannot be reused go to the front of the free list.** A half-full block has no hash,
  so there is no reason to keep it.
- **SHA-256, not Python's `hash`.** With a weak hash, someone could craft a prompt that lands on
  another user's block.

With 20 requests that start with the same 512 tokens, 89% of all prompt tokens came out of the cache,
and the median wait for the first token went from 69 to 20 ms.

One consequence for a shared server: a fast first token tells you that somebody recently sent the
same beginning. Chairlift does not hide that. vLLM can mix a secret salt into the hash, so that only
requests with the same salt share blocks.

## What paging costs

PyTorch's attention wants one dense tensor per batch, and the blocks are scattered. So before
attention each layer copies the blocks it needs into a padded batch. That copy is the price of
paging without writing a custom kernel. Measured with `python -m benchmarks.run paging`:

| Sequences | Tokens each | One step | Copying | Share |
| --- | --- | --- | --- | --- |
| 1 | 128 | 15.7 ms | 0.4 ms | 3% |
| 8 | 128 | 16.5 ms | 0.6 ms | 3% |
| 8 | 512 | 16.6 ms | 0.6 ms | 3% |
| 8 | 1,024 | 16.8 ms | 1.0 ms | 6% |
| 16 | 512 | 16.7 ms | 1.0 ms | 6% |

A GPU has memory bandwidth to spare, so it is cheap there. A CPU has not: with 8 sequences of 1,024
tokens the copy was about a quarter of the step, because it grows with the length of the text while
the rest of the step mostly does not. Production servers use attention kernels that read through the
block table directly.

Two things keep the copy down. `index_select` on whole blocks is about twice as fast as indexing with
a table. And grouped-query heads do not get their own copies of keys and values: the query heads of
a group are laid out as extra query rows against one shared set.

## Where the time goes on a GPU

In the first version, a step with 32 writers took 29 ms, and a step with one writer took 27. When 32
times the work costs almost nothing extra, the GPU is not the slow part. The profiler said the same:
one step started 892 operations, and the GPU needed 11 ms to do all of them. The rest of the time it
waited for the next one, because starting an operation from PyTorch costs the CPU tens of microseconds,
however small the operation is.

So the way to go faster was to do the same work in fewer pieces:

- Queries, keys and values come out of one matrix instead of three.
- Keys and values share one cache tensor, with one write and one read per layer instead of two.
- Queries and keys are rotated together, and the sign of the sine is part of the table.
- The attention mask holds numbers from the start. Given a mask of true and false, PyTorch converts it
  again in every layer.
- When every row has exactly one token there is no padding, so nothing has to be filtered out.
- Sampling is one sort for the whole batch on the GPU. It used to be one sort per request on the CPU, and
  with a vocabulary of 152,000 tokens that took longer than the model.

That left 537 operations and 21 ms a step, and the 256 questions below went from 26 to 21 seconds.
Compiling the layers with `torch.compile` was tried too, and was not faster. `python -m benchmarks.run
operations` counts them.

| 256 questions, 32 at a time | Time | Tokens per second |
| --- | --- | --- |
| Hugging Face transformers | 104.5 s | 187 |
| Chairlift | 20.7 s | 944 |
| vLLM | 10.7 s | 1,832 |

The questions are from databricks-dolly-15k, every answer gets as many tokens as the reference answer
has, and `benchmarks/compare.py` runs all three. Transformers gets fixed batches in the order the
questions came, so most seats sit empty while the longest answer of a batch is written.

vLLM is still twice as fast. Two reasons are easy to see from here. A step that lets somebody on runs
the model twice, once for the writers and once for the new prompt, and vLLM can do both in one pass. And
Chairlift starts to plan the next step only when the last one is done, so the GPU has nothing to do in
between.

## Running out of room

Requests are let in before anyone knows how long their answers will be, so the pool can run dry.
When a writer needs a block and none is free, the request that got on **last** gives up its seat. Its
blocks are released, it goes to the front of the line, and later its prompt and the text so far are
read again. Because its full blocks stay in the cache until someone overwrites them, coming back is
often mostly a cache hit.

Newest first means the oldest request can never be pushed out by a newer one. It always finishes, then
the next oldest does, so the server cannot get stuck. A request that could not fit even with the whole
pool to itself is refused when it arrives.

Nobody sees any of this in the output. A request that was sent back writes the same text as one that
was not, and the tests check that.

## Guessing ahead

With `--draft-tokens 4` the engine looks for the last two or three tokens earlier in the text, and
if it finds them, guesses that the same words will follow again. The guesses go through the model
together with the current token: one pass instead of one per token.

- **Without randomness**, a guess is kept while it equals the model's own choice. The output cannot
  change, only its speed.
- **With sampling**, a guess `d` is kept with probability `p(d)`. Otherwise a token is drawn from `p`
  with `d` removed. Added together, the two cases give exactly `p`, so the output has the same
  distribution as without guessing. This is speculative sampling (Leviathan et al.) for a draft model
  that puts all its weight on one token.

This helps when the answer repeats its input: extracting fields, summarizing, editing code. When
nothing matches there is no guess and the step is an ordinary one. Guesses only use blocks that are
free anyway, so nobody is sent back to make room for one.

Measured on 64 questions that come with a text to read, one run each:

| Guesses per step | One seat | Eight seats | Guesses kept |
| --- | --- | --- | --- |
| none | 107 s | 16.6 s | |
| up to 2 | 76 s | 12.8 s | 59% |
| up to 4 | 68 s | 12.2 s | 45% |
| up to 8 | 64 s | 11.1 s | 30% |

Most of the gain comes from the first two guesses. Later ones are often wrong, but on a GPU a wrong
guess costs little, because a pass with a few more tokens in it takes about as long.

## The HTTP side

One thread owns the engine. HTTP handlers never touch it. They leave a note in its inbox (`add`,
`cancel`, `close`) and read tokens from their own queue. There are no locks in the engine because
nothing in it is shared.

Things that are easy to get wrong here:

- **Hanging up.** When a client disconnects, its request is cancelled and its blocks are free at the
  next step. Otherwise the server would keep writing for nobody.
- **Half a character.** An emoji can be several tokens. `TextStream` holds text back until it is a
  whole character, so nobody sees `�`.
- **Stop strings that span tokens.** If the text so far could be the start of a stop string, it is held
  back until that is settled.
- **Errors before the first byte.** The first token is awaited before the response starts, so a bad
  request gets a 400 and not a 200 followed by a broken stream.
- **A crash.** If the engine thread dies, every waiting client gets an error at once, and `/health`
  turns into a 503.

## How it is tested

The cache, the scheduler and the guessing are only allowed to change how fast an answer comes, never
what it says. That gives a strong test: for 60 random combinations of settings and three different
models, a set of requests goes through Chairlift, and every answer must be the same, token for token,
as when Hugging Face `transformers` runs each request alone. The settings include tiny caches that
force requests to be sent back, blocks of a single token, and guessing switched on.

To check that the tests can fail, 13 bugs were put in on purpose, one at a time: an off-by-one in the
mask, blocks published too early, a hash without its parent, and so on. The tests caught 12. The last
one only cost speed, and it now has a test of its own.

These tests use small random models in double precision. In single precision, adding numbers in
another order can change the last digit, so two answers can differ when the model finds two tokens
almost equally likely. That is true of every server that batches.

## What a production server does that this one does not

- **Prompts in the same pass as writers.** Here they take a second forward pass in the same step.
- **Planning ahead.** The next step can be prepared while the GPU is still busy with this one.
- **Attention kernels that read blocks in place**, instead of copying them together first.
- **More than one device.** There is no tensor or pipeline parallelism.
- **Quantized weights**, and models other than Llama and Qwen2 with standard rotary embeddings.
- **Fairness.** The line is first come, first served. Nothing stops one user from filling it, apart
  from `--max-requests`.

## Reading list

- [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) introduced scheduling per step
  instead of per batch.
- [PagedAttention and vLLM](https://arxiv.org/abs/2309.06180): the cache in blocks, and what to do when
  it is full.
- [vLLM's notes on prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html): hashing
  blocks with their parents, and the order they are freed in.
- [Sarathi-Serve](https://arxiv.org/abs/2403.02310): cutting prompts into pieces so that readers do not
  stall.
- [Speculative decoding](https://arxiv.org/abs/2211.17192): why checking guesses does not change the
  distribution.
- [Prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding): guessing from the
  prompt instead of from a second model.
