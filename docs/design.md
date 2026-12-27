# How Chairlift works

A language model writes one token at a time, and every token is a full pass through the network.
A GPU or CPU can do that pass for many people at once for little more than the cost of one. So a
server's job is mostly bookkeeping: keep the batch full, never compute the same thing twice, and
never let one person's request hold up everyone else's.

This page explains how each part does that, and where it stops short of a production server.

- [One step](#one-step)
- [Who rides next](#who-rides-next)
- [The cache is cut into blocks](#the-cache-is-cut-into-blocks)
- [Prompts that start the same way](#prompts-that-start-the-same-way)
- [What paging costs](#what-paging-costs)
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

## Who rides next

Each step has a token budget (`max_step_tokens`, 256 by default). The scheduler spends it in this
order:

1. **People who are already reading an answer.** One token each. They notice a pause, so they are
   always first.
2. **Prompts that are partly read.** They get the next piece, as large as the budget allows.
3. **The line.** As long as there is budget, a free seat and enough memory, the next request gets on.

Rule 1 before rule 2 is the important part. Reading a 1,500-token prompt in one go takes about two
seconds on the test CPU, and in those two seconds nobody else gets a token. Cut into pieces, the
prompt takes a little longer, and the readers barely notice. The smaller the pieces, the smoother
the reading and the longer the wait for the person who sent the document. There is no setting that
is best for both. `benchmarks/` has the numbers.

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

One consequence for a shared server: a fast first token tells you that somebody recently sent the
same beginning. Chairlift does not hide that. vLLM can mix a secret salt into the hash, so that only
requests with the same salt share blocks.

## What paging costs

PyTorch's attention wants one dense tensor per batch, and the blocks are scattered. So before
attention each layer copies the blocks it needs into a padded batch. That copy is the price of
paging without writing a custom kernel. Measured with `python -m benchmarks.run paging`:

| Sequences | Tokens each | One step | Copying | Share |
| --- | --- | --- | --- | --- |
| 1 | 128 | 28 ms | 0.5 ms | 2% |
| 8 | 128 | 59 ms | 1.4 ms | 2% |
| 8 | 512 | 74 ms | 10.8 ms | 15% |
| 8 | 1,024 | 92 ms | 21.9 ms | 24% |
| 16 | 512 | 99 ms | 21.7 ms | 22% |

It is close to free for short contexts and about a quarter of the step for long ones, because the
copy grows with the length of the text while the rest of the step mostly does not. vLLM avoids it
with attention kernels that read through the block table directly.

Two things keep the copy down. `index_select` on whole blocks is about twice as fast as indexing with
a table. And grouped-query heads do not get their own copies of keys and values: the query heads of
a group are laid out as extra query rows against one shared set.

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

- **Attention kernels that read blocks in place**, instead of copying them together first.
- **Prompts in the same batch as writers.** Here they take a second forward pass in the same step.
- **More than one device.** There is no tensor or pipeline parallelism.
- **Quantized weights**, and models other than Llama and Qwen2 with standard rotary embeddings.
- **Fairness.** The line is first come, first served. Nothing stops one user from filling it, apart
  from `--max-requests`.

It has been measured on a CPU only. `--device cuda` moves the model and the cache to a GPU, but nobody
has tuned or timed that yet.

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
