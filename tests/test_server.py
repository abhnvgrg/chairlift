import asyncio
import json
import threading
import time

import httpx
import pytest
import torch
import transformers
import uvicorn
from tokenizers import Tokenizer as RawTokenizer
from tokenizers import decoders, models, pre_tokenizers, trainers

from chairlift import Engine, SamplingParams, Transformer
from chairlift.cli import main
from chairlift.server import create_app
from chairlift.tokenizer import TextStream, Tokenizer
from chairlift.worker import EngineDied, Worker

TEXT = "the lift keeps moving and riders get on and off. größe, naïve, 東京, 🚡 " * 20
CHAT = (
    "{% for m in messages %}{% if m.role == 'robot' %}{{ raise_exception('no robots') }}"
    "{% endif %}<|{{ m.role }}|>{{ m.content }}<|end|>{% endfor %}<|assistant|>"
)


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    """A complete checkpoint folder: random weights and a real byte-level tokenizer."""
    path = tmp_path_factory.mktemp("checkpoint")
    raw = RawTokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    specials = ["<|end|>", "<|user|>", "<|assistant|>", "<|system|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    raw.train_from_iterator([TEXT], trainer)
    raw.save(str(path / "tokenizer.json"))
    config = {"eos_token": "<|end|>", "chat_template": CHAT}
    (path / "tokenizer_config.json").write_text(json.dumps(config))
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=raw.get_vocab_size(),
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        eos_token_id=0,
        initializer_range=0.3,
        tie_word_embeddings=False,
    )
    transformers.LlamaForCausalLM(cfg).save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def tok(checkpoint):
    return Tokenizer(checkpoint)


@pytest.fixture
def server(checkpoint, tok):
    """The real thing on a real port, because hanging up cannot be tested without a socket."""
    engine = Engine(Transformer.from_dir(checkpoint), num_blocks=256, max_batch=4)
    worker = Worker(engine)
    app = create_app(worker, tok, "tiny", max_output=1500)
    s = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=s.run, daemon=True)
    thread.start()
    while not s.started:
        time.sleep(0.01)
    port = s.servers[0].sockets[0].getsockname()[1]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
        client.engine, client.worker = engine, worker
        yield client
    s.should_exit = True
    thread.join(timeout=10)


def body(**extra) -> dict:
    return {"prompt": "the lift", "max_tokens": 12, "temperature": 0, "ignore_eos": True, **extra}


def events(response: httpx.Response) -> list[dict]:
    lines = [x[6:] for x in response.text.split("\n\n") if x.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    return [json.loads(x) for x in lines[:-1]]


def wait_until(check, seconds=5.0):
    end = time.time() + seconds
    while not check():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def test_completion(server, tok):
    r = server.post("/v1/completions", json=body()).json()
    assert r["object"] == "text_completion" and r["model"] == "tiny"
    assert r["choices"][0]["finish_reason"] == "length"
    prompt = tok.encode("the lift")
    assert r["usage"]["prompt_tokens"] == len(prompt)
    assert r["usage"]["completion_tokens"] == 12
    params = SamplingParams(max_tokens=12, ignore_eos=True)
    [want] = Engine(server.engine.model).generate([prompt], params)
    assert r["choices"][0]["text"] == tok.decode(want)


def test_streaming_says_the_same_thing_in_pieces(server):
    whole = server.post("/v1/completions", json=body(max_tokens=60)).json()
    r = server.post(
        "/v1/completions",
        json=body(max_tokens=60, stream=True, stream_options={"include_usage": True}),
    )
    assert r.headers["content-type"].startswith("text/event-stream")
    got = events(r)
    text = "".join(c["text"] for e in got for c in e["choices"])
    assert text == whole["choices"][0]["text"]
    assert got[-1]["choices"] == [] and got[-1]["usage"]["completion_tokens"] == 60
    assert got[-2]["choices"][0]["finish_reason"] == "length"


def test_chat_uses_the_template(server, tok):
    messages = [{"role": "user", "content": "get on"}]
    r = server.post(
        "/v1/chat/completions",
        json={"messages": messages, "max_tokens": 5, "temperature": 0, "ignore_eos": True},
    ).json()
    assert r["choices"][0]["message"]["role"] == "assistant"
    ids = tok.chat(messages)
    assert tok._tok.decode(ids, skip_special_tokens=False) == "<|user|>get on<|end|><|assistant|>"
    assert r["usage"]["prompt_tokens"] == len(ids)


def test_chat_stream_starts_with_the_role(server):
    r = server.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": True},
    )
    first = events(r)[0]
    assert first["object"] == "chat.completion.chunk"
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}


def test_many_clients_at_once_get_their_own_answers(server):
    prompts = [f"rider {i} gets on" for i in range(12)]
    want = [
        server.post("/v1/completions", json=body(prompt=p, max_tokens=30)).json() for p in prompts
    ]
    got = [None] * len(prompts)

    def ask(i):
        got[i] = server.post("/v1/completions", json=body(prompt=prompts[i], max_tokens=30)).json()

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [g["choices"] for g in got] == [w["choices"] for w in want]
    assert got[3]["usage"]["prompt_tokens_details"]["cached_tokens"] >= 0


def test_a_stop_string_ends_the_answer_early(server):
    text = server.post("/v1/completions", json=body(max_tokens=60)).json()["choices"][0]["text"]
    stop = text[10:13]
    r = server.post("/v1/completions", json=body(max_tokens=60, stop=stop)).json()
    assert r["choices"][0]["text"] == text[: text.index(stop)]
    assert r["choices"][0]["finish_reason"] == "stop"
    wait_until(lambda: server.engine.pool.num_free == 256)


def test_hanging_up_cancels_the_request(server):
    with server.stream(
        "POST", "/v1/completions", json=body(max_tokens=1500, stream=True)
    ) as response:
        next(response.iter_lines())
        assert server.engine.scheduler.running
    wait_until(lambda: not server.engine.has_work)
    assert server.engine.pool.num_free == 256
    assert server.engine.stats.output_tokens < 1500


def test_giving_up_on_a_plain_request_cancels_it_too(server):
    with pytest.raises(httpx.ReadTimeout):
        server.post("/v1/completions", json=body(max_tokens=1500), timeout=0.3)
    wait_until(lambda: not server.engine.has_work)
    assert server.engine.stats.output_tokens < 1500


def test_shutting_down_does_not_leave_clients_hanging(server):
    answer = []

    def ask():
        answer.append(server.post("/v1/completions", json=body(max_tokens=1500)))

    t = threading.Thread(target=ask)
    t.start()
    wait_until(lambda: server.engine.has_work)
    server.worker.close()
    t.join(timeout=5)
    assert answer and answer[0].status_code == 503


def test_a_crash_reaches_requests_still_in_the_inbox(chaotic, monkeypatch):
    engine = Engine(chaotic.ours)
    started, fail = threading.Event(), threading.Event()

    def crash():
        started.set()
        assert fail.wait(5)
        raise RuntimeError("failed forward pass")

    monkeypatch.setattr(engine, "step", crash)
    worker = Worker(engine)

    async def ask():
        with pytest.raises(EngineDied):
            await anext(worker.stream([1, 2], SamplingParams()))

    async def run():
        first = asyncio.create_task(ask())
        assert await asyncio.to_thread(started.wait, 5)
        second = asyncio.create_task(ask())
        await asyncio.sleep(0)  # let the second request enqueue while the first is in step()
        fail.set()
        await asyncio.wait_for(asyncio.gather(first, second), timeout=5)

    try:
        asyncio.run(run())
    finally:
        fail.set()
        worker.close()


@pytest.mark.parametrize(
    ("change", "status", "message"),
    [
        ({"prompt": ""}, 400, "empty"),
        ({"prompt": [99999]}, 400, "vocabulary"),
        ({"prompt": [1] * 2000, "max_tokens": 100}, 400, "limit of 2048"),
        ({"max_tokens": 1501}, 400, "at most 1500"),
        ({"n": 2}, 400, "n must be 1"),
        ({"max_tokens": 0}, 422, None),
        ({"temperature": -1}, 422, None),
    ],
)
def test_bad_requests_get_a_reason(server, change, status, message):
    r = server.post("/v1/completions", json=body(**change))
    assert r.status_code == status
    if message:
        assert message in r.json()["error"]["message"]
    r = server.post("/v1/completions", json=body(**change, stream=True))
    assert r.status_code == status, "a bad streaming request must not start with a 200"
    assert server.post("/v1/completions", json=body()).status_code == 200


def test_a_template_that_raises_is_the_clients_problem(server):
    r = server.post(
        "/v1/chat/completions", json={"messages": [{"role": "robot", "content": "beep"}]}
    )
    assert r.status_code == 400 and "no robots" in r.json()["error"]["message"]


def test_metrics_add_up(server):
    for _ in range(2):
        server.post("/v1/completions", json=body(prompt="the lift keeps moving " * 8))
    text = server.get("/metrics").text
    values = dict(x.rsplit(" ", 1) for x in text.splitlines() if not x.startswith("#"))
    assert values["chairlift_output_tokens_total"] == "24"
    assert values['chairlift_requests_finished_total{reason="length"}'] == "2"
    assert int(values["chairlift_prompt_tokens_reused_total"]) > 0
    assert values["chairlift_time_to_first_token_seconds_count"] == "2"
    assert values["chairlift_time_between_tokens_seconds_count"] == "22"
    assert values["chairlift_cache_blocks_in_use"] == "0"


def test_when_the_engine_breaks_clients_are_told(server):
    def explode(*_):
        raise RuntimeError("boom")

    assert server.get("/health").status_code == 200
    server.engine.step = explode
    r = server.post("/v1/completions", json=body())
    assert r.status_code == 503 and "boom" in r.json()["error"]["message"]
    assert server.get("/health").status_code == 503


def test_live_page_and_feed(server):
    assert "Chairlift" in server.get("/").text
    with server.stream("GET", "/events") as r:
        lines = (x for x in r.iter_lines() if x.startswith("data: "))
        about, picture = (json.loads(next(lines).removeprefix("data: ")) for _ in range(2))
    assert about["model"] == "tiny" and about["seats"] == 4
    assert len(picture["blocks"]) == 256
    assert picture["riders"] == [] and picture["waiting"] == []


def test_the_live_feed_shows_who_is_riding(server):
    def ask():
        server.post("/v1/completions", json=body(max_tokens=300))

    with server.stream("GET", "/events") as r:
        lines = (x for x in r.iter_lines() if x.startswith("data: "))
        next(lines), next(lines)  # about the server, and the empty lift
        threads = [threading.Thread(target=ask) for _ in range(6)]
        for t in threads:
            t.start()
        for line in lines:
            picture = json.loads(line.removeprefix("data: "))
            if len(picture["riders"]) == 4 and len(picture["waiting"]) == 2:
                break
    names = {x["n"] for x in picture["riders"]}
    assert names | set(picture["waiting"]) == {1, 2, 3, 4, 5, 6}
    holders = {n for owner in picture["blocks"] if isinstance(owner, list) for n in owner}
    assert holders == names
    for t in threads:
        t.join()


def test_the_live_feed_notices_when_the_last_rider_hangs_up(server):
    with server.stream("GET", "/events") as r:
        lines = (x for x in r.iter_lines() if x.startswith("data: "))
        next(lines)  # about the server
        with server.stream("POST", "/v1/completions", json=body(max_tokens=1500, stream=True)):
            while not json.loads(next(lines).removeprefix("data: "))["riders"]:
                pass
        while json.loads(next(lines).removeprefix("data: "))["riders"]:
            pass


def test_the_id_says_which_seat_the_answer_came_from(server):
    first = server.post("/v1/completions", json=body()).json()
    r = server.post("/v1/completions", json=body(stream=True))
    assert first["id"].startswith("cmpl-req-1-")
    assert {e["id"] for e in events(r)} == {events(r)[0]["id"]}
    assert events(r)[0]["id"].startswith("cmpl-req-2-")


def test_a_full_server_says_so_instead_of_queueing(server):
    server.worker.max_requests = 2
    with (
        server.stream("POST", "/v1/completions", json=body(max_tokens=1500, stream=True)),
        server.stream("POST", "/v1/completions", json=body(max_tokens=1500, stream=True)),
    ):
        r = server.post("/v1/completions", json=body())
        assert r.status_code == 429 and "already running" in r.json()["error"]["message"]
        assert r.headers["retry-after"]
    wait_until(lambda: server.post("/v1/completions", json=body()).status_code == 200)


def chat(text: str, **extra) -> dict:
    message = {"role": "user", "content": text}
    return {"messages": [message], "max_tokens": 12, "temperature": 0, "ignore_eos": True, **extra}


def test_several_chats_can_share_a_connection(server):
    alone = server.post("/v1/chat/completions", json=chat("two")).json()
    r = server.post("/together", json=[chat("one"), chat("two"), chat("three", max_tokens=9999)])
    got = {0: [], 1: [], 2: []}
    for event in r.text.strip().split("\n\n"):
        name, data = event.split("\n")
        got[int(name.removeprefix("event: "))].append(data.removeprefix("data: "))
    assert got[0][-1] == got[1][-1] == "[DONE]"
    pieces = [json.loads(x)["choices"][0]["delta"].get("content", "") for x in got[1][:-1]]
    assert "".join(pieces) == alone["choices"][0]["message"]["content"]
    assert "at most 1500" in json.loads(got[2][0])["error"]["message"]


def test_hanging_up_cancels_all_chats_on_the_connection(server):
    many = [chat("one", max_tokens=1500) for _ in range(6)]
    with server.stream("POST", "/together", json=many) as r:
        next(r.iter_lines())
        assert server.engine.has_work
    wait_until(lambda: not server.engine.has_work)
    assert server.engine.pool.num_free == 256


def test_the_command_line_streams_an_answer(checkpoint, capsys):
    main(["generate", str(checkpoint), "the lift", "--raw", "--max-tokens", "10"])
    want = Engine(Transformer.from_dir(checkpoint)).generate(
        [Tokenizer(checkpoint).encode("the lift")], SamplingParams(max_tokens=10)
    )
    assert capsys.readouterr().out.strip() == Tokenizer(checkpoint).decode(want[0]).strip()


def test_half_a_character_is_never_shown(tok):
    ids = tok.encode("größe 東京 🚡!")
    stream = TextStream(tok)
    parts = [stream.push([i]) for i in ids]
    parts.append(stream.push([], last=True))
    assert all("\ufffd" not in p for p in parts)
    assert "".join(parts) == "größe 東京 🚡!"


def test_a_stop_string_split_over_tokens_never_leaks(tok):
    stream = TextStream(tok, stop=["moving on"])
    shown = "".join(stream.push([i]) for i in tok.encode("keeps moving and moving on now"))
    assert shown == "keeps moving and "
    assert stream.stopped
