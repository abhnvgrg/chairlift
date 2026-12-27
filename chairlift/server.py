"""OpenAI-style HTTP API on top of the engine."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .live import LiveView
from .metrics import render
from .sampling import SamplingParams
from .tokenizer import TextStream, Tokenizer
from .worker import Busy, EngineDied, Worker


class StreamOptions(BaseModel):
    include_usage: bool = False


class Common(BaseModel):
    model: str | None = None
    temperature: float = Field(1.0, ge=0, le=2)
    top_p: float = Field(1.0, gt=0, le=1)
    top_k: int = Field(0, ge=0)
    seed: int | None = Field(None, ge=0, lt=2**63)
    stop: str | list[str] | None = None
    n: int = 1
    stream: bool = False
    stream_options: StreamOptions | None = None
    ignore_eos: bool = False


class CompletionRequest(Common):
    prompt: str | list[int]
    max_tokens: int = Field(16, ge=1)


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(Common):
    messages: list[Message] = Field(min_length=1)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)


def create_app(
    worker: Worker, tokenizer: Tokenizer, model_name: str, max_output: int | None = None
) -> FastAPI:
    """``max_output`` caps how many tokens one request may ask for."""
    engine = worker.engine
    about = {
        "model": model_name,
        "parameters": sum(p.numel() for p in engine.model.parameters()),
        "device": engine.model.device.type,
        "seats": engine.scheduler.max_batch,
        "block_size": engine.pool.block_size,
        "max_output": max_output,
    }
    live = LiveView(worker, about)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        worker.close()

    app = FastAPI(title="Chairlift", lifespan=lifespan)
    started = int(time.time())

    @app.exception_handler(EngineDied)
    async def engine_died(_: Request, e: EngineDied):
        return JSONResponse({"error": {"message": str(e), "type": "server_error"}}, 503)

    @app.exception_handler(Busy)
    async def busy(_: Request, e: Busy):
        body = {"error": {"message": str(e), "type": "rate_limit_error"}}
        return JSONResponse(body, 429, {"Retry-After": "2"})

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, e: HTTPException):
        body = {"message": e.detail, "type": "invalid_request_error"}
        return JSONResponse({"error": body}, e.status_code)

    @app.get("/health")
    async def health():
        if worker.error:
            raise EngineDied("the engine has stopped")
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(render(worker.engine, worker.ttft, worker.gap))

    @app.get("/v1/models")
    async def models():
        card = {"id": model_name, "object": "model", "created": started, "owned_by": "chairlift"}
        return {"object": "list", "data": [card]}

    @app.get("/", include_in_schema=False)
    async def live_page():
        return HTMLResponse((Path(__file__).parent / "live.html").read_text("utf-8"))

    @app.get("/events", include_in_schema=False)
    async def live_events():
        return StreamingResponse(live.events(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest, request: Request):
        prompt = tokenizer.encode(body.prompt) if isinstance(body.prompt, str) else body.prompt
        return await answer(request, body, prompt, body.max_tokens, Shape)

    @app.post("/v1/chat/completions")
    async def chat(body: ChatRequest, request: Request):
        try:
            prompt = tokenizer.chat([m.model_dump() for m in body.messages])
        except Exception as e:  # templates raise all sorts of things on odd conversations
            raise HTTPException(400, f"the chat template refused these messages: {e}") from e
        room = worker.engine.model.cfg.max_position - len(prompt)
        limit = body.max_completion_tokens or body.max_tokens or min(room, max_output or 512)
        return await answer(request, body, prompt, limit, ChatShape)

    @app.post("/together", include_in_schema=False)
    async def together(request: Request, bodies: list[ChatRequest] = Body(max_length=32)):
        """Several chats over one connection, for the live page. A browser opens at most six
        connections to a server, which is not enough to fill the lift."""
        merged: asyncio.Queue[str | None] = asyncio.Queue()

        async def one(i: int, body: ChatRequest) -> None:
            try:
                reply = await chat(body.model_copy(update={"stream": True}), request)
                async for event in reply.body_iterator:
                    merged.put_nowait(f"event: {i}\n{event}")
            except (HTTPException, Busy, EngineDied) as e:
                error = {"error": {"message": getattr(e, "detail", str(e))}}
                merged.put_nowait(f"event: {i}\ndata: {json.dumps(error)}\n\n")
            finally:
                merged.put_nowait(None)

        async def events() -> AsyncIterator[str]:
            tasks = [asyncio.create_task(one(i, body)) for i, body in enumerate(bodies)]
            try:
                left = len(tasks)
                while left:
                    event = await merged.get()
                    if event is None:
                        left -= 1
                    else:
                        yield event
            finally:
                for task in tasks:
                    task.cancel()

        return StreamingResponse(events(), media_type="text/event-stream")

    async def answer(
        request: Request, body: Common, prompt: list[int], limit: int, kind: type[Shape]
    ):
        if body.n != 1:
            raise HTTPException(400, "n must be 1")
        if max_output and limit > max_output:
            raise HTTPException(400, f"this server gives at most {max_output} tokens per request")
        params = SamplingParams(
            max_tokens=limit,
            temperature=body.temperature,
            top_p=body.top_p,
            top_k=body.top_k,
            seed=body.seed,
            ignore_eos=body.ignore_eos,
        )
        stop = [body.stop] if isinstance(body.stop, str) else body.stop
        run = Run(worker, prompt, params, TextStream(tokenizer, stop))
        parts = run.parts()
        try:
            # Pull the first piece before answering, so a bad request is a 400 and not a stream
            # that breaks after a 200.
            first = await anext(parts)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        shape = kind(run.id, model_name)

        if body.stream:
            usage = body.stream_options is not None and body.stream_options.include_usage
            events = shape.events(run, first, parts, usage)
            return StreamingResponse(events, media_type="text/event-stream")

        text = first
        async for part in parts:
            text += part
            if await request.is_disconnected():
                await parts.aclose()
                break
        return shape.whole(run, text)

    return app


class Run:
    """One request: its text as it arrives, and what it cost."""

    def __init__(self, worker: Worker, prompt: list[int], params: SamplingParams, text: TextStream):
        self.worker, self.prompt, self.params, self.text = worker, prompt, params, text
        self.id = ""  # the engine's name for it, known from the first token on
        self.output_tokens = 0
        self.reused = 0
        self.finish_reason: str | None = None

    async def parts(self) -> AsyncIterator[str]:
        stream = self.worker.stream(self.prompt, self.params)
        try:
            async for o in stream:
                self.id = o.id
                self.output_tokens += len(o.tokens)
                self.reused = o.reused
                part = self.text.push(o.tokens, last=o.finish_reason is not None)
                self.finish_reason = "stop" if self.text.stopped else o.finish_reason
                yield part
                if self.text.stopped:
                    return
        finally:
            await stream.aclose()  # cancels the request if it is still running

    @property
    def usage(self) -> dict:
        return {
            "prompt_tokens": len(self.prompt),
            "completion_tokens": self.output_tokens,
            "total_tokens": len(self.prompt) + self.output_tokens,
            "prompt_tokens_details": {"cached_tokens": self.reused},
        }


class Shape:
    """How answers are written down. This one is /v1/completions."""

    prefix, whole_type, chunk_type = "cmpl", "text_completion", "text_completion"

    def __init__(self, run_id: str, model: str):
        # The engine's own id is part of the public one, so the live page can point at the seat
        # that belongs to an answer.
        self.head = {
            "id": f"{self.prefix}-{run_id}-{uuid.uuid4().hex}",
            "created": int(time.time()),
            "model": model,
        }

    def choice(self, text: str | None, reason: str | None, streaming: bool) -> dict:
        return {"index": 0, "text": text or "", "logprobs": None, "finish_reason": reason}

    def opening(self) -> list[dict]:
        return []

    def whole(self, run: Run, text: str) -> dict:
        choice = self.choice(text, run.finish_reason, streaming=False)
        return {**self.head, "object": self.whole_type, "choices": [choice], "usage": run.usage}

    async def events(
        self, run: Run, first: str, parts: AsyncIterator[str], usage: bool
    ) -> AsyncIterator[str]:
        def event(choices: list[dict], **extra) -> str:
            body = {**self.head, "object": self.chunk_type, "choices": choices, **extra}
            return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"

        try:
            for choice in self.opening():
                yield event([choice])
            if first:
                yield event([self.choice(first, None, streaming=True)])
            async for part in parts:
                if part:
                    yield event([self.choice(part, None, streaming=True)])
            yield event([self.choice(None, run.finish_reason, streaming=True)])
            if usage:
                yield event([], usage=run.usage)
        except EngineDied as e:
            yield f"data: {json.dumps({'error': {'message': str(e), 'type': 'server_error'}})}\n\n"
        finally:
            # Runs when the client hangs up too. Shielded, because by then this task is being
            # cancelled and the engine still has to hear about it.
            await asyncio.shield(parts.aclose())
        yield "data: [DONE]\n\n"


class ChatShape(Shape):
    prefix, whole_type, chunk_type = "chatcmpl", "chat.completion", "chat.completion.chunk"

    def choice(self, text: str | None, reason: str | None, streaming: bool) -> dict:
        if streaming:
            delta = {} if text is None else {"content": text}
            return {"index": 0, "delta": delta, "finish_reason": reason}
        message = {"role": "assistant", "content": text}
        return {"index": 0, "message": message, "finish_reason": reason}

    def opening(self) -> list[dict]:
        delta = {"role": "assistant", "content": ""}
        return [{"index": 0, "delta": delta, "finish_reason": None}]
