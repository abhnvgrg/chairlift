"""Text in, text out: Hugging Face tokenizer files, chat templates and streaming decode."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import tokenizers
from jinja2.sandbox import ImmutableSandboxedEnvironment

BROKEN = "\ufffd"  # what a decoder prints for half of a multi-byte character


def _fail(message: str):
    raise ValueError(message)


class Tokenizer:
    def __init__(self, path: str | Path):
        path = Path(path)
        self._tok = tokenizers.Tokenizer.from_file(str(path / "tokenizer.json"))
        config = {}
        if (path / "tokenizer_config.json").exists():
            config = json.loads((path / "tokenizer_config.json").read_text())
        template = config.get("chat_template")
        if (path / "chat_template.jinja").exists():
            template = (path / "chat_template.jinja").read_text()
        self._template = None
        if isinstance(template, str):
            # Templates come with the model, so they are other people's code. Hence the sandbox.
            env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
            env.globals["raise_exception"] = _fail
            env.globals["strftime_now"] = lambda f: datetime.now().strftime(f)
            self._template = env.from_string(template)
        self._specials = {}
        for name in ("bos_token", "eos_token"):
            token = config.get(name)
            self._specials[name] = token["content"] if isinstance(token, dict) else token or ""

    def encode(self, text: str, special: bool = True) -> list[int]:
        return self._tok.encode(text, add_special_tokens=special).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    def chat(self, messages: list[dict]) -> list[int]:
        if self._template is None:
            raise ValueError("this model has no chat template, use /v1/completions")
        text = self._template.render(
            messages=messages, add_generation_prompt=True, **self._specials
        )
        return self.encode(text, special=False)


class TextStream:
    """Turns a stream of tokens into a stream of text.

    Two things need care. One token can be half of a character, so nothing is shown until the
    text decodes cleanly. And the start of a stop string can look like normal text, so anything
    that might turn into one is held back until it is clear.
    """

    def __init__(self, tokenizer: Tokenizer, stop: list[str] | None = None):
        self._tok = tokenizer
        self._stop = [s for s in stop or [] if s]
        self._ids: list[int] = []
        self._from = 0  # decode from here, so spaces between tokens come out right
        self._done = 0  # tokens already turned into text
        self._held = ""
        self.stopped = False

    def push(self, tokens: list[int], last: bool = False) -> str:
        """Add tokens and get the text that is safe to show."""
        if self.stopped:
            return ""
        self._ids += tokens
        before = self._tok.decode(self._ids[self._from : self._done])
        after = self._tok.decode(self._ids[self._from :])
        if last or not after.endswith(BROKEN):
            self._held += after[len(before) :]
            self._from, self._done = self._done, len(self._ids)

        hits = [i for i in (self._held.find(s) for s in self._stop) if i >= 0]
        if hits:
            self.stopped = True
            text, self._held = self._held[: min(hits)], ""
            return text
        keep = 0 if last else self._undecided()
        cut = len(self._held) - keep
        text, self._held = self._held[:cut], self._held[cut:]
        return text

    def _undecided(self) -> int:
        """Length of the longest tail that is the beginning of a stop string."""
        for n in range(max(map(len, self._stop), default=1) - 1, 0, -1):
            if any(s.startswith(self._held[-n:]) for s in self._stop if len(self._held) >= n):
                return n
        return 0
