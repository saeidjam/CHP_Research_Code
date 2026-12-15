from __future__ import annotations

import asyncio
import json
import os
import random
import re
import time
from dataclasses import asdict
from typing import Any, Protocol

from .config import Config, DecodingSpec, ModelSpec
from .io import KVCache, stable_hash
from .schema import Generation

PROVIDER_DEFAULTS = {
    "openai": (None, "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "deepinfra": ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY"),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "vllm": ("http://localhost:8000/v1", "VLLM_API_KEY"),
}

RETRYABLE = ("rate", "timeout", "temporar", "overloaded", "502", "503", "504", "529", "connection")


class Backend(Protocol):
    async def complete(self, spec: ModelSpec, messages: list[dict[str, str]], decoding: DecodingSpec,
                       json_mode: bool) -> Generation: ...


class OpenAICompatibleBackend:
    def __init__(self, timeout: float = 180.0):
        self._clients: dict[str, Any] = {}
        self.timeout = timeout

    def _client(self, spec: ModelSpec):
        from openai import AsyncOpenAI
        base, env = PROVIDER_DEFAULTS.get(spec.provider, (None, None))
        base_url = os.path.expandvars(spec.base_url) if spec.base_url else base
        key_env = spec.api_key_env or env or "OPENAI_API_KEY"
        k = f"{spec.provider}|{base_url}|{key_env}"
        if k not in self._clients:
            key = os.environ.get(key_env)
            if not key and spec.provider != "vllm":
                raise RuntimeError(f"missing API key: set {key_env}")
            self._clients[k] = AsyncOpenAI(api_key=key or "EMPTY", base_url=base_url, timeout=self.timeout, max_retries=0)
        return self._clients[k]

    async def complete(self, spec: ModelSpec, messages: list[dict[str, str]], decoding: DecodingSpec,
                       json_mode: bool) -> Generation:
        client = self._client(spec)
        kwargs: dict[str, Any] = dict(model=spec.model, messages=messages, temperature=decoding.temperature,
                                      max_tokens=decoding.max_tokens)
        if decoding.temperature > 0:
            kwargs["top_p"] = decoding.top_p
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        r = await client.chat.completions.create(**kwargs)
        dt = time.perf_counter() - t0
        u = r.usage
        return Generation(text=(r.choices[0].message.content or "").strip(), requested_model=spec.model,
                          returned_model=getattr(r, "model", None), fingerprint=getattr(r, "system_fingerprint", None),
                          latency_s=dt, input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                          output_tokens=getattr(u, "completion_tokens", 0) or 0)


class LLM:
    def __init__(self, cfg: Config, backend: Backend | None = None, cache: KVCache | None = None):
        self.cfg = cfg
        self.backend = backend or OpenAICompatibleBackend()
        self.cache = cache or KVCache(cfg.out_dir / "cache" / "llm.sqlite")
        self.sem = asyncio.Semaphore(cfg.concurrency)
        self.calls = 0
        self.cache_hits = 0

    async def chat(self, model_key: str, messages: list[dict[str, str]], *, decoding: DecodingSpec | None = None,
                   json_mode: bool = False, sample_id: str = "0", max_attempts: int = 8) -> Generation:
        spec = self.cfg.models[model_key]
        decoding = decoding or self.cfg.decoding
        key = stable_hash("chat", spec.provider, spec.model, messages, asdict(decoding), json_mode, sample_id)
        hit = self.cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return Generation(**{**hit, "cached": True})
        delay = 2.0
        for attempt in range(max_attempts):
            try:
                async with self.sem:
                    g = await self.backend.complete(spec, messages, decoding, json_mode)
                if json_mode:
                    parse_json(g.text)
                self.calls += 1
                self.cache.put(key, asdict(g))
                return g
            except Exception as e:
                msg = str(e).lower()
                fatal = not (any(t in msg for t in RETRYABLE) or isinstance(e, (ValueError, asyncio.TimeoutError)))
                if fatal or attempt == max_attempts - 1:
                    raise
                await asyncio.sleep(delay * (1 + random.random()))
                delay = min(delay * 2, 60.0)
        raise RuntimeError("unreachable")

    async def json(self, model_key: str, messages: list[dict[str, str]], **kw: Any) -> tuple[Any, Generation]:
        dec = DecodingSpec(temperature=0.0, top_p=1.0, max_tokens=kw.pop("max_tokens", 1024))
        g = await self.chat(model_key, messages, decoding=dec, json_mode=True, **kw)
        return parse_json(g.text), g


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_json(text: str) -> Any:
    t = _FENCE.sub("", text.strip())
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        for o, c in (("{", "}"), ("[", "]")):
            i, j = t.find(o), t.rfind(c)
            if 0 <= i < j:
                try:
                    return json.loads(t[i:j + 1])
                except json.JSONDecodeError:
                    continue
    raise ValueError(f"unparseable JSON: {text[:200]!r}")
