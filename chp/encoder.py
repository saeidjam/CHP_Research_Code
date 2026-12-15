from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from .config import EncoderSpec


class Encoder(Protocol):
    dim: int

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...

    def encode_document(self, text: str) -> np.ndarray: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


class SentenceEncoder:
    def __init__(self, spec: EncoderSpec, cache_dir: Path | None = None):
        from sentence_transformers import SentenceTransformer
        self.spec = spec
        self.model = SentenceTransformer(spec.name, device=spec.device)
        self.tok = self.model.tokenizer
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self._mem: dict[str, np.ndarray] = {}
        self.cache_dir = cache_dir
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            f = cache_dir / f"{_slug(spec.name)}.npz"
            if f.exists():
                z = np.load(f, allow_pickle=False)
                self._mem = {k: z[k] for k in z.files}

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        keys = [_key(t) for t in texts]
        miss = sorted({(k, t) for k, t in zip(keys, texts) if k not in self._mem})
        if miss:
            emb = self.model.encode([t for _, t in miss], batch_size=self.spec.batch_size, convert_to_numpy=True,
                                    normalize_embeddings=True, show_progress_bar=False)
            for (k, _), e in zip(miss, emb):
                self._mem[k] = e.astype(np.float32)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._mem[k] for k in keys])

    def encode_document(self, text: str) -> np.ndarray:
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        w, st = self.spec.window, self.spec.stride
        if len(ids) <= w:
            chunks = [text]
        else:
            starts = list(range(0, len(ids) - w + 1, st))
            if starts[-1] + w < len(ids):
                starts.append(len(ids) - w)
            chunks = [self.tok.decode(ids[s:s + w]) for s in starts]
        return _normalize(self.encode(chunks).mean(axis=0))

    def save(self) -> None:
        if self.cache_dir is not None and self._mem:
            np.savez(self.cache_dir / f"{_slug(self.spec.name)}.npz", **self._mem)


class HashingEncoder:
    def __init__(self, dim: int = 384, window: int = 256, stride: int = 128):
        self.dim, self.window, self.stride = dim, window, stride

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        toks = re.findall(r"[a-z0-9]+", text.lower())
        grams = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        v += 0.35
        return v

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.stack([self._vec(t) for t in texts])).astype(np.float32)

    def encode_document(self, text: str) -> np.ndarray:
        toks = text.split()
        if len(toks) <= self.window:
            return self.encode([text])[0]
        starts = list(range(0, len(toks) - self.window + 1, self.stride))
        if starts[-1] + self.window < len(toks):
            starts.append(len(toks) - self.window)
        return _normalize(self.encode([" ".join(toks[s:s + self.window]) for s in starts]).mean(axis=0))


def _key(t: str) -> str:
    return hashlib.sha1(t.encode()).hexdigest()


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float64)
    return np.clip(a.astype(np.float64) @ b.astype(np.float64).T, -1.0, 1.0)
