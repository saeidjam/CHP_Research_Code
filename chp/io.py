from __future__ import annotations

import gzip
import io
import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable, Iterator

from .schema import Exemplar, ReferenceFact, Task, ERROR_FORMS


def stable_hash(*parts: Any, n: int = 24) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:n]


def _open(path: Path, mode: str, gz: bool | None = None):
    gz = path.suffix == ".gz" if gz is None else gz
    if not gz:
        return open(path, mode, encoding="utf-8")
    if mode == "w":
        return io.TextIOWrapper(gzip.GzipFile(filename=str(path), mode="wb", mtime=0), encoding="utf-8")
    return gzip.open(path, "rt", encoding="utf-8")


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with _open(Path(path), "r") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with _open(tmp, "w", gz=path.suffix == ".gz") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=_default) + "\n")
            n += 1
    tmp.replace(path)
    return n


def append_jsonl(path: str | Path, row: dict[str, Any], lock: threading.Lock | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, default=_default) + "\n"
    if lock:
        with lock, open(path, "a", encoding="utf-8") as f:
            f.write(line)
    else:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)


def _default(o: Any) -> Any:
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "value"):
        return o.value
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def load_tasks(data_dir: Path) -> list[Task]:
    return [Task(id=r["id"], domain=r["domain"], question=r["question"]) for r in read_jsonl(data_dir / "tasks.jsonl")]


def load_facts(data_dir: Path) -> dict[str, list[ReferenceFact]]:
    out: dict[str, list[ReferenceFact]] = {}
    for r in read_jsonl(data_dir / "reference_facts.jsonl"):
        out.setdefault(r["domain"], []).append(ReferenceFact(id=r["id"], domain=r["domain"], text=r["text"]))
    return out


def load_exemplars(data_dir: Path) -> dict[str, list[Exemplar]]:
    out: dict[str, list[Exemplar]] = {}
    for r in read_jsonl(data_dir / "error_exemplars.jsonl"):
        if r["form"] not in ERROR_FORMS:
            raise ValueError(f"unknown error form {r['form']!r} in {r['id']}")
        out.setdefault(r["domain"], []).append(Exemplar(id=r["id"], domain=r["domain"], text=r["text"], form=r["form"]))
    return out


def validate_resources(tasks: list[Task], facts: dict[str, list[ReferenceFact]],
                       exemplars: dict[str, list[Exemplar]]) -> dict[str, Any]:
    domains = sorted({t.domain for t in tasks})
    problems = []
    for d in domains:
        if d not in facts or not facts[d]:
            problems.append(f"no reference facts for {d}")
        if d not in exemplars or not exemplars[d]:
            problems.append(f"no error exemplars for {d}")
    ids = [t.id for t in tasks]
    if len(ids) != len(set(ids)):
        problems.append("duplicate task ids")
    if problems:
        raise ValueError("; ".join(problems))
    return {
        "domains": len(domains),
        "tasks": len(tasks),
        "tasks_per_domain": {d: sum(t.domain == d for t in tasks) for d in domains},
        "facts": sum(len(v) for v in facts.values()),
        "exemplars": sum(len(v) for v in exemplars.values()),
    }


class KVCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self._conn() as c:
            c.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL)")

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=60, isolation_level=None)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    def get(self, key: str) -> Any | None:
        row = self._conn().execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        self._conn().execute("INSERT OR REPLACE INTO kv (k, v) VALUES (?, ?)", (key, json.dumps(value, default=_default)))
