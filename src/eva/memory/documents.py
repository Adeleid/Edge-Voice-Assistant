"""Opt-in local document index (ADR-030, first implementation slice).

The caller owns the file-read permission and embedding provider lifecycle.
No network client, background watcher, or conversation storage is involved.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eva.core.errors import MemoryStoreError
from eva.embedding.base import EmbeddingProvider

_MAX_FILE_BYTES = 512 * 1024
_MAX_FILES = 200
_MAX_CHUNKS = 5000
_CHUNK_CHARS = 700
_MAX_HEADING_CHARS = 120
_MAX_DIRECTORIES = 1000
_SCHEMA = """
CREATE TABLE IF NOT EXISTS source (
    path TEXT PRIMARY KEY, digest TEXT NOT NULL, model_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunk (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL REFERENCES source(path),
    heading TEXT NOT NULL, text TEXT NOT NULL, vector BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunk_path ON chunk(path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(heading, text);
"""


@dataclass(frozen=True)
class DocumentHit:
    path: str
    heading: str
    text: str
    score: float


@dataclass(frozen=True)
class IndexReport:
    indexed: int
    unchanged: int
    removed: int
    skipped: int


def chunks(text: str) -> Iterator[tuple[str, str]]:
    """Keep Markdown headings with their section; bound input to MiniLM."""
    heading = ""
    pending: list[str] = []

    def flush() -> Iterator[tuple[str, str]]:
        body = "\n".join(pending).strip()
        for start in range(0, len(body), _CHUNK_CHARS):
            part = body[start : start + _CHUNK_CHARS].strip()
            if part:
                yield heading, part

    for line in text.splitlines():
        match = re.match(r"^ {0,3}#{1,6}\s+(.+)$", line)
        if match:
            yield from flush()
            pending.clear()
            heading = match.group(1).strip()[:_MAX_HEADING_CHARS]
        else:
            pending.append(line)
    yield from flush()


def _files(root: Path) -> Iterator[Path]:
    directories = 0
    files = 0

    def on_error(error: OSError) -> None:
        raise error

    for directory, subdirs, names in root.walk(on_error=on_error):
        directories += 1
        if directories > _MAX_DIRECTORIES:
            raise MemoryStoreError("Document folder exceeds the directory limit")
        subdirs[:] = sorted(
            name
            for name in subdirs
            if not (directory / name).is_symlink() and not (directory / name).is_junction()
        )
        for name in sorted(names):
            path = directory / name
            if path.suffix.lower() not in {".md", ".markdown", ".txt"}:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            if not path.resolve().is_relative_to(root):
                continue
            files += 1
            if files > _MAX_FILES:
                raise MemoryStoreError("Document folder exceeds the file limit")
            yield path


class DocumentIndex:
    """Separate local SQLite index; text and vectors never enter turn memory."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA secure_delete=ON")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)
        except sqlite3.Error as exc:
            self._conn.close()
            raise MemoryStoreError(f"Cannot open document index: {exc}") from exc

    def close(self) -> None:
        self._conn.close()

    def _remove(self, path: str) -> None:
        self._conn.execute(
            "DELETE FROM chunk_fts WHERE rowid IN (SELECT id FROM chunk WHERE path=?)",
            (path,),
        )
        self._conn.execute("DELETE FROM chunk WHERE path=?", (path,))
        self._conn.execute("DELETE FROM source WHERE path=?", (path,))

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunk_fts")
            self._conn.execute("DELETE FROM chunk")
            self._conn.execute("DELETE FROM source")

    def reindex(
        self, folder: Path, provider: EmbeddingProvider, model_id: str
    ) -> IndexReport:
        """Replace the selected folder snapshot transactionally; skip unchanged bytes."""
        indexed = unchanged = skipped = 0
        try:
            root = folder.resolve(strict=True)
            if not root.is_dir():
                raise MemoryStoreError("Select a document folder, not a file")
            files = list(_files(root))
            seen: set[str] = set()
            with self._conn:
                # Serialize re-index writers while keeping WAL readers on their old snapshot.
                self._conn.execute("BEGIN IMMEDIATE")
                existing = {
                    str(row["path"]): (str(row["digest"]), str(row["model_id"]))
                    for row in self._conn.execute("SELECT path, digest, model_id FROM source")
                }
                # Remove absent sources before adding new chunks to keep the cap effective.
                candidates = {str(path) for path in files}
                for key in existing.keys() - candidates:
                    self._remove(key)
                chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunk").fetchone()[0])
                for path in files:
                    with path.open("rb") as handle:
                        raw = handle.read(_MAX_FILE_BYTES + 1)
                    if len(raw) > _MAX_FILE_BYTES:
                        skipped += 1
                        continue
                    try:
                        body = raw.decode("utf-8-sig")
                    except UnicodeDecodeError:
                        skipped += 1
                        continue
                    key = str(path)
                    seen.add(key)
                    digest = hashlib.sha256(raw).hexdigest()
                    if existing.get(key) == (digest, model_id):
                        unchanged += 1
                        continue
                    old_count = self._conn.execute(
                        "SELECT COUNT(*) FROM chunk WHERE path=?", (key,)
                    ).fetchone()[0]
                    chunk_count -= int(old_count)
                    self._remove(key)
                    self._conn.execute(
                        "INSERT INTO source VALUES (?, ?, ?)", (key, digest, model_id)
                    )
                    for heading, part in chunks(body):
                        chunk_count += 1
                        if chunk_count > _MAX_CHUNKS:
                            raise MemoryStoreError("Document folder exceeds the chunk limit")
                        vector = provider.embed(f"{heading}\n{part}").tobytes()
                        cursor = self._conn.execute(
                            "INSERT INTO chunk(path, heading, text, vector) VALUES (?, ?, ?, ?)",
                            (key, heading, part, vector),
                        )
                        self._conn.execute(
                            "INSERT INTO chunk_fts(rowid, heading, text) VALUES (?, ?, ?)",
                            (cursor.lastrowid, heading, part),
                        )
                    indexed += 1
                removed = existing.keys() - seen
                for key in removed & candidates:
                    self._remove(key)
        except (OSError, sqlite3.Error) as exc:
            raise MemoryStoreError(f"Cannot index documents: {exc}") from exc
        return IndexReport(indexed, unchanged, len(removed), skipped)

    def search(
        self, query: str, provider: EmbeddingProvider, model_id: str, *, top_k: int = 5
    ) -> list[DocumentHit]:
        """Read one consistent snapshot across concurrent re-index operations."""
        try:
            with self._conn:
                self._conn.execute("BEGIN")
                return self._search(query, provider, model_id, top_k=top_k)
        except sqlite3.Error as exc:
            raise MemoryStoreError(f"Cannot search documents: {exc}") from exc

    def _search(
        self, query: str, provider: EmbeddingProvider, model_id: str, *, top_k: int
    ) -> list[DocumentHit]:
        """Fuse BM25 and cosine ranks; quote literal query terms for FTS5."""
        query = query.strip()
        if not query or top_k <= 0:
            return []
        limit = min(top_k, 20)
        terms = re.findall(r"[^\W_]+", query)[:32]
        expression = " OR ".join(f'"{term}"' for term in terms)
        rows = list(
            self._conn.execute(
                "SELECT chunk.* FROM chunk JOIN source USING(path) WHERE model_id=?",
                (model_id,),
            )
        )
        if not rows:
            return []
        by_id = {int(row["id"]): row for row in rows}
        lexical: list[int] = []
        if expression:
            lexical = [
                int(row["rowid"])
                for row in self._conn.execute(
                    "SELECT chunk_fts.rowid FROM chunk_fts "
                    "JOIN chunk ON chunk.id=chunk_fts.rowid JOIN source USING(path) "
                    "WHERE chunk_fts MATCH ? AND model_id=? ORDER BY bm25(chunk_fts), chunk.id",
                    (expression, model_id),
                )
            ]
        query_vector = provider.embed(query)
        similarities: list[tuple[int, float]] = []
        for row in rows:
            vector = np.frombuffer(row["vector"], dtype=np.float32)
            if vector.shape != query_vector.shape:
                continue
            score = float(vector @ query_vector)
            if np.isfinite(score) and score >= 0.30:
                similarities.append((int(row["id"]), score))
        semantic = [key for key, _ in sorted(similarities, key=lambda item: (-item[1], item[0]))]
        scores: dict[int, float] = {}
        for ranking in (lexical, semantic):
            for rank, key in enumerate(ranking, start=1):
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
        order = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
        return [
            DocumentHit(
                str(by_id[key]["path"]),
                str(by_id[key]["heading"]),
                str(by_id[key]["text"]),
                scores[key],
            )
            for key in order
        ]
