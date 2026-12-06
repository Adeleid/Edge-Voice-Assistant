"""Local document retrieval without model weights or network access."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from eva.cli import main
from eva.embedding.base import EmbeddingProvider
from eva.memory.documents import DocumentIndex, chunks


class FakeEmbedding(EmbeddingProvider):
    def __init__(self) -> None:
        self.calls = 0

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def embed(self, text: str) -> npt.NDArray[np.float32]:
        self.calls += 1
        return np.array([1.0, 0.0] if "alpha" in text.lower() else [0.0, 1.0], dtype=np.float32)


def test_heading_chunks_are_bounded() -> None:
    result = list(chunks("# First\n" + "a" * 1401 + "\n## Second\nBeta"))
    assert [heading for heading, _ in result] == ["First", "First", "First", "Second"]
    assert all(len(body) <= 700 for _, body in result)


def test_index_search_and_incremental_refresh(tmp_path: Path) -> None:
    folder = tmp_path / "documents"
    folder.mkdir()
    path = folder / "notes.md"
    path.write_text("# Alpha\nalpha facts", encoding="utf-8")
    provider = FakeEmbedding()
    index = DocumentIndex(tmp_path / "index.db")
    try:
        assert index.reindex(folder, provider, "fake").indexed == 1
        count = provider.calls
        assert index.reindex(folder, provider, "fake").unchanged == 1
        assert provider.calls == count
        hit = index.search("alpha", provider, "fake")[0]
        assert hit.path == str(path.resolve())
        assert hit.heading == "Alpha"
        assert hit.text == "alpha facts"
        assert not index.search("alpha", provider, "other")
        path.write_text("# Beta\nbeta facts", encoding="utf-8")
        assert index.reindex(folder, provider, "fake").indexed == 1
        assert not index.search("alpha", provider, "fake")
        path.unlink()
        assert index.reindex(folder, provider, "fake").removed == 1
        assert not index.search("beta", provider, "fake")
    finally:
        index.close()


def test_index_ignores_unsupported_files_and_invalid_utf8(tmp_path: Path) -> None:
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "binary.txt").write_bytes(b"\xff")
    (folder / "image.jpg").write_bytes(b"alpha")
    index = DocumentIndex(tmp_path / "index.db")
    try:
        assert index.reindex(folder, FakeEmbedding(), "fake").skipped == 1
        assert not index.search("alpha", FakeEmbedding(), "fake")
    finally:
        index.close()


def test_no_egress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unexpected socket connection")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "notes.txt").write_text("alpha", encoding="utf-8")
    index = DocumentIndex(tmp_path / "index.db")
    try:
        provider = FakeEmbedding()
        index.reindex(folder, provider, "fake")
        assert index.search("alpha", provider, "fake")
        index.clear()
        assert not index.search("alpha", provider, "fake")
    finally:
        index.close()


def test_cli_denies_indexing_without_file_permission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EVA_HOME", str(tmp_path))
    folder = tmp_path / "documents"
    folder.mkdir()
    (folder / "private.txt").write_text("alpha", encoding="utf-8")
    assert main(["documents", "index", str(folder)]) == 1
    assert "Enable local file reading" in capsys.readouterr().err
    assert not (tmp_path / "data" / "documents.db").exists()
