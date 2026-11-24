"""Artifacts shared by the isolated external builder and read-only runtime."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

FORMAT = "semora.external-generation.v1"
DATABASE = "corpus.sqlite"
VECTORS = "index.faiss"
MANIFEST = "generation.json"
_GENERATION = re.compile(r"[0-9a-f]{32}")

SCHEMA = """
CREATE TABLE collections (
    collection_id TEXT PRIMARY KEY,
    revision TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE issues (
    document_id TEXT PRIMARY KEY,
    collection_id TEXT NOT NULL REFERENCES collections(collection_id),
    issue_id TEXT NOT NULL,
    title TEXT NOT NULL,
    relative_path TEXT NOT NULL UNIQUE,
    date_from TEXT NOT NULL,
    date_to TEXT NOT NULL,
    UNIQUE (collection_id, issue_id)
) WITHOUT ROWID;
CREATE INDEX issues_by_collection ON issues(collection_id, date_from, date_to);
CREATE TABLE pages (
    page_id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES issues(document_id),
    scan_id TEXT NOT NULL,
    scan_path TEXT NOT NULL,
    scan_sha256 TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    line_start INTEGER,
    line_end INTEGER,
    text TEXT NOT NULL,
    UNIQUE (document_id, scan_id)
);
CREATE INDEX pages_by_document ON pages(document_id, line_start);
CREATE VIRTUAL TABLE page_fts USING fts5(
    text, tokenize='unicode61 remove_diacritics 2', content='pages', content_rowid='page_id'
);
CREATE TABLE vectors (
    vector_id INTEGER PRIMARY KEY,
    page_id INTEGER NOT NULL REFERENCES pages(page_id),
    start_line INTEGER NOT NULL
);
CREATE INDEX vectors_by_page ON vectors(page_id);
"""


@dataclass(frozen=True)
class ExternalModel:
    model_id: str
    revision: str | None
    dimensions: int
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("An external embedding model ID is required.")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("An embedding revision must be a nonempty string.")
        if type(self.dimensions) is not int or not 1 <= self.dimensions <= 4096:
            raise ValueError("External embedding dimensions must be between 1 and 4096.")

    def load(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            self.model_id, truncate_dim=self.dimensions, revision=self.revision, device=self.device,
        )

    def encode(self, model, texts: list[str], *, query: bool):
        import numpy as np

        method = "encode_query" if query else "encode_document"
        encode = getattr(model, method, model.encode)
        vectors = np.asarray(
            encode(texts, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or vectors.shape[1] < self.dimensions:
            raise ValueError("External embedding model returned an unexpected shape.")
        vectors = np.ascontiguousarray(vectors[:, :self.dimensions])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("External embedding model returned non-finite or zero vectors.")
        return vectors / norms


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generation_path(root: Path, generation: str) -> Path:
    if not isinstance(generation, str) or not _GENERATION.fullmatch(generation):
        raise ValueError("Expected a canonical external generation ID.")
    root = root.resolve()
    target = root / generation
    if target.resolve() != target:
        raise ValueError("External generation must be an independent directory.")
    return target


def verified_db(directory: Path, report: dict) -> sqlite3.Connection:
    path = directory / DATABASE
    if path.resolve() != path or file_digest(path) != report["database_sha256"]:
        raise ValueError("External corpus checksum mismatch.")
    db = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    try:
        expected = report["collections"]
        actual = dict(db.execute("SELECT collection_id, revision FROM collections").fetchall())
        if actual != expected:
            raise ValueError("External corpus collection revisions differ from the generation.")
        if db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] != report["vectors"]:
            raise ValueError("External corpus vector mapping differs from the generation.")
        return db
    except BaseException:
        db.close()
        raise
