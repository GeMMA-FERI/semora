"""Read and verify artifacts for immutable collection indexes."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

DATABASE = "corpus.sqlite"
VECTORS = "index.faiss"
MANIFEST = "generation.json"
_GENERATION = re.compile(r"[0-9a-f]{32}")

# Keep the persisted format identifier for generations already built by older workers.
# The existing format tag and FTS table name allow previously built indexes to open.
FORMAT = "semora.study-generation.v1"

SCHEMA = """
CREATE TABLE generation (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    collection_id TEXT NOT NULL,
    generation_id TEXT NOT NULL
);
CREATE TABLE documents (
    document_id TEXT PRIMARY KEY,
    original_filename TEXT NOT NULL,
    unverified_ocr INTEGER NOT NULL CHECK (unverified_ocr IN (0, 1)),
    lines INTEGER NOT NULL DEFAULT 0 CHECK (lines >= 0)
) WITHOUT ROWID;
CREATE TABLE chunks (
    chunk_id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id),
    start_line INTEGER NOT NULL CHECK (start_line > 0),
    end_line INTEGER NOT NULL CHECK (end_line >= start_line),
    page INTEGER CHECK (page > 0),
    text TEXT NOT NULL,
    UNIQUE (document_id, start_line)
);
CREATE VIRTUAL TABLE study_fts USING fts5(
    text, tokenize='unicode61 remove_diacritics 2', content='chunks', content_rowid='chunk_id'
);
CREATE TABLE vectors (
    vector_id INTEGER PRIMARY KEY,
    chunk_id INTEGER NOT NULL UNIQUE REFERENCES chunks(chunk_id)
);
"""


@dataclass(frozen=True)
class CollectionModel:
    model_id: str
    revision: str | None
    dimensions: int
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("A collection embedding model ID is required.")
        if self.revision is not None and (not isinstance(self.revision, str) or not self.revision.strip()):
            raise ValueError("An embedding revision must be a nonempty string.")
        if type(self.dimensions) is not int or not 1 <= self.dimensions <= 4096:
            raise ValueError("Collection embedding dimensions must be between 1 and 4096.")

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
            raise ValueError("Collection embedding model returned an unexpected shape.")
        vectors = np.ascontiguousarray(vectors[:, :self.dimensions])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(vectors).all() or not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Collection embedding model returned non-finite or zero vectors.")
        return vectors / norms


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generation_path(root: Path, generation: str) -> Path:
    if not isinstance(generation, str) or not _GENERATION.fullmatch(generation):
        raise ValueError("Expected a canonical collection generation ID.")
    root = root.resolve()
    target = root / generation
    if target.resolve() != target:
        raise ValueError("Collection generation must be an independent directory.")
    return target


def canonical_uuid(value: str) -> str:
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("Expected a canonical collection UUID.")
    return value


def collection_generation_path(root: Path, collection_id: str, generation: str) -> Path:
    collection = Path(root).resolve() / canonical_uuid(collection_id)
    if collection.resolve() != collection:
        raise ValueError("Collection must be an independent directory.")
    return generation_path(collection, generation)


def artifact_file(directory: Path, name: str) -> Path:
    path = directory / name
    if path.resolve() != path or not path.is_file():
        raise ValueError("Collection artifact must be a regular file in its generation directory.")
    return path


def open_immutable_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    return db


def verified_collection_db(directory: Path, report: dict) -> Path:
    path = verified_artifact(directory, DATABASE, report["database_sha256"])
    with closing(open_immutable_db(path)) as db:
        identity = db.execute("SELECT collection_id, generation_id FROM generation WHERE id = 1").fetchone()
        if identity is None or tuple(identity) != (report["collection_id"], report["generation"]):
            raise ValueError("Collection corpus identity mismatch.")
        documents = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        vectors = db.execute("SELECT COUNT(*), MIN(vector_id), MAX(vector_id) FROM vectors").fetchone()
        if documents != report["documents"] or tuple(vectors) != (report["vectors"], 0, report["vectors"] - 1):
            raise ValueError("Collection corpus inventory mismatch.")
    return path


def verified_artifact(directory: Path, name: str, digest: str) -> Path:
    path = artifact_file(directory, name)
    if file_digest(path) != digest:
        raise ValueError(f"Collection artifact checksum mismatch for {name}.")
    return path


def read_manifest(directory: Path) -> dict:
    return json.loads(artifact_file(directory, MANIFEST).read_text(encoding="utf-8"))


def read_vector_index(directory: Path, report: dict, device: str):
    import faiss

    vectors = verified_artifact(directory, VECTORS, report["index_sha256"])
    model = CollectionModel(report["model_id"], report["model_revision"], report["dimensions"], device)
    index = faiss.read_index(str(vectors))
    if not isinstance(index, faiss.IndexFlatIP) or (index.d, index.ntotal) != (model.dimensions, report["vectors"]):
        raise ValueError("Collection FAISS index differs from the generation.")
    return model, index
