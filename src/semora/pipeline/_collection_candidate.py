"""Build and publish immutable SQLite and FAISS collection generations."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path

from semora.retrieval.collection_artifacts import DATABASE, MANIFEST, VECTORS, CollectionModel, file_digest

VECTOR_BATCH_SIZE = 64
TEXT_WINDOW_CHARS = 1400


class GenerationCandidate:
    """The staged artifacts and shared build operations for one generation."""

    def __init__(self, directory: Path, model: CollectionModel) -> None:
        import faiss

        self.directory = directory
        self.model = model
        self.vectors = faiss.IndexFlatIP(model.dimensions)

    @contextmanager
    def database(self, schema: str) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.directory / DATABASE)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(schema)
            yield db

    def add_vectors(
        self,
        db: sqlite3.Connection,
        encoder,
        statement: str,
        batch: Sequence[tuple[tuple[int, ...], str]],
    ) -> None:
        first_id = self.vectors.ntotal
        self.vectors.add(self.model.encode(encoder, [text for _, text in batch], query=False))
        db.executemany(
            statement,
            ((first_id + position, *coordinates) for position, (coordinates, _) in enumerate(batch)),
        )

    def write_artifacts(self, fields: dict) -> dict:
        import faiss

        vector_path = self.directory / VECTORS
        faiss.write_index(self.vectors, str(vector_path))
        report = {
            **fields,
            "database_sha256": file_digest(self.directory / DATABASE),
            "index_sha256": file_digest(vector_path),
            "model_id": self.model.model_id,
            "model_revision": self.model.revision,
            "dimensions": self.model.dimensions,
            "vectors": self.vectors.ntotal,
        }
        (self.directory / MANIFEST).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report


@contextmanager
def stage_generation(target: Path, model: CollectionModel) -> Iterator[GenerationCandidate]:
    """Only make the artifacts visible after the caller has verified them."""
    if target.exists():
        raise FileExistsError("Collection generation already exists.")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".candidate-") as temp:
        staging = Path(temp)
        yield GenerationCandidate(staging, model)
        staging.rename(target)


def rebuild_fts(db: sqlite3.Connection, table: str) -> None:
    db.execute(f"INSERT INTO {table}({table}) VALUES ('rebuild')")
    db.execute(f"INSERT INTO {table}({table}, rank) VALUES ('integrity-check', 1)")
