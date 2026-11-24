"""Build immutable lexical and FAISS candidates from validated external packages."""

from __future__ import annotations

import json
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from semora.pipeline.external_package import ExternalPackage, read_build_manifest
from semora.retrieval.external_artifacts import (
    DATABASE,
    FORMAT,
    MANIFEST,
    SCHEMA,
    VECTORS,
    ExternalModel,
    file_digest,
    generation_path,
    verified_db,
)
from semora.retrieval.index_registry import IndexDefinition

_WINDOW = 1400
_OVERLAP = 200


def build_external_generation(
    index: IndexDefinition, manifest: Path, input_root: Path, model: ExternalModel, *, encoder=None,
) -> dict:
    import faiss

    root = index.external_generation_root()
    root.mkdir(parents=True, exist_ok=True)
    references = read_build_manifest(manifest)
    collections = {ref.collection_id: ref.revision for ref in references}
    generation = uuid4().hex
    target = generation_path(root, generation)
    vectors = faiss.IndexFlatIP(model.dimensions)
    with tempfile.TemporaryDirectory(dir=root, prefix=".candidate-") as temp:
        staging = Path(temp)
        database_path = staging / DATABASE
        with closing(sqlite3.connect(database_path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(SCHEMA)
            for reference in references:
                _write_package(db, ExternalPackage.read(input_root, reference))
            db.execute("INSERT INTO page_fts(page_fts) VALUES ('rebuild')")
            db.execute("INSERT INTO page_fts(page_fts, rank) VALUES ('integrity-check', 1)")
            if encoder is None:
                encoder = model.load()
            _write_vectors(db, model, encoder, vectors)
            if not vectors.ntotal:
                raise ValueError("External generation has no searchable OCR text.")
        faiss.write_index(vectors, str(staging / VECTORS))
        report = {
            "format": FORMAT,
            "generation": generation,
            "index_name": index.name,
            "collections": collections,
            "database_sha256": file_digest(database_path),
            "index_sha256": file_digest(staging / VECTORS),
            "model_id": model.model_id,
            "model_revision": model.revision,
            "dimensions": model.dimensions,
            "vectors": vectors.ntotal,
        }
        with closing(verified_db(staging, report)) as db:
            for collection_id in collections:
                source = db.execute(
                    "SELECT scan_id FROM pages JOIN issues USING(document_id) WHERE collection_id=? LIMIT 1",
                    (collection_id,),
                ).fetchone()
                if not source:
                    raise ValueError(f"Candidate has no resolvable pages for collection {collection_id}.")
        checked_index = faiss.read_index(str(staging / VECTORS))
        if (checked_index.d, checked_index.ntotal) != (model.dimensions, vectors.ntotal):
            raise ValueError("External FAISS artifact failed verification.")
        (staging / MANIFEST).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(target)
    return report


def _write_package(db: sqlite3.Connection, package: ExternalPackage) -> None:
    ref = package.reference
    db.execute("INSERT INTO collections VALUES (?,?)", (ref.collection_id, ref.revision))
    for issue in package.issues:
        db.execute(
            "INSERT INTO issues VALUES (?,?,?,?,?,?,?)",
            (issue.document_id, ref.collection_id, issue.issue_id, issue.title, issue.relative_path,
             issue.date_from.isoformat(), issue.date_to.isoformat()),
        )
        db.executemany(
            """INSERT INTO pages(document_id,scan_id,scan_path,scan_sha256,sequence,line_start,line_end,text)
               VALUES (?,?,?,?,?,?,?,?)""",
            ((issue.document_id, p.scan.scan_id, p.scan.path, p.scan.sha256, p.scan.sequence, p.start, p.end, p.text)
             for p in issue.pages),
        )


def _write_vectors(db: sqlite3.Connection, model: ExternalModel, encoder, index) -> None:
    cursor = db.execute("SELECT page_id, line_start, text FROM pages WHERE line_start IS NOT NULL ORDER BY page_id")
    batch: list[tuple[int, int, str]] = []
    for page_id, line_start, text in cursor:
        for start_line, window in _windows(text, line_start):
            batch.append((page_id, start_line, window))
            if len(batch) == 64:
                _add_batch(db, model, encoder, index, batch)
                batch.clear()
    if batch:
        _add_batch(db, model, encoder, index, batch)


def _add_batch(db, model, encoder, index, batch: list[tuple[int, int, str]]) -> None:
    start = index.ntotal
    index.add(model.encode(encoder, [text for _, _, text in batch], query=False))
    db.executemany(
        "INSERT INTO vectors VALUES (?,?,?)",
        ((start + position, page, line) for position, (page, line, _) in enumerate(batch)),
    )


def _windows(text: str, start_line: int) -> Iterator[tuple[int, str]]:
    cursor = 0
    while cursor < len(text):
        stop = min(len(text), cursor + _WINDOW)
        window = text[cursor:stop].strip()
        if window:
            yield start_line + text.count("\n", 0, cursor), window
        if stop == len(text):
            break
        cursor = stop - _OVERLAP
