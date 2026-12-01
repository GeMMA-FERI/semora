"""Build immutable lexical and FAISS candidates from validated external packages."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from semora.pipeline._collection_candidate import (
    TEXT_WINDOW_CHARS,
    VECTOR_BATCH_SIZE,
    GenerationCandidate,
    rebuild_fts,
    stage_generation,
)
from semora.pipeline.external_package import ExternalPackage, read_build_manifest
from semora.retrieval.collection_artifacts import CollectionModel, generation_path, read_vector_index
from semora.retrieval.external_artifacts import (
    FORMAT,
    SCHEMA,
    verified_db,
)
from semora.retrieval.index_registry import IndexDefinition

_OVERLAP = 200


def build_external_generation(
    index: IndexDefinition, manifest: Path, input_root: Path, model: CollectionModel, *, encoder=None,
) -> dict:
    root = index.external_generation_root()
    root.mkdir(parents=True, exist_ok=True)
    references = read_build_manifest(manifest)
    collections = {ref.collection_id: ref.revision for ref in references}
    generation = uuid4().hex
    target = generation_path(root, generation)
    with stage_generation(target, model) as candidate:
        with candidate.database(SCHEMA) as db:
            for reference in references:
                _write_package(db, ExternalPackage.read(input_root, reference))
            rebuild_fts(db, "page_fts")
            if encoder is None:
                encoder = model.load()
            _write_vectors(db, candidate, encoder)
            if not candidate.vectors.ntotal:
                raise ValueError("External generation has no searchable OCR text.")
        report = candidate.write_artifacts({
            "format": FORMAT,
            "generation": generation,
            "index_name": index.name,
            "collections": collections,
        })
        with closing(verified_db(candidate.directory, report)) as db:
            for collection_id in collections:
                source = db.execute(
                    "SELECT scan_id FROM pages JOIN issues USING(document_id) WHERE collection_id=? LIMIT 1",
                    (collection_id,),
                ).fetchone()
                if not source:
                    raise ValueError(f"Candidate has no resolvable pages for collection {collection_id}.")
        read_vector_index(candidate.directory, report, model.device)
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


def _write_vectors(db: sqlite3.Connection, candidate: GenerationCandidate, encoder) -> None:
    cursor = db.execute("SELECT page_id, line_start, text FROM pages WHERE line_start IS NOT NULL ORDER BY page_id")
    statement = "INSERT INTO vectors VALUES (?,?,?)"
    batch: list[tuple[tuple[int, ...], str]] = []
    for page_id, line_start, text in cursor:
        for start_line, window in _windows(text, line_start):
            batch.append(((page_id, start_line), window))
            if len(batch) == VECTOR_BATCH_SIZE:
                candidate.add_vectors(db, encoder, statement, batch)
                batch.clear()
    if batch:
        candidate.add_vectors(db, encoder, statement, batch)


def _windows(text: str, start_line: int) -> Iterator[tuple[int, str]]:
    cursor = 0
    while cursor < len(text):
        stop = min(len(text), cursor + TEXT_WINDOW_CHARS)
        window = text[cursor:stop].strip()
        if window:
            yield start_line + text.count("\n", 0, cursor), window
        if stop == len(text):
            break
        cursor = stop - _OVERLAP
