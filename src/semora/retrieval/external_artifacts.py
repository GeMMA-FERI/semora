"""Newspaper generation layout and compatibility imports for collection artifacts."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from semora.retrieval.collection_artifacts import (
    DATABASE,
    MANIFEST,
    VECTORS,
    file_digest,
    generation_path,
    open_immutable_db,
    verified_artifact,
)
from semora.retrieval.collection_artifacts import (
    CollectionModel as ExternalModel,
)

__all__ = [
    "DATABASE", "FORMAT", "MANIFEST", "SCHEMA", "VECTORS", "ExternalModel", "file_digest", "generation_path",
    "verified_db",
]

FORMAT = "semora.external-generation.v1"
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


def verified_db(directory: Path, report: dict) -> sqlite3.Connection:
    path = verified_artifact(directory, DATABASE, report["database_sha256"])
    db = open_immutable_db(path)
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
