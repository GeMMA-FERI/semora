"""Build an immutable collection generation from a trusted document snapshot."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from semora.pipeline._collection_candidate import (
    TEXT_WINDOW_CHARS,
    VECTOR_BATCH_SIZE,
    GenerationCandidate,
    rebuild_fts,
    stage_generation,
)
from semora.retrieval.collection_artifacts import (
    FORMAT,
    SCHEMA,
    CollectionModel,
    canonical_uuid,
    collection_generation_path,
)
from semora.retrieval.collection_reader import CollectionReader


@dataclass(frozen=True)
class CollectionDocument:
    """A document and its trusted UTF-8 extraction snapshot.

    Optional page starts are sorted (one-based source line, original page) pairs.
    The indexed text folds overlong source lines into bounded logical lines.
    """

    document_id: str
    original_filename: str
    text_path: Path
    unverified_ocr: bool = False
    page_starts: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        canonical_uuid(self.document_id)
        filename = self.original_filename
        if (
            not isinstance(filename, str) or not filename.strip() or len(filename.encode("utf-8")) > 1024
            or any(character in "/\\" or ord(character) < 32 or ord(character) == 127 for character in filename)
        ):
            raise ValueError("Collection original filename must be a plain display name.")
        if type(self.unverified_ocr) is not bool:
            raise ValueError("Collection OCR status must be a boolean.")
        previous_line, previous_page = 0, 0
        for line, page in self.page_starts:
            if type(line) is not int or type(page) is not int or line <= previous_line or page <= previous_page:
                raise ValueError("Collection page starts must be sorted positive lines and pages.")
            previous_line, previous_page = line, page


def build_collection_generation(
    root: Path,
    collection_id: str,
    documents: Iterable[CollectionDocument],
    model: CollectionModel,
    *,
    generation: str | None = None,
    encoder=None,
    authorize: Callable[[], None] | None = None,
) -> dict:
    """Build, verify and atomically publish a single collection's read-only artifact."""
    def check() -> None:
        if authorize is not None:
            authorize()

    check()
    if generation is None:
        generation = uuid4().hex
    target = collection_generation_path(root, collection_id, generation)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with stage_generation(target, model) as candidate:
        with candidate.database(SCHEMA) as db:
            db.execute("INSERT INTO generation VALUES (1, ?, ?)", (collection_id, generation))
            document_count = _write_corpus(db, documents, check)
            if not document_count:
                raise ValueError("Collection generation has no documents.")
            check()
            rebuild_fts(db, "study_fts")
            check()
            if encoder is None:
                encoder = model.load()
            _write_vectors(db, candidate, encoder, check)
            if not candidate.vectors.ntotal:
                raise ValueError("Collection generation has no searchable text.")

        check()
        report = candidate.write_artifacts({
            "format": FORMAT,
            "collection_id": collection_id,
            "generation": generation,
            "documents": document_count,
        })
        check()
        with closing(CollectionReader._from_directory(
            candidate.directory, collection_id, generation, model.device, encoder,
        )) as reader:
            hits = reader.search("semantic", "readiness check", limit=1)
            if not hits:
                raise ValueError("Collection candidate retrieval failed verification.")
            reader.read_source(document_id=hits[0]["document_id"], position=hits[0]["position"])
        check()
    return report


def _write_corpus(db: sqlite3.Connection, documents: Iterable[CollectionDocument], check: Callable[[], None]) -> int:
    count = 0
    for document in documents:
        check()
        db.execute(
            "INSERT INTO documents(document_id, original_filename, unverified_ocr) VALUES (?, ?, ?)",
            (document.document_id, document.original_filename, document.unverified_ocr),
        )
        lines = 0
        searchable = False
        for start, lines, page, text in _chunks(document):
            check()
            db.execute(
                "INSERT INTO chunks(document_id, start_line, end_line, page, text) VALUES (?, ?, ?, ?, ?)",
                (document.document_id, start, lines, page, text),
            )
            searchable = searchable or bool(text.strip())
        if not searchable:
            raise ValueError("Collection document has no searchable text.")
        db.execute("UPDATE documents SET lines=? WHERE document_id=?", (lines, document.document_id))
        count += 1
    return count


def _chunks(document: CollectionDocument) -> Iterator[tuple[int, int, int | None, str]]:
    page_boundaries = iter(document.page_starts)
    upcoming = next(page_boundaries, None)
    physical_line = 1
    logical_line = 1
    page = None
    parts: list[str] = []
    size = 0
    with document.text_path.open(encoding="utf-8-sig", newline=None) as source:
        pending = source.readline(TEXT_WINDOW_CHARS + 2)
        while pending:
            part = pending
            if len(part) == TEXT_WINDOW_CHARS + 2 and not part.endswith("\n"):
                # Carry at least one character forward so a real newline never becomes a synthetic blank line.
                whitespace = max(part.rfind(" ", 0, TEXT_WINDOW_CHARS + 1), part.rfind("\t", 0, TEXT_WINDOW_CHARS + 1))
                split = whitespace + 1 if whitespace >= TEXT_WINDOW_CHARS // 2 else TEXT_WINDOW_CHARS + 1
                remainder = part[split:]
                pending = remainder + source.readline(TEXT_WINDOW_CHARS + 2 - len(remainder))
                part = part[:split] + "\n"
                physical_end = False
            else:
                pending = source.readline(TEXT_WINDOW_CHARS + 2)
                physical_end = True
            if "\x00" in part:
                raise ValueError("Collection text extraction contains a zero byte.")
            new_page = upcoming is not None and physical_line == upcoming[0]
            if parts and (size + len(part) > TEXT_WINDOW_CHARS or new_page):
                yield logical_line - len(parts), logical_line - 1, page, "".join(parts)
                parts.clear()
                size = 0
            if upcoming is not None and new_page:
                page = upcoming[1]
                upcoming = next(page_boundaries, None)
            if physical_end:
                physical_line += 1
            parts.append(part)
            size += len(part)
            logical_line += 1
    if upcoming is not None:
        raise ValueError("Collection page starts exceed the text extraction.")
    if parts:
        yield logical_line - len(parts), logical_line - 1, page, "".join(parts)


def _write_vectors(
    db: sqlite3.Connection, candidate: GenerationCandidate, encoder, check: Callable[[], None],
) -> None:
    rows = db.execute("SELECT chunk_id, text FROM chunks ORDER BY chunk_id")
    while batch := rows.fetchmany(VECTOR_BATCH_SIZE):
        check()
        searchable = [((chunk_id,), text) for chunk_id, text in batch if text.strip()]
        if searchable:
            candidate.add_vectors(db, encoder, "INSERT INTO vectors VALUES (?, ?)", searchable)
