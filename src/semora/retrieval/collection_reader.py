"""Read an immutable document collection generation."""

from __future__ import annotations

from contextlib import closing
from functools import lru_cache
from pathlib import Path
from threading import Lock

from semora.retrieval._collection_search import hit_text, lexical_matches, source_excerpt
from semora.retrieval.collection_artifacts import (
    FORMAT,
    CollectionModel,
    canonical_uuid,
    collection_generation_path,
    open_immutable_db,
    read_manifest,
    read_vector_index,
    verified_collection_db,
)
from semora.retrieval.engine import DEFAULT_MAX_READ_BYTES, _parse_source_position
from semora.retrieval.models import SearchHit

_CHUNKS = "SELECT d.original_filename,d.unverified_ocr,d.lines,c.* FROM chunks c JOIN documents d USING(document_id)"
# Hold a bounded number of trusted query models instead of one per collection.
_ENCODER_LOCK = Lock()


@lru_cache(maxsize=2)
def _load_query_encoder(model: CollectionModel):
    return model.load()


class CollectionReader:
    """Open a verified corpus identified by the exact collection and generation."""

    def __init__(
        self, root: Path, collection_id: str, generation: str, *, device: str = "cpu", encoder=None,
    ) -> None:
        directory = collection_generation_path(root, collection_id, generation)
        self._open(directory, collection_id, generation, device, encoder)

    @classmethod
    def _from_directory(cls, directory: Path, collection_id: str, generation: str, device: str, encoder):
        """Verify a build candidate before the atomic publish rename."""
        reader = cls.__new__(cls)
        reader._open(directory, collection_id, generation, device, encoder)
        return reader

    def _open(self, directory: Path, collection_id: str, generation: str, device: str, encoder) -> None:
        report = read_manifest(directory)
        if (
            report["format"] != FORMAT or report["collection_id"] != collection_id or report["generation"] != generation
            or type(report["documents"]) is not int or report["documents"] < 1
            or type(report["vectors"]) is not int or report["vectors"] < 1
        ):
            raise ValueError("Collection generation identity or inventory mismatch.")
        self.collection_id = collection_id
        self.generation = generation
        self._db_path = verified_collection_db(directory, report)
        self.model, self._index = read_vector_index(directory, report, device)
        self._encoder = encoder
        self._closed = False

    def close(self) -> None:
        """Prevent new reads. In-flight queries retain the immutable FAISS index."""
        self._closed = True

    def verify_query_encoder(self) -> None:
        self._encode_query("readiness check")

    def _encode_query(self, query: str):
        with _ENCODER_LOCK:
            encoder = self._encoder if self._encoder is not None else _load_query_encoder(self.model)
            return self.model.encode(encoder, [query], query=True)

    def search(
        self, mode: str, query: str, *, limit: int = 10, offset: int = 0,
        wrap_chars: int = 240, snippet_chars: int = 320,
    ) -> list[dict]:
        self._require_open()
        if not query.strip() or len(query) > 4000 or not 1 <= limit <= 10_050 or not 0 <= offset <= 10_000:
            raise ValueError("Invalid Collection search query or result bounds.")
        if not 1 <= wrap_chars <= 2000 or not 1 <= snippet_chars <= 4000:
            raise ValueError("Invalid Collection result text bounds.")
        with closing(open_immutable_db(self._db_path)) as db:
            if mode == "bm25":
                return self._lexical(db, query, limit, offset, wrap_chars, snippet_chars)
            if mode == "semantic":
                return self._semantic(db, query, limit, offset, wrap_chars, snippet_chars)
        raise ValueError("Collection search supports semantic and BM25 modes.")

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Collection reader is closed.")

    @staticmethod
    def _lexical(db, query, limit, offset, wrap_chars, snippet_chars) -> list[dict]:
        matches = lexical_matches(
            db,
            """
            SELECT d.original_filename,d.unverified_ocr,c.*,bm25(study_fts) AS score,
                   highlight(study_fts,0,char(1),char(2)) AS focused
            FROM study_fts JOIN chunks c ON c.chunk_id=study_fts.rowid JOIN documents d USING(document_id)
            WHERE study_fts MATCH ? ORDER BY score,c.chunk_id LIMIT ? OFFSET ?
            """,
            (), query, limit, offset,
        )
        return [_hit(row, score, focus, wrap_chars, snippet_chars) for row, score, focus in matches]

    def _semantic(self, db, query, limit, offset, wrap_chars, snippet_chars) -> list[dict]:
        if offset >= self._index.ntotal:
            return []
        scores, identifiers = self._index.search(self._encode_query(query), min(limit + offset, self._index.ntotal))
        # FAISS returns equal-score labels in reverse order. Normalize them before applying pagination.
        ranked = sorted(zip(scores[0], identifiers[0], strict=True), key=lambda hit: (-float(hit[0]), int(hit[1])))
        hits = []
        for score, vector_id in ranked[offset:]:
            row = db.execute(
                _CHUNKS + " JOIN vectors v USING(chunk_id) WHERE v.vector_id=?", (int(vector_id),),
            ).fetchone()
            if row is None:
                raise ValueError("Collection vector source mapping is unavailable.")
            hits.append(_hit(row, float(score), 0, wrap_chars, snippet_chars))
        return hits

    def read_source(
        self, *, document_id: str, position: str, before: int = 2, after: int = 8,
        max_bytes: int = 4096, wrap_chars: int = 240,
    ) -> dict:
        self._require_open()
        canonical_uuid(document_id)
        if (
            not 0 <= before <= 20 or not 0 <= after <= 20
            or not 1 <= max_bytes <= DEFAULT_MAX_READ_BYTES or not 1 <= wrap_chars <= 2000
        ):
            raise ValueError("Invalid Collection excerpt bounds.")
        line, section = _parse_source_position(position)
        with closing(open_immutable_db(self._db_path)) as db:
            hit = db.execute(
                _CHUNKS + " WHERE c.document_id=? AND c.start_line<=? ORDER BY c.start_line DESC LIMIT 1",
                (document_id, line),
            ).fetchone()
            if hit is None or hit["end_line"] < line:
                raise KeyError("Collection document position unavailable.")
            first = max(1, line - before)
            last = min(hit["lines"], line + after)
            chunks = db.execute(
                """SELECT start_line,text FROM chunks
                   WHERE document_id=? AND start_line BETWEEN
                    (SELECT MAX(start_line) FROM chunks WHERE document_id=? AND start_line<=?) AND ?
                   ORDER BY start_line""",
                (document_id, document_id, first, last),
            ).fetchall()
            context = [part for chunk in chunks for part in _lines(chunk["text"])]
        start = first - chunks[0]["start_line"]
        window = context[start:start + last - first + 1]
        offset = first - 1
        excerpt = source_excerpt(
            {
                "urn": None, "source": hit["original_filename"], "title": hit["original_filename"],
                "date": None, "newspaper_id": document_id, "relative_path": document_id,
            },
            window, line, section, offset, before=before, after=after, wrap_chars=wrap_chars, max_bytes=max_bytes,
        )
        excerpt["has_before"] = excerpt["has_before"] or excerpt["line_start"] > 1
        excerpt["has_after"] = excerpt["has_after"] or excerpt["line_end"] < hit["lines"]
        return {**excerpt, **_metadata(hit)}


def _lines(text: str) -> list[str]:
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def _metadata(row) -> dict:
    return {"ocr_status": "unverified" if row["unverified_ocr"] else "not_applicable", "page": row["page"]}


def _hit(row, score: float, focus: int, wrap_chars: int, snippet_chars: int) -> dict:
    position, snippet = hit_text(row["text"], row["start_line"], focus, wrap_chars, snippet_chars)
    result = SearchHit(
        newspaper=row["original_filename"], date=None, document_id=row["document_id"],
        relative_path=row["document_id"], score=score, line_start=row["start_line"], line_end=row["end_line"],
        position=position, snippet=snippet,
        article_title=row["original_filename"],
    )
    return {**result.as_dict(), **_metadata(row)}
