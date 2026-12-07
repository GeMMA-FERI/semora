"""Read one external generation with collection scope enforced before ranking."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from itertools import islice

from semora.retrieval._collection_search import hit_text, lexical_matches, source_excerpt
from semora.retrieval.collection_artifacts import generation_path, read_manifest, read_vector_index
from semora.retrieval.engine import DEFAULT_MAX_READ_BYTES, _parse_source_position
from semora.retrieval.external_artifacts import FORMAT, verified_db
from semora.retrieval.index_registry import IndexDefinition
from semora.retrieval.regex_search import regex_match_start, regex_query_budget

_ELIGIBLE = """
WITH eligible AS MATERIALIZED (
    SELECT c.collection_id, c.revision, i.document_id, i.issue_id, i.title,
           i.relative_path, i.date_from, i.date_to
    FROM json_each(?) AS allowed
    JOIN collections c ON c.collection_id=allowed.key AND c.revision=allowed.value
    JOIN issues i ON i.collection_id=c.collection_id
    WHERE (? IS NULL OR i.date_to>=?) AND (? IS NULL OR i.date_from<=?)
      AND (? IS NULL OR i.title IN (SELECT value FROM json_each(?)))
)
"""
_SCOPE_PAGES = "FROM eligible e JOIN pages p ON p.document_id=e.document_id"


class ExternalReader:
    """Own one independently verified external corpus and its semantic reader."""

    def __init__(self, index: IndexDefinition, generation: str, *, device: str = "cpu", encoder=None) -> None:
        directory = generation_path(index.external_generation_root(), generation)
        report = read_manifest(directory)
        if report["format"] != FORMAT or report["generation"] != generation or report["index_name"] != index.name:
            raise ValueError("External generation identity mismatch.")
        self.model, self._index = read_vector_index(directory, report, device)
        self.name = index.name
        self.generation = generation
        self.collections: Mapping[str, str] = dict(report["collections"])
        self._encoder = encoder
        self._db = verified_db(directory, report)

    def close(self) -> None:
        self._db.close()

    def search(
        self, mode: str, query: str, *, scope: Mapping[str, str], limit: int = 10, offset: int = 0,
        newspaper: str | None = None, newspapers: list[str] | None = None, date_from: str | None = None,
        date_to: str | None = None, ignore_case: bool = False, wrap_chars: int = 240, snippet_chars: int = 320,
    ) -> list[dict]:
        if not 1 <= limit <= 10_050 or not 0 <= offset <= 10_000 or not query.strip():
            raise ValueError("Invalid external search query or result bounds.")
        if newspaper is not None and newspapers is not None:
            raise ValueError("Select newspaper or newspapers.")
        names = newspapers if newspapers is not None else [newspaper] if newspaper is not None else None
        bindings = self._bindings(scope, date_from, date_to, names)
        if not scope:
            return []
        if mode == "bm25":
            return self._lexical(query, bindings, limit, offset, wrap_chars, snippet_chars)
        if mode == "semantic":
            return self._semantic(query, bindings, limit, offset, wrap_chars, snippet_chars)
        if mode == "regex":
            if (
                date_from is None or date_to is None
                or (date.fromisoformat(date_to) - date.fromisoformat(date_from)).days > 366
            ):
                raise ValueError("External regex needs a date range of at most 366 days.")
            with regex_query_budget(self._db):
                match_start = regex_match_start(query, ignore_case=ignore_case)
                rows = self._db.execute(
                    _ELIGIBLE + "SELECT e.*,p.* " + _SCOPE_PAGES
                    + " WHERE p.line_start IS NOT NULL ORDER BY e.date_from,e.document_id,p.sequence",
                    bindings,
                )
                try:
                    matches = ((row, match_start(row["text"])) for row in rows)
                    selected = islice(
                        ((row, focus) for row, focus in matches if focus is not None),
                        offset,
                        offset + limit,
                    )
                    return [
                        self._hit(row, 1.0, focus, wrap_chars, snippet_chars)
                        for row, focus in selected
                    ]
                finally:
                    rows.close()
        raise ValueError(f"Unknown external search mode: {mode!r}")

    def _lexical(self, query, bindings, limit, offset, wrap_chars, snippet_chars) -> list[dict]:
        matches = lexical_matches(
            self._db,
            _ELIGIBLE + """SELECT e.*,p.*,bm25(page_fts) AS score,
                highlight(page_fts,0,char(1),char(2)) AS focused """
            + _SCOPE_PAGES + """ JOIN page_fts ON page_fts.rowid=p.page_id
                WHERE page_fts MATCH ? ORDER BY score,p.page_id LIMIT ? OFFSET ?""",
            bindings, query, limit, offset,
        )
        return [self._hit(row, score, focus, wrap_chars, snippet_chars) for row, score, focus in matches]

    def _semantic(self, query, bindings, limit, offset, wrap_chars, snippet_chars) -> list[dict]:
        import numpy as np

        rows = self._db.execute(
            _ELIGIBLE + "SELECT v.vector_id,v.page_id,v.start_line FROM eligible e "
            "JOIN pages p ON p.document_id=e.document_id JOIN vectors v ON v.page_id=p.page_id "
            "ORDER BY v.vector_id", bindings,
        )
        batch = rows.fetchmany(1024)
        if not batch:
            return []
        vector = self._encode_query(query)
        best: dict[int, tuple[float, int]] = {}
        while batch:
            ids = np.asarray([row["vector_id"] for row in batch], dtype=np.int64)
            scores = self._index.reconstruct_batch(ids) @ vector
            for row, score in zip(batch, scores, strict=True):
                page = row["page_id"]
                candidate = (float(score), -row["start_line"])
                if page not in best or candidate > best[page]:
                    best[page] = candidate
            batch = rows.fetchmany(1024)
        ranked = sorted(best, key=lambda page: (-best[page][0], page))[offset:offset + limit]
        hits = []
        for page in ranked:
            row = self._db.execute(
                _ELIGIBLE + "SELECT e.*,p.* " + _SCOPE_PAGES + " WHERE p.page_id=?", (*bindings, page),
            ).fetchone()
            score, negative_line = best[page]
            line_index = -negative_line - row["line_start"]
            focus = sum(map(len, row["text"].splitlines(keepends=True)[:line_index]))
            hits.append(self._hit(row, score, focus, wrap_chars, snippet_chars))
        return hits

    def verify_query_encoder(self) -> None:
        """Check query encoding before advertising the candidate as ready."""
        self._encode_query("readiness check")

    def _encode_query(self, query: str):
        if self._encoder is None:
            self._encoder = self.model.load()
        return self.model.encode(self._encoder, [query], query=True)[0]

    def catalogue(self, *, scope: Mapping[str, str]) -> list[dict]:
        rows = self._db.execute(
            _ELIGIBLE + """SELECT collection_id,revision,title,COUNT(*) AS issue_count,
                MIN(date_from) AS date_from,MAX(date_to) AS date_to FROM eligible
                GROUP BY collection_id,revision,title ORDER BY title,collection_id""", self._bindings(scope),
        )
        return [dict(row) for row in rows]

    def asset_inventory(self) -> dict[str, dict[str, dict[str, str]]]:
        """Provide verified scan identities to the operator staging command."""
        inventory: dict[str, dict[str, dict[str, str]]] = {collection: {} for collection in self.collections}
        rows = self._db.execute(
            """SELECT i.collection_id,p.scan_id,p.scan_path,p.scan_sha256
               FROM issues i JOIN pages p USING(document_id) ORDER BY i.collection_id,p.scan_id"""
        )
        for row in rows:
            scans = inventory[row["collection_id"]]
            if row["scan_id"] in scans:
                raise ValueError("External scan ID is ambiguous.")
            scans[row["scan_id"]] = {"path": row["scan_path"], "sha256": row["scan_sha256"]}
        return inventory

    def read_source(
        self, *, scope: Mapping[str, str], collection_id: str, collection_revision: str, document_id: str,
        position: str, before: int = 2, after: int = 8, max_bytes: int = 4096, wrap_chars: int = 240,
    ) -> dict:
        if not 0 <= before <= 20 or not 0 <= after <= 20 or not 1 <= max_bytes <= DEFAULT_MAX_READ_BYTES:
            raise ValueError("Invalid external excerpt bounds.")
        bindings = self._bindings(scope)
        if scope.get(collection_id) != collection_revision:
            raise KeyError("External source unavailable.")
        line, section = _parse_source_position(position)
        row = self._db.execute(
            _ELIGIBLE + "SELECT e.*,p.* " + _SCOPE_PAGES + """ WHERE e.collection_id=?
              AND e.document_id=? AND p.line_start<=? AND p.line_end>=?""",
            (*bindings, collection_id, document_id, line, line),
        ).fetchone()
        if row is None:
            raise KeyError("External source unavailable.")
        offset = row["line_start"] - 1
        excerpt = source_excerpt(
            {
                "urn": None, "source": row["title"], "title": row["title"],
                "date": row["date_from"], "newspaper_id": document_id, "relative_path": row["relative_path"],
            },
            row["text"].splitlines(keepends=True), line, section, offset,
            before=before, after=after, wrap_chars=wrap_chars, max_bytes=max_bytes,
        )
        return {**excerpt, "index_name": self.name, "external": self._provenance(row)}

    def _bindings(
        self, scope: Mapping[str, str], start: str | None = None, end: str | None = None,
        newspapers: list[str] | None = None,
    ) -> tuple:
        if any(self.collections.get(collection) != rev for collection, rev in scope.items()):
            raise ValueError("Public scope references a collection revision absent from this generation.")
        if start is not None:
            start = date.fromisoformat(start).isoformat()
        if end is not None:
            end = date.fromisoformat(end).isoformat()
        if start is not None and end is not None and start > end:
            raise ValueError("External date range is reversed.")
        names = json.dumps(newspapers) if newspapers is not None else None
        return json.dumps(dict(scope)), start, start, end, end, names, names

    def _hit(self, row, score, focus, wrap_chars, snippet_chars) -> dict:
        position, snippet = hit_text(row["text"], row["line_start"], focus, wrap_chars, snippet_chars)
        return {
            "newspaper": row["title"], "date": row["date_from"], "document_id": row["document_id"],
            "urn": None, "relative_path": row["relative_path"], "score": score,
            "line_start": row["line_start"], "line_end": row["line_end"],
            "position": position, "snippet": snippet,
            "index_name": self.name, "external": self._provenance(row),
        }

    @staticmethod
    def _provenance(row) -> dict:
        return {
            "collection_id": row["collection_id"], "collection_revision": row["revision"],
            "issue_id": row["issue_id"], "scan_id": row["scan_id"],
            "start_month": row["date_from"][:7], "end_month": row["date_to"][:7], "ocr_status": "unverified",
        }
