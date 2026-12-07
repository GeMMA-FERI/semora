"""Unified BM25, regular-expression, and semantic newspaper search."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

from semora.retrieval.models import SearchHit, SourceExcerpt
from semora.retrieval.publication import read_publication
from semora.retrieval.regex_search import regex_match_start, regex_query_budget
from semora.retrieval.scope import SearchScope, resolve_scope
from semora.storage import Database

DEFAULT_MAX_SNIPPET_CHARS = 600
DEFAULT_MAX_READ_BYTES = 65_536
DEFAULT_SOURCE_WRAP_CHARS = 240
DEFAULT_SEMANTIC_CANDIDATES = 10_000
URN_PREFIX = "URN:NBN:SI:doc-"
SOURCE_POSITION_PATTERN = re.compile(r"^(?P<line>[1-9][0-9]*)(?:\.(?P<section>[1-9][0-9]*))?$")


class SearchEngine:
    def __init__(
        self,
        database_path: str | Path = "indexes/semora.sqlite",
        semantic_dir: str | Path = "indexes/semantic",
        *,
        entity_dir: str | Path | None = None,
        curation_path: str | Path | None = None,
        load_semantic: bool = False,
        semantic_device: str = "cpu",
        semantic_rerank: bool = False,
        semantic_candidates: int | None = None,
        semantic_nprobe: int | None = None,
    ) -> None:
        if semantic_candidates is not None and not 20 <= semantic_candidates <= 10_000:
            raise ValueError("semantic_candidates must be between 20 and 10000.")
        if semantic_nprobe is not None and not 1 <= semantic_nprobe <= 65_536:
            raise ValueError("semantic_nprobe must be between 1 and 65536.")
        self.semantic_rerank = semantic_rerank
        self.semantic_candidates = semantic_candidates
        self.semantic_nprobe = semantic_nprobe
        self.database = Database(database_path, read_only=True)
        try:
            self.publication = read_publication(self.database.conn, Path(self.database.path))
            self._published_articles = (
                int(self.database.conn.execute("SELECT COUNT(*) FROM articles WHERE is_valid=1").fetchone()[0])
                if self.publication is not None
                else None
            )
        except BaseException:
            self.database.close()
            raise
        self.semantic_dir = Path(semantic_dir).resolve()
        self.entity_dir = (
            Path(entity_dir).resolve()
            if entity_dir is not None
            else Path(self.database.path).resolve().parent / "entities"
        )
        self.semantic_device = semantic_device
        self._semantic_index: Any = None
        self._semantic_model: Any = None
        self._semantic_mapping: sqlite3.Connection | None = None
        self._semantic_manifest: dict[str, Any] | None = None
        self.last_profile: dict[str, Any] | None = None
        self._active_profile: dict[str, Any] | None = None
        self._curation_path = Path(curation_path).resolve() if curation_path is not None else None
        self._curation_store: Any = None
        self._entity_search: Any = None
        if load_semantic:
            try:
                self.load_semantic()
            except BaseException:
                self.close()
                raise

    def close(self) -> None:
        if self._curation_store is not None:
            self._curation_store.close()
        if self._entity_search is not None:
            self._entity_search.close()
        if self._semantic_mapping is not None:
            self._semantic_mapping.close()
            self._semantic_mapping = None
        self.database.close()

    def _entities(self):
        if self._entity_search is None:
            from semora.ner.search import EntitySearch

            self._entity_search = EntitySearch(self, self.entity_dir)
        return self._entity_search

    def configure_curation(self, path: str | Path | None) -> None:
        """Select an existing read-only sidecar; never initialize or migrate it."""
        selected = Path(path).resolve() if path is not None else None
        if selected == self._curation_path:
            return
        if self._curation_store is not None:
            self._curation_store.close()
            self._curation_store = None
        self._curation_path = selected

    def search_entities(self, query: str) -> dict:
        if self._curation_path is not None:
            return self._curated().discovery(query)
        return self._entities().search_entities(query)

    def search_entity_articles(
        self, entity: str | None = None, *, group_id=None, curation_revision=None, **options
    ) -> dict:
        if (entity is None) == (group_id is None):
            raise ValueError("Supply exactly one of entity or group_id.")
        if group_id is not None:
            return self._curated().articles(group_id, curation_revision=curation_revision, **options)
        if curation_revision is not None:
            raise ValueError("curation_revision requires group_id.")
        return self._entities().search_entity_articles(entity, **options)

    def _curated(self):
        from semora.curation import CurationStore
        from semora.curation.retrieval import CuratedRetrieval

        if self._curation_path is None or self.publication is None:
            raise ValueError("Curated retrieval requires an enabled store and a published corpus.")
        if self._curation_store is None:
            self._curation_store = CurationStore(
                self._curation_path, corpus_id=self.publication["corpus_id"], read_only=True
            )
        return CuratedRetrieval(self._entities(), self._curation_store)

    @property
    def semantic_loaded(self) -> bool:
        return self._semantic_index is not None

    def index_status(self) -> dict[str, dict[str, Any]]:
        """Return inexpensive readiness information from index state records."""
        bm25 = self.database.conn.execute(
            "SELECT indexed_articles, complete, updated_at FROM article_fts_state WHERE state_id = 1"
        ).fetchone()
        lemma = self.database.conn.execute(
            """
            SELECT surface_articles, processed_articles, indexed_articles,
                   pipeline_type, complete, updated_at
            FROM article_lemma_index_state
            WHERE state_id = 1
            """
        ).fetchone()
        semantic_files = self._semantic_files()
        semantic_available = all(path.is_file() for path in semantic_files.values())
        semantic: dict[str, Any] = {
            "available": semantic_available,
            "complete": semantic_available,
            "loaded": self.semantic_loaded,
        }
        if semantic_available:
            manifest = json.loads(semantic_files["manifest"].read_text(encoding="utf-8"))
            if self.publication is not None:
                if not isinstance(manifest.get("store_config"), dict):
                    raise ValueError("Serving semantic generation has no store configuration.")
                manifest = {**manifest["store_config"], **manifest}
            semantic.update(
                complete=bool(manifest.get("index_complete", True)),
                model_id=manifest.get("model_id"),
                chunks=manifest.get("chunks"),
                dimensions=manifest.get("dimensions"),
                created_at=manifest.get("created_at"),
            )
        status = {
            "bm25": {
                "available": bm25 is not None and int(bm25["indexed_articles"]) > 0,
                "complete": bool(bm25["complete"]) if bm25 else False,
                "indexed_articles": int(bm25["indexed_articles"]) if bm25 else 0,
                "updated_at": bm25["updated_at"] if bm25 else None,
            },
            "lemma": {
                "available": lemma is not None and int(lemma["indexed_articles"]) > 0,
                "complete": bool(lemma["complete"]) if lemma else False,
                "surface_articles": int(lemma["surface_articles"]) if lemma else 0,
                "processed_articles": int(lemma["processed_articles"]) if lemma else 0,
                "indexed_articles": int(lemma["indexed_articles"]) if lemma else 0,
                "pipeline_type": lemma["pipeline_type"] if lemma else None,
                "updated_at": lemma["updated_at"] if lemma else None,
            },
            "semantic": semantic,
        }
        if self.publication is not None:
            count = self._published_articles
            assert count is not None
            revision = self.publication["publication_id"]
            status["bm25"].update(
                available=count > 0,
                complete=True,
                indexed_articles=count,
                updated_at=None,
                publication_id=revision,
            )
            status["lemma"].update(
                available=count > 0,
                complete=True,
                surface_articles=count,
                processed_articles=count,
                indexed_articles=count,
                updated_at=None,
                publication_id=revision,
            )
            status["semantic"]["publication_id"] = revision
            scope = self.publication.get("entity_scope", "complete")
            status["entities"] = {
                "available": True,
                "complete": scope == "complete",
                "scope": scope,
                "publication_id": revision,
            }
        return status

    def load_semantic(self) -> None:
        if self._semantic_index is not None:
            return
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Semantic search requires the 'retrieval' extra.") from exc
        semantic_files = self._semantic_files()
        manifest_path = semantic_files["manifest"]
        index_path = semantic_files["index"]
        mapping_path = semantic_files["mapping"]
        if not manifest_path.is_file() or not index_path.is_file() or not mapping_path.is_file():
            raise FileNotFoundError(f"Semantic index is incomplete: {self.semantic_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.publication is not None:
            reference = self.publication["semantic"]
            if (
                manifest.get("format") != "semora.semantic.faiss-generation.v1"
                or manifest.get("generation") != reference["generation"]
                or manifest.get("corpus_id") != self.publication["corpus_id"]
                or manifest.get("chunks") != reference["chunks"]
                or manifest.get("index_sha256") != reference["index_sha256"]
                or manifest.get("index_complete") is not True
            ):
                raise ValueError("Serving semantic generation differs from the publication pointer.")
            if not isinstance(manifest.get("store_config"), dict):
                raise ValueError("Serving semantic generation has no store configuration.")
            manifest = {**manifest["store_config"], **manifest}
        index = _read_faiss_index(faiss, index_path)
        if index.ntotal != int(manifest.get("chunks", -1)):
            raise ValueError("FAISS index and semantic manifest contain different numbers of entries.")
        if index.d != int(manifest["dimensions"]):
            raise ValueError("FAISS index and semantic manifest have different dimensions.")
        faiss_config = manifest.get("faiss", {})
        if hasattr(index, "nprobe"):
            index.nprobe = self.semantic_nprobe or int(faiss_config.get("nprobe", 32))
            if index.nprobe > index.nlist:
                raise ValueError("semantic_nprobe exceeds the index cluster count.")
        model_options: dict[str, Any] = {
            "truncate_dim": int(manifest["dimensions"]),
            "device": self.semantic_device,
        }
        if manifest.get("model_revision") is not None:
            model_options["revision"] = manifest["model_revision"]
        mapping = sqlite3.connect(f"{mapping_path.as_uri()}?mode=ro", uri=True)
        mapping.row_factory = sqlite3.Row
        try:
            mapped_chunks = int(mapping.execute("SELECT COUNT(*) FROM semantic_chunks").fetchone()[0])
            if index.ntotal > mapped_chunks:
                raise ValueError("FAISS index and chunk ID mapping contain different numbers of entries.")
            model = SentenceTransformer(manifest["model_id"], **model_options)
        except BaseException:
            mapping.close()
            raise
        # Publish only a fully loaded runtime, so a failed load can safely be retried.
        self._semantic_manifest = manifest
        self._semantic_mapping = mapping
        self._semantic_model = model
        self._semantic_index = index

    def _semantic_files(self) -> dict[str, Path]:
        directory = self.semantic_dir
        if self.publication is not None:
            generations = directory / "generations"
            if generations.is_symlink():
                raise ValueError("Semantic generations directory must not be a symlink.")
            directory = directory / "generations" / self.publication["semantic"]["generation"]
            if directory.is_symlink():
                raise ValueError("Serving semantic generation must not be a symlink.")
        return {
            "manifest": directory / "manifest.json",
            "index": directory / "index.faiss",
            "mapping": self.semantic_dir / "mapping.sqlite",
        }

    def read_source(
        self,
        document_id: str,
        line_start: int | None = None,
        line_end: int | None = None,
        *,
        position: str | None = None,
        before: int = 2,
        after: int = 8,
        wrap_chars: int = DEFAULT_SOURCE_WRAP_CHARS,
        max_bytes: int = DEFAULT_MAX_READ_BYTES,
    ) -> SourceExcerpt:
        """Read bounded physical lines or a deterministic wrapped source position."""
        if not document_id.strip():
            raise ValueError("document_id must not be empty.")
        if not 1 <= max_bytes <= DEFAULT_MAX_READ_BYTES:
            raise ValueError(f"max_bytes must be between 1 and {DEFAULT_MAX_READ_BYTES}.")
        if before < 0 or after < 0:
            raise ValueError("before and after must be non-negative.")
        if wrap_chars < 40:
            raise ValueError("wrap_chars must be at least 40.")
        if position is None:
            if line_start is None or line_end is None:
                raise ValueError("line_start and line_end are required without position.")
            if line_start < 1:
                raise ValueError("line_start must be at least 1.")
            if line_end < line_start:
                raise ValueError("line_end must be greater than or equal to line_start.")
        elif line_start is not None or line_end is not None:
            raise ValueError("position cannot be combined with line_start or line_end.")

        full_urn = document_id if document_id.startswith(URN_PREFIX) else URN_PREFIX + document_id
        rows = self.database.conn.execute(
            """
            SELECT newspaper_id, content, source, title, date, urn, relative_path
            FROM newspapers
            WHERE urn = ?
            LIMIT 2
            """,
            (full_urn,),
        ).fetchall()
        if not rows:
            rows = self.database.conn.execute(
                """
                SELECT newspaper_id, content, source, title, date, urn, relative_path
                FROM newspapers
                WHERE newspaper_id = ?
                LIMIT 1
                """,
                (document_id,),
            ).fetchall()
        if not rows:
            raise KeyError(f"Unknown document_id: {document_id}")
        if len(rows) > 1:
            raise ValueError(f"document_id is not unique: {document_id}")

        row = rows[0]
        lines = str(row["content"]).splitlines(keepends=True)
        if position is not None:
            return _read_wrapped_source(
                row,
                lines,
                position,
                before=before,
                after=after,
                wrap_chars=wrap_chars,
                max_bytes=max_bytes,
            )
        assert line_start is not None and line_end is not None
        if line_start > len(lines):
            raise ValueError(f"line_start exceeds the document's {len(lines)} lines.")
        bounded_end = min(line_end, len(lines))
        text, returned_lines, truncated = _bounded_source_lines(
            lines[line_start - 1 : bounded_end],
            max_bytes,
        )
        urn = str(row["urn"]) if row["urn"] else None
        return SourceExcerpt(
            newspaper=row["source"] or row["title"],
            date=row["date"],
            document_id=_document_id(urn, str(row["newspaper_id"])),
            urn=urn,
            relative_path=str(row["relative_path"] or ""),
            line_start=line_start,
            line_end=line_start + returned_lines - 1,
            position_start=None,
            position_end=None,
            text=text,
            truncated=truncated or bounded_end < line_end,
        )

    def search(
        self,
        mode: str,
        query: str,
        *,
        limit: int = 10,
        before: int = 0,
        after: int = 0,
        context_lines: int = 0,
        ignore_case: bool = False,
        newspaper: str | None = None,
        newspapers: list[str] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        lemma_weight: float = 1.0,
        offset: int = 0,
        max_snippet_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
        source_wrap_chars: int = DEFAULT_SOURCE_WRAP_CHARS,
        profile: bool = False,
    ) -> list[SearchHit]:
        if newspapers is not None:
            if mode != "semantic" or newspaper is not None:
                raise ValueError("newspapers is supported only for semantic search without newspaper.")
            if not 1 <= len(newspapers) <= 100 or any(
                not isinstance(name, str) or not name.strip() or len(name) > 200 for name in newspapers
            ):
                raise ValueError("Select between 1 and 100 nonblank newspaper titles.")
        if limit < 1 or offset < 0 or before < 0 or after < 0 or context_lines < 0:
            raise ValueError("limit must be positive; offset and context values must be non-negative.")
        if lemma_weight < 0:
            raise ValueError("lemma_weight must be non-negative.")
        if max_snippet_chars < 1:
            raise ValueError("max_snippet_chars must be positive.")
        if source_wrap_chars < 40:
            raise ValueError("source_wrap_chars must be at least 40.")
        search_started = time.perf_counter()
        self.last_profile = None
        self._active_profile = (
            {
                "mode": mode,
                "query": query,
                "limit": limit,
                "offset": offset,
                "filters": {
                    "newspaper": newspaper,
                    "date_from": date_from,
                    "date_to": date_to,
                },
                "timings_seconds": {},
                "query_plans": {},
            }
            if profile
            else None
        )
        retrieval_started = time.perf_counter()
        if mode == "bm25":
            matches = self._search_bm25(query, limit, newspaper, date_from, date_to, offset)
        elif mode == "bm25-lemma":
            matches = self._search_lemma_bm25(query, limit, newspaper, date_from, date_to, offset)
        elif mode == "bm25-combined":
            matches = self._search_combined_bm25(
                query,
                limit,
                newspaper,
                date_from,
                date_to,
                lemma_weight,
                offset,
            )
        elif mode == "regex":
            with regex_query_budget(self.database.conn):
                matches = self._search_regex(
                    query,
                    limit,
                    ignore_case=ignore_case,
                    newspaper=newspaper,
                    date_from=date_from,
                    date_to=date_to,
                )
        elif mode == "semantic":
            matches = self._search_semantic(
                query, limit, newspapers if newspapers is not None else newspaper, date_from, date_to, offset
            )
        else:
            raise ValueError(f"Unknown search mode: {mode}")
        self._record_profile_time("retrieval", retrieval_started)
        hit_build_started = time.perf_counter()
        hits = [
            self._make_hit(
                row,
                score,
                before=before,
                after=after,
                context_lines=context_lines,
                max_snippet_chars=max_snippet_chars,
                source_wrap_chars=source_wrap_chars,
            )
            for row, score in matches
        ]
        self._record_profile_time("hit_building", hit_build_started)
        if self._active_profile is not None:
            self._active_profile["returned_hits"] = len(hits)
            self._active_profile["sqlite"] = self._sqlite_profile()
            self._active_profile["timings_seconds"]["total"] = time.perf_counter() - search_started
            self.last_profile = self._active_profile
            self._active_profile = None
        return hits

    def _search_bm25(
        self,
        query: str,
        limit: int,
        newspaper: str | None,
        date_from: str | None,
        date_to: str | None,
        offset: int = 0,
    ) -> list[tuple[Any, float]]:
        return self._materialize_matches(
            self._search_fts(
                "article_fts",
                query,
                limit,
                newspaper,
                date_from,
                date_to,
                offset,
                focus_query=query,
            )
        )

    def _search_lemma_bm25(
        self,
        query: str,
        limit: int,
        newspaper: str | None,
        date_from: str | None,
        date_to: str | None,
        offset: int = 0,
    ) -> list[tuple[Any, float]]:
        self._require_lemma_index()
        return self._materialize_matches(
            self._search_fts(
                "article_lemma_fts",
                query,
                limit,
                newspaper,
                date_from,
                date_to,
                offset,
                focus_query=query,
            )
        )

    def _search_combined_bm25(
        self,
        query: str,
        limit: int,
        newspaper: str | None,
        date_from: str | None,
        date_to: str | None,
        lemma_weight: float,
        offset: int = 0,
    ) -> list[tuple[Any, float]]:
        requested = offset + limit
        candidate_limit = max(50, requested * 5)
        scope = resolve_scope(self.database.conn, newspaper, date_from, date_to)
        surface = self._search_fts(
            "article_fts",
            query,
            candidate_limit,
            newspaper,
            date_from,
            date_to,
            0,
            focus_query=query,
            scope=scope,
        )
        self._require_lemma_index()
        lemma = self._search_fts(
            "article_lemma_fts",
            query,
            candidate_limit,
            newspaper,
            date_from,
            date_to,
            0,
            focus_query=query,
            scope=scope,
        )
        combined: dict[str, tuple[Any, float]] = {}
        for row, score in surface:
            combined[str(row["article_id"])] = (row, score)
        for row, score in lemma:
            article_id = str(row["article_id"])
            previous = combined.get(article_id)
            combined[article_id] = (row, lemma_weight * score + (previous[1] if previous else 0.0))
        ranked = sorted(
            combined.values(),
            key=lambda item: (-item[1], str(item[0]["article_id"])),
        )
        return self._materialize_matches(ranked[offset:requested])

    def _search_fts(
        self,
        table: str,
        query: str,
        limit: int,
        newspaper: str | None,
        date_from: str | None,
        date_to: str | None,
        offset: int,
        *,
        focus_query: str,
        scope: SearchScope | None = None,
    ) -> list[tuple[Any, float]]:
        if table not in {"article_fts", "article_lemma_fts"}:
            raise ValueError(f"Unsupported FTS table: {table}")
        scope = scope if scope is not None else resolve_scope(self.database.conn, newspaper, date_from, date_to)
        if scope.narrow:
            issues, issue_parameters = scope.issues_cte()
            # Keep the original FTS table: row-ID restriction changes eligible
            # documents without changing BM25's corpus statistics or weights.
            sql = f"""
                WITH {issues}, selected_articles AS MATERIALIZED (
                    SELECT m.fts_id, a.article_id
                    FROM selected_issues AS i
                    CROSS JOIN articles AS a ON a.newspaper_id=i.newspaper_id
                    JOIN article_fts_map AS m ON m.article_id=a.article_id
                    WHERE a.is_valid=1
                )
                SELECT selected_articles.article_id, bm25({table}, 2.0, 1.0) AS rank
                FROM {table}
                JOIN selected_articles ON selected_articles.fts_id={table}.rowid
                WHERE {table} MATCH ?
                  AND {table}.rowid IN (SELECT fts_id FROM selected_articles)
                ORDER BY rank, selected_articles.article_id
                LIMIT ? OFFSET ?
            """
            parameters = (*issue_parameters, query, limit, offset)
        else:
            predicate, filter_parameters = scope.filter_sql()
            sql = f"""
                SELECT articles.article_id, bm25({table}, 2.0, 1.0) AS rank
                FROM {table}
                JOIN article_fts_map ON article_fts_map.fts_id={table}.rowid
                JOIN articles ON articles.article_id=article_fts_map.article_id
                JOIN newspapers ON newspapers.newspaper_id=articles.newspaper_id
                WHERE {table} MATCH ? AND articles.is_valid=1 AND {predicate}
                ORDER BY rank, articles.article_id
                LIMIT ? OFFSET ?
            """
            parameters = (query, *filter_parameters, limit, offset)
        if self._active_profile is not None:
            plan_started = time.perf_counter()
            plan = self.database.conn.execute(f"EXPLAIN QUERY PLAN {sql}", parameters).fetchall()
            self._active_profile["query_plans"][table] = [str(row["detail"]) for row in plan]
            self._active_profile.setdefault("fts_strategies", {})[table] = (
                "scope-first" if scope.narrow else "text-first"
            )
            self._record_profile_time("query_planning", plan_started)
        sql_started = time.perf_counter()
        if scope.narrow:
            # An empty row-ID list otherwise bypasses FTS query parsing. An
            # exact one-row seek preserves malformed-query errors without a
            # global match scan, even when the selected scope has no FTS rows.
            self.database.conn.execute(
                f"SELECT rowid FROM {table} WHERE {table} MATCH ? AND rowid=0 LIMIT 1",
                (query,),
            ).fetchall()
        rows = self.database.conn.execute(sql, parameters).fetchall()
        self._record_profile_time(f"{table}_sql", sql_started)
        result_started = time.perf_counter()
        results = [
            ({"article_id": row["article_id"], "rank": row["rank"], "_focus_query": focus_query}, -float(row["rank"]))
            for row in rows
        ]
        self._record_profile_time("fts_result_processing", result_started)
        return results

    def _materialize_matches(self, matches: list[tuple[Any, float]]) -> list[tuple[Any, float]]:
        newspaper_contents: dict[str, str] = {}
        return [(self._materialize_match(row, newspaper_contents), score) for row, score in matches]

    def _materialize_match(self, row: Any, newspaper_contents: dict[str, str] | None = None) -> dict[str, Any]:
        """Fetch article text only after selection, sharing issue text per result page."""
        full = self.database.conn.execute(
            """
            SELECT articles.*, articles.title AS article_title,
                   newspapers.source, newspapers.title AS newspaper_title,
                   newspapers.date, newspapers.urn, newspapers.newspaper_id AS document_id,
                   newspapers.relative_path
            FROM articles JOIN newspapers ON newspapers.newspaper_id=articles.newspaper_id
            WHERE articles.article_id=? AND articles.is_valid=1
            """,
            (row["article_id"],),
        ).fetchone()
        if full is None:
            raise ValueError("Article changed during retrieval; restart search.")
        match = dict(full)
        contents = newspaper_contents if newspaper_contents is not None else {}
        issue = str(match["document_id"])
        if issue not in contents:
            source = self.database.conn.execute(
                "SELECT content FROM newspapers WHERE newspaper_id=?",
                (issue,),
            ).fetchone()
            if source is None:
                raise ValueError("Newspaper changed during retrieval; restart search.")
            contents[issue] = str(source["content"])
        match["newspaper_content"] = contents[issue]
        if "_focus_char" in row.keys():
            match["_focus_char"] = row["_focus_char"]
        elif "_focus_query" in row.keys():
            match["_focus_char"] = _query_focus_char(match, str(row["_focus_query"]))
        if "rank" in row.keys():
            match["rank"] = row["rank"]
        return match

    def _record_profile_time(self, name: str, started: float) -> None:
        if self._active_profile is None:
            return
        timings = self._active_profile["timings_seconds"]
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - started

    def _sqlite_profile(self) -> dict[str, Any]:
        profile = self._active_profile
        assert profile is not None
        page_size = int(self.database.conn.execute("PRAGMA page_size").fetchone()[0])
        page_count = int(self.database.conn.execute("PRAGMA page_count").fetchone()[0])
        cache_setting = int(self.database.conn.execute("PRAGMA cache_size").fetchone()[0])
        mmap_size = int(self.database.conn.execute("PRAGMA mmap_size").fetchone()[0])
        cache_bytes = abs(cache_setting) * 1024 if cache_setting < 0 else cache_setting * page_size
        plans = [
            step
            for name, plan in profile["query_plans"].items()
            if name in {"article_fts", "article_lemma_fts"}
            for step in plan
        ]
        warnings = []
        if cache_bytes < 64 * 1024**2:
            warnings.append("SQLite page cache is below 64 MiB; random joins may repeatedly read from disk.")
        if mmap_size == 0:
            warnings.append("SQLite memory-mapped I/O is disabled.")
        if any("USE TEMP B-TREE FOR ORDER BY" in step for step in plans):
            strategies = profile.get("fts_strategies", {})
            if strategies and all(strategy == "scope-first" for strategy in strategies.values()):
                warnings.append("SQLite sorts scoped FTS matches by BM25 rank before LIMIT.")
            else:
                warnings.append(
                    "SQLite sorts eligible FTS matches by BM25 rank before LIMIT; "
                    "broad common-term searches can be expensive."
                )
        return {
            "database_size_bytes": page_size * page_count,
            "page_size_bytes": page_size,
            "page_count": page_count,
            "cache_size_bytes": cache_bytes,
            "mmap_size_bytes": mmap_size,
            "warnings": warnings,
        }

    def _require_lemma_index(self) -> None:
        state = self.database.conn.execute(
            "SELECT indexed_articles FROM article_lemma_index_state WHERE state_id = 1"
        ).fetchone()
        if state is None or int(state["indexed_articles"]) == 0:
            raise ValueError("Build the lemma index with 'semora index lemma' before lemma search.")

    def _search_regex(
        self,
        pattern: str,
        limit: int,
        *,
        ignore_case: bool,
        newspaper: str | None,
        date_from: str | None,
        date_to: str | None,
    ) -> list[tuple[Any, float]]:
        from collections.abc import Iterator


        match_start = regex_match_start(pattern, ignore_case=ignore_case)
        connection = self.database.conn
        scope = resolve_scope(connection, newspaper, date_from, date_to)
        if self._active_profile is not None:
            self._active_profile["regex_articles_examined"] = 0
        if scope.filtered and scope.issue_ids == ():
            return []

        if scope.filtered:
            issue_cte, parameters = scope.issues_cte()
            candidate_sql = f"""
                WITH {issue_cte}
                SELECT articles.article_id
                FROM selected_issues
                CROSS JOIN articles ON articles.newspaper_id = selected_issues.newspaper_id
                WHERE articles.is_valid = 1
                ORDER BY articles.article_id
            """
        else:
            parameters = ()
            candidate_sql = """
                SELECT article_id, content, char_end FROM articles
                WHERE is_valid = 1 ORDER BY article_id
            """
        if self._active_profile is not None:
            self._active_profile["query_plans"]["regex_candidates"] = [
                str(row["detail"])
                for row in connection.execute("EXPLAIN QUERY PLAN " + candidate_sql, parameters)
            ]

        def article_rows() -> Iterator[sqlite3.Row]:
            candidates = connection.execute(candidate_sql, parameters)
            try:
                if not scope.filtered:
                    yield from candidates
                    return
                # Sort only IDs in the scoped candidate query, never article/source
                # blobs. Bounded reads preserve global article order across issues.
                batch_size = min(64, limit)
                while batch := candidates.fetchmany(batch_size):
                    ids = tuple(row["article_id"] for row in batch)
                    placeholders = ",".join("?" for _ in ids)
                    rows = connection.execute(
                        "SELECT article_id,content,char_end FROM articles WHERE article_id IN ("
                        + placeholders
                        + ") ORDER BY article_id",
                        ids,
                    )
                    try:
                        yield from rows
                    finally:
                        rows.close()
            finally:
                candidates.close()

        selected: list[dict[str, Any]] = []
        rows = article_rows()
        try:
            for article in rows:
                if self._active_profile is not None:
                    self._active_profile["regex_articles_examined"] += 1
                focus = match_start(str(article["content"]))
                if focus is None:
                    continue
                content_start = int(article["char_end"]) - len(str(article["content"]))
                selected.append(
                    {"article_id": article["article_id"], "_focus_char": content_start + focus}
                )
                if len(selected) >= limit:
                    break
        finally:
            rows.close()
        newspaper_contents: dict[str, str] = {}
        return [(self._materialize_match(row, newspaper_contents), 1.0) for row in selected]

    def _search_semantic(
        self,
        query: str,
        limit: int,
        newspaper: str | list[str] | None,
        date_from: str | None,
        date_to: str | None,
        offset: int = 0,
    ) -> list[tuple[Any, float]]:
        self.load_semantic()
        import numpy as np

        assert self._semantic_manifest is not None
        maximum_candidates = min(int(self._semantic_index.ntotal), DEFAULT_SEMANTIC_CANDIDATES)
        if offset >= maximum_candidates:
            return []
        encode = getattr(self._semantic_model, "encode_query", self._semantic_model.encode)
        vector = encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        dimensions = int(self._semantic_manifest["dimensions"])
        vector = np.asarray(vector, dtype="float32")
        if vector.ndim != 2 or vector.shape[0] != 1 or vector.shape[1] < dimensions:
            raise ValueError("Embedding model returned an invalid query vector shape.")
        vector = np.ascontiguousarray(vector[:, :dimensions])
        norms = np.linalg.norm(vector, axis=1, keepdims=True)
        if not np.isfinite(vector).all() or np.any(norms == 0):
            raise ValueError("Embedding model returned an invalid query vector.")
        vector /= norms
        if self.semantic_rerank or self.semantic_candidates is not None:
            return self._rank_semantic_candidates(vector, limit, offset, newspaper, date_from, date_to)
        wanted = offset + limit
        candidate_limit = min(maximum_candidates, wanted * 20)
        while True:
            scores, indices = self._semantic_index.search(vector, candidate_limit)
            vector_ids = [int(index) for index in indices[0] if index >= 0]
            chunk_ids = self._semantic_chunk_id_map(vector_ids)
            rows = self._chunk_rows([chunk_ids[index] for index in vector_ids if index in chunk_ids])
            results: list[tuple[Any, float]] = []
            seen_articles: set[str] = set()
            for score, index in zip(scores[0], indices[0], strict=True):
                if index < 0:
                    continue
                chunk_id = chunk_ids.get(int(index))
                row = rows.get(chunk_id) if chunk_id is not None else None
                if (
                    row is not None
                    and str(row["article_id"]) not in seen_articles
                    and _matches_filters(row, newspaper, date_from, date_to)
                ):
                    seen_articles.add(str(row["article_id"]))
                    results.append((row, float(score)))
                    if len(results) >= wanted:
                        return results[offset:wanted]
            if candidate_limit >= maximum_candidates:
                return results[offset:wanted]
            candidate_limit = min(maximum_candidates, candidate_limit * 2)

    def _rank_semantic_candidates(self, vector, limit, offset, newspaper, date_from, date_to):
        count = min(int(self._semantic_index.ntotal), self.semantic_candidates or 500)
        if not count or offset >= count:
            return []
        scores, indices = self._semantic_index.search(vector, count)
        ids = [int(index) for index in indices[0] if index >= 0]
        chunks = self._semantic_chunk_id_map(ids)
        rows = self._chunk_rows(list(chunks.values()))
        eligible = {
            index: rows[chunks[index]]
            for index in ids
            if index in chunks
            and chunks[index] in rows
            and _matches_filters(rows[chunks[index]], newspaper, date_from, date_to)
        }
        if self.semantic_rerank:
            from semora.retrieval.semantic_rerank import rerank_candidates

            assert self._semantic_mapping is not None
            ranked = rerank_candidates(self._semantic_mapping, self.semantic_dir, vector, list(eligible))
        else:
            ranked = sorted(
                (
                    (int(index), float(score))
                    for index, score in zip(indices[0], scores[0], strict=True)
                    if int(index) in eligible
                ),
                key=lambda item: (-item[1], item[0]),
            )
        result, seen = [], set()
        for index, score in ranked:
            row = eligible[index]
            article = str(row["article_id"])
            if article not in seen:
                seen.add(article)
                result.append((row, score))
        return result[offset : offset + limit]

    def semantic_settings(self) -> dict:
        return {
            "rerank_enabled": self.semantic_rerank,
            "candidates": self.semantic_candidates or (500 if self.semantic_rerank else DEFAULT_SEMANTIC_CANDIDATES),
            "nprobe": int(getattr(self._semantic_index, "nprobe", self.semantic_nprobe or 32)),
        }

    def _semantic_chunk_id_map(self, vector_ids: list[int]) -> dict[int, str]:
        if self._semantic_mapping is None or not vector_ids:
            return {}
        result: dict[int, str] = {}
        unique = list(dict.fromkeys(vector_ids))
        for start in range(0, len(unique), 900):
            batch = unique[start : start + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = self._semantic_mapping.execute(
                f"SELECT vector_id, chunk_id FROM semantic_chunks WHERE vector_id IN ({placeholders})",
                batch,
            ).fetchall()
            result.update({int(row["vector_id"]): str(row["chunk_id"]) for row in rows})
        return result

    def _chunk_rows(self, chunk_ids: list[str]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        unique = list(dict.fromkeys(chunk_ids))
        for start in range(0, len(unique), 900):
            batch = unique[start : start + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = self.database.conn.execute(
                f"""
                SELECT chunks.*, articles.title AS article_title,
                       newspapers.source, newspapers.title AS newspaper_title,
                       newspapers.date, newspapers.urn, newspapers.newspaper_id AS document_id,
                       newspapers.relative_path
                FROM chunks
                JOIN articles ON articles.article_id = chunks.article_id
                JOIN newspapers ON newspapers.newspaper_id = articles.newspaper_id
                WHERE chunks.chunk_id IN ({placeholders})
                  AND articles.is_valid = 1
                """,
                batch,
            ).fetchall()
            result.update({str(row["chunk_id"]): row for row in rows})
        return result

    def _make_hit(
        self,
        row: Any,
        score: float,
        *,
        before: int,
        after: int,
        context_lines: int,
        max_snippet_chars: int,
        source_wrap_chars: int,
    ) -> SearchHit:
        if "chunk_index" in row.keys():
            span = self.database.conn.execute(
                """
                SELECT MIN(line_start) AS line_start, MAX(line_end) AS line_end
                FROM chunks
                WHERE article_id = ?
                  AND chunk_index BETWEEN ? AND ?
                """,
                (
                    row["article_id"],
                    max(0, int(row["chunk_index"]) - before),
                    int(row["chunk_index"]) + after,
                ),
            ).fetchone()
            base_start = int(span["line_start"] or row["line_start"])
            base_end = int(span["line_end"] or row["line_end"])
        else:
            base_start = int(row["line_start"])
            base_end = int(row["line_end"])
        focus_char = int(
            row.get("_focus_char", (int(row["char_start"]) + int(row["char_end"])) // 2)
            if isinstance(row, dict)
            else (int(row["char_start"]) + int(row["char_end"])) // 2
        )
        line_start = max(1, base_start - context_lines)
        line_end = base_end + context_lines
        if "newspaper_content" in row.keys():
            newspaper_content = row["newspaper_content"]
        else:
            newspaper_content = self.database.conn.execute(
                """
                SELECT newspapers.content AS content FROM newspapers
                JOIN articles ON articles.newspaper_id = newspapers.newspaper_id
                WHERE articles.article_id = ?
                """,
                (row["article_id"],),
            ).fetchone()["content"]
        snippet, line_start, line_end = _trim_source_span(
            str(newspaper_content),
            line_start,
            line_end,
            focus_char,
            max_snippet_chars,
        )
        return SearchHit(
            newspaper=row["source"] or row["newspaper_title"],
            date=row["date"],
            document_id=_document_id(row["urn"], str(row["document_id"])),
            relative_path=row["relative_path"] or "",
            score=score,
            line_start=line_start,
            line_end=line_end,
            position=_source_position(str(newspaper_content), focus_char, source_wrap_chars),
            snippet=snippet,
            article_title=row["article_title"],
            urn=row["urn"],
        )


def _document_id(urn: str | None, fallback: str) -> str:
    if urn and urn.startswith(URN_PREFIX):
        return urn[len(URN_PREFIX) :]
    return urn or fallback


def _bounded_source_lines(lines: list[str], max_bytes: int) -> tuple[str, int, bool]:
    parts: list[str] = []
    used_bytes = 0
    for line in lines:
        encoded = line.encode("utf-8")
        remaining = max_bytes - used_bytes
        if remaining == 0:
            return "".join(parts), len(parts), True
        if len(encoded) <= remaining:
            parts.append(line)
            used_bytes += len(encoded)
            continue
        parts.append(encoded[:remaining].decode("utf-8", errors="ignore"))
        return "".join(parts), len(parts), True
    return "".join(parts), len(parts), False


def _read_wrapped_source(
    row: Any,
    lines: list[str],
    position: str,
    *,
    before: int,
    after: int,
    wrap_chars: int,
    max_bytes: int,
    line_offset: int = 0,
) -> SourceExcerpt:
    physical_line, section = _parse_source_position(position)
    if physical_line > len(lines):
        raise ValueError(f"position exceeds the document's {len(lines)} physical lines.")
    target_sections = _wrap_source_line(lines[physical_line - 1], wrap_chars)
    if section > len(target_sections):
        raise ValueError(
            f"position {position} exceeds physical line {physical_line}'s {len(target_sections)} wrapped sections."
        )

    anchor = (physical_line, section, target_sections[section - 1])
    preceding = _adjacent_wrapped_sections(lines, physical_line, section, wrap_chars, count=before, direction=-1)
    following = _adjacent_wrapped_sections(lines, physical_line, section, wrap_chars, count=after, direction=1)
    selected = [anchor]
    used_bytes = len(_format_wrapped_section(anchor, line_offset).encode("utf-8"))
    if used_bytes > max_bytes:
        raise ValueError("max_bytes is too small for one wrapped source line.")
    before_open = True
    after_open = True
    truncated = False
    for distance in range(1, max(before, after) + 1):
        candidates = (
            ("before", preceding[-distance]) if before_open and distance <= len(preceding) else None,
            ("after", following[distance - 1]) if after_open and distance <= len(following) else None,
        )
        for candidate_entry in candidates:
            if candidate_entry is None:
                continue
            direction, candidate = candidate_entry
            size = len(_format_wrapped_section(candidate, line_offset).encode("utf-8"))
            if used_bytes + size <= max_bytes:
                selected.append(candidate)
                used_bytes += size
            else:
                truncated = True
                if direction == "before":
                    before_open = False
                else:
                    after_open = False
    selected.sort(key=lambda item: (item[0], item[1]))
    text = "".join(_format_wrapped_section(item, line_offset) for item in selected)
    first_line, first_section, _ = selected[0]
    last_line, last_section, _ = selected[-1]
    has_before = first_line > 1 or first_section > 1
    last_sections = _wrap_source_line(lines[last_line - 1], wrap_chars)
    has_after = last_line < len(lines) or last_section < len(last_sections)
    urn = str(row["urn"]) if row["urn"] else None
    return SourceExcerpt(
        newspaper=row["source"] or row["title"],
        date=row["date"],
        document_id=_document_id(urn, str(row["newspaper_id"])),
        urn=urn,
        relative_path=str(row["relative_path"] or ""),
        line_start=first_line + line_offset,
        line_end=last_line + line_offset,
        position_start=f"{first_line + line_offset}.{first_section}",
        position_end=f"{last_line + line_offset}.{last_section}",
        text=text,
        truncated=truncated,
        has_before=has_before,
        has_after=has_after,
    )


def _parse_source_position(position: str) -> tuple[int, int]:
    match = SOURCE_POSITION_PATTERN.fullmatch(position.strip())
    if match is None:
        raise ValueError("position must use physical-line.wrapped-section format, such as 334.7.")
    return int(match.group("line")), int(match.group("section") or 1)


def _wrap_source_line(line: str, width: int) -> list[str]:
    body = line.rstrip("\r\n")
    if not body:
        return [""]
    sections: list[str] = []
    start = 0
    while start < len(body):
        end = min(start + width, len(body))
        if end < len(body):
            whitespace = max(body.rfind(" ", start, end), body.rfind("\t", start, end))
            if whitespace > start:
                end = whitespace + 1
        sections.append(body[start:end])
        start = end
    return sections


def _source_position(source: str, focus_char: int, wrap_chars: int) -> str:
    focus_char = min(max(0, focus_char), max(0, len(source) - 1))
    physical_line = source.count("\n", 0, focus_char) + 1
    line_start = source.rfind("\n", 0, focus_char) + 1
    offset = focus_char - line_start
    sections = _wrap_source_line(source[line_start:].split("\n", 1)[0], wrap_chars)
    consumed = 0
    section = 1
    for index, value in enumerate(sections, start=1):
        consumed += len(value)
        section = index
        if offset < consumed:
            break
    return f"{physical_line}.{section}"


def _adjacent_wrapped_sections(
    lines: list[str],
    physical_line: int,
    section: int,
    wrap_chars: int,
    *,
    count: int,
    direction: int,
) -> list[tuple[int, int, str]]:
    result: list[tuple[int, int, str]] = []
    line_number = physical_line
    section_number = section + direction
    while len(result) < count:
        sections = _wrap_source_line(lines[line_number - 1], wrap_chars)
        if 1 <= section_number <= len(sections):
            result.append((line_number, section_number, sections[section_number - 1]))
            section_number += direction
            continue
        line_number += direction
        if not 1 <= line_number <= len(lines):
            break
        adjacent = _wrap_source_line(lines[line_number - 1], wrap_chars)
        section_number = len(adjacent) if direction < 0 else 1
    if direction < 0:
        result.reverse()
    return result


def _format_wrapped_section(section: tuple[int, int, str], line_offset: int = 0) -> str:
    line, index, text = section
    return f"{line + line_offset}.{index}  {text}\n"


def _query_focus_char(row: dict[str, Any], query: str) -> int:
    title = str(row.get("article_title") or "")
    content = str(row.get("content") or "")
    terms = [
        term
        for term in re.findall(r"[^\W_]+", query, re.UNICODE)
        if term.casefold() not in {"and", "or", "not", "near"}
    ]
    for text, start in (
        (title, int(row["char_start"])),
        (content, int(row["char_end"]) - len(content)),
    ):
        folded = text.casefold()
        positions = [folded.find(term.casefold()) for term in terms]
        positions = [position for position in positions if position >= 0]
        if positions:
            return start + min(positions)
    return int(row["char_start"])


def _trim_source_span(
    source: str,
    line_start: int,
    line_end: int,
    focus_char: int,
    max_chars: int,
) -> tuple[str, int, int]:
    line_starts = [0, *(match.end() for match in re.finditer("\n", source))]
    line_count = len(line_starts)
    line_start = min(max(1, line_start), line_count)
    line_end = min(max(line_start, line_end), line_count)
    span_start = line_starts[line_start - 1]
    span_end = line_starts[line_end] if line_end < line_count else len(source)
    if span_end - span_start <= max_chars:
        return source[span_start:span_end].rstrip("\r\n"), line_start, line_end

    focus_char = min(max(focus_char, span_start), max(span_start, span_end - 1))
    excerpt_start = min(
        max(span_start, focus_char - max_chars // 3),
        span_end - max_chars,
    )
    excerpt_end = excerpt_start + max_chars
    excerpt = source[excerpt_start:excerpt_end]
    if excerpt_start > span_start:
        excerpt = "…" + excerpt[1:]
    if excerpt_end < span_end:
        excerpt = excerpt[:-1] + "…"
    actual_line_start = source.count("\n", 0, excerpt_start) + 1
    actual_line_end = source.count("\n", 0, max(excerpt_start, excerpt_end - 1)) + 1
    return excerpt, actual_line_start, actual_line_end


def _read_faiss_index(faiss: Any, path: Path) -> Any:
    flags = getattr(faiss, "IO_FLAG_MMAP", 0) | getattr(faiss, "IO_FLAG_READ_ONLY", 0)
    if flags:
        try:
            return faiss.read_index(str(path), flags)
        except (TypeError, RuntimeError):
            pass
    return faiss.read_index(str(path))


def _matches_filters(
    row: Any,
    newspaper: str | list[str] | None,
    date_from: str | None,
    date_to: str | None,
) -> bool:
    titles = [newspaper] if isinstance(newspaper, str) else newspaper
    if titles is not None and not any(title in {row["source"], row["newspaper_title"]} for title in titles):
        return False
    date = row["date"]
    if date_from is not None and (date is None or date < date_from):
        return False
    return not (date_to is not None and (date is None or date > date_to))
