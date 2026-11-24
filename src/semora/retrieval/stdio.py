"""Newline-delimited JSON protocol for a persistent Semora search process."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import TextIO

from semora.retrieval.engine import (
    DEFAULT_MAX_READ_BYTES,
    DEFAULT_MAX_SNIPPET_CHARS,
    DEFAULT_SOURCE_WRAP_CHARS,
    SearchEngine,
)


def run_stdio(
    engine: SearchEngine,
    input_stream: TextIO = sys.stdin,
    output_stream: TextIO = sys.stdout,
    *,
    select_reader: Callable[[str | None], tuple[str, SearchEngine]] | None = None,
) -> None:
    for raw_line in input_stream:
        if not raw_line.strip():
            continue
        request_id = None
        try:
            request = json.loads(raw_line)
            request_id = request.get("id")
            operation = request.get("op", "search")
            if operation == "shutdown":
                _write(output_stream, {"id": request_id, "ok": True})
                return
            if "index_name" in request and select_reader is None:
                raise ValueError("Named index selection requires an index configuration.")
            reader = engine
            identity = {}
            if select_reader is not None:
                name, reader = select_reader(request.get("index_name"))
                identity = {"index_name": name}
            if operation == "health":
                _write(
                    output_stream,
                    {
                        "id": request_id,
                        "ok": True,
                        "semantic_loaded": reader.semantic_loaded,
                        "indexes": reader.index_status(),
                        **identity,
                    },
                )
                continue
            if operation == "read":
                source = reader.read_source(
                    str(request["document_id"]),
                    int(request["line_start"]) if "line_start" in request else None,
                    int(request["line_end"]) if "line_end" in request else None,
                    position=request.get("position"),
                    before=int(request.get("before", 2)),
                    after=int(request.get("after", 8)),
                    wrap_chars=int(request.get("wrap_chars", DEFAULT_SOURCE_WRAP_CHARS)),
                    max_bytes=int(request.get("max_bytes", DEFAULT_MAX_READ_BYTES)),
                )
                _write(output_stream, {"id": request_id, "source": {**source.as_dict(), **identity}})
                continue
            if operation in ("search_entities", "search_entity_articles"):
                arguments = {
                    key: value for key, value in request.items() if key not in ("id", "op", "index_name")
                }
                result = getattr(reader, operation)(**arguments)
                _write(output_stream, {"id": request_id, **result, **identity})
                continue
            if operation != "search":
                raise ValueError(f"Unknown operation: {operation}")
            hits = reader.search(
                request["mode"],
                request["query"],
                limit=int(request.get("limit", 10)),
                offset=int(request.get("offset", 0)),
                before=int(request.get("before", 0)),
                after=int(request.get("after", 0)),
                context_lines=int(request.get("context_lines", 0)),
                ignore_case=bool(request.get("ignore_case", False)),
                newspaper=request.get("newspaper"),
                date_from=request.get("date_from"),
                date_to=request.get("date_to"),
                lemma_weight=float(request.get("lemma_weight", 1.0)),
                max_snippet_chars=int(
                    request.get("max_snippet_chars", DEFAULT_MAX_SNIPPET_CHARS)
                ),
            )
            _write(output_stream, {"id": request_id, "hits": [{**hit.as_dict(), **identity} for hit in hits]})
        except Exception as exc:
            _write(
                output_stream,
                {"id": request_id, "error": {"type": type(exc).__name__, "message": str(exc)}},
            )


def _write(stream: TextIO, value: dict) -> None:
    stream.write(json.dumps(value, ensure_ascii=False) + "\n")
    stream.flush()
