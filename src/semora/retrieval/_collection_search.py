"""Ranking and citation helpers for immutable collection readers."""

from __future__ import annotations

import re
import sqlite3

from semora.retrieval.engine import _parse_source_position, _read_wrapped_source, _source_position


def lexical_matches(
    db: sqlite3.Connection, sql: str, bindings: tuple, query: str, limit: int, offset: int,
):
    """Apply one FTS query syntax and convert SQLite ranks to retrieval scores."""
    terms = dict.fromkeys(re.findall(r"[^\W_]+", query))
    if not terms:
        return
    expression = " ".join(f'"{term}"' for term in terms)
    for row in db.execute(sql, (*bindings, expression, limit, offset)):
        focus = _highlight_focus(row["text"], row["focused"])
        yield row, -row["score"], focus


def _highlight_focus(text: str, highlighted: str) -> int:
    # Compare with the original so a literal marker character cannot move the citation.
    for index, (original, marked) in enumerate(zip(text, highlighted, strict=False)):
        if original != marked:
            return index
    return 0


def hit_text(text: str, start_line: int, focus: int, wrap_chars: int, snippet_chars: int) -> tuple[str, str]:
    focus = max(0, focus)
    line, section = _parse_source_position(_source_position(text, focus, wrap_chars))
    snippet_start = max(0, focus - snippet_chars // 4)
    return f"{line + start_line - 1}.{section}", text[snippet_start:snippet_start + snippet_chars].strip()


def source_excerpt(
    metadata: dict, lines: list[str], line: int, section: int, line_offset: int, *,
    before: int, after: int, wrap_chars: int, max_bytes: int,
) -> dict:
    return _read_wrapped_source(
        metadata, lines, f"{line - line_offset}.{section}", before=before, after=after,
        wrap_chars=wrap_chars, max_bytes=max_bytes, line_offset=line_offset,
    ).as_dict()
