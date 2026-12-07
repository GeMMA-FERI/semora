import sqlite3
from contextlib import closing

import pytest

from semora.retrieval import regex_search


def test_searches_share_deadline_and_leave_later_searches_unaffected(monkeypatch):
    now = 100.0
    monkeypatch.setattr(regex_search, "monotonic", lambda: now)

    with pytest.raises(regex_search.RegexSearchTimeout), regex_search.regex_search_budget(15):
        assert regex_search.regex_match_start("archive", ignore_case=False)("An archive.") == 3
        now = 116.0
        regex_search.regex_match_start("archive", ignore_case=False)("Another archive.")

    assert regex_search.regex_match_start("archive", ignore_case=False)("An archive.") == 3


def test_sqlite_budget_interrupts_a_scan_and_restores_connection(monkeypatch):
    now = 100.0
    monkeypatch.setattr(regex_search, "monotonic", lambda: now)

    def advance_clock(value):
        nonlocal now
        now = 116.0
        return value

    scan = """
        WITH RECURSIVE seq(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM seq WHERE x < 1000)
        SELECT SUM(advance_clock(x)) FROM seq
    """
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("PRAGMA busy_timeout = 60000")
        conn.create_function("advance_clock", 1, advance_clock)
        with pytest.raises(regex_search.RegexSearchTimeout), regex_search.regex_search_budget(15):
            with regex_search.regex_query_budget(conn):
                conn.execute(scan).fetchone()
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 60000
        assert conn.execute(scan).fetchone()[0] == 500500
