"""Share one deadline across the readers serving a bounded regex search."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

_deadline: ContextVar[float | None] = ContextVar("regex_search_deadline", default=None)


class RegexSearchTimeout(TimeoutError):
    """A bounded regular expression search exhausted its budget."""


def _remaining(deadline: float) -> float:
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise RegexSearchTimeout("Regular expression search exceeded its time limit.")
    return remaining


@contextmanager
def regex_search_budget(seconds: float) -> Iterator[None]:
    deadline = monotonic() + seconds
    active = _deadline.get()
    if active is not None:
        deadline = min(active, deadline)
    token = _deadline.set(deadline)
    try:
        yield
        _remaining(deadline)
    finally:
        _deadline.reset(token)


def regex_match_start(pattern: str, *, ignore_case: bool) -> Callable[[str], int | None]:
    flags = re.IGNORECASE if ignore_case else 0
    standard = re.compile(pattern, flags)
    deadline = _deadline.get()
    if deadline is None:

        def find(text: str) -> int | None:
            match = standard.search(text)
            return None if match is None else match.start()

        return find

    import regex

    try:
        bounded = regex.compile(pattern, regex.VERSION0 | (regex.IGNORECASE if ignore_case else 0))
    except regex.error as error:
        raise re.error(str(error)) from error

    def find_bounded(text: str) -> int | None:
        remaining = _remaining(deadline)
        try:
            match = bounded.search(text, timeout=remaining)
        except TimeoutError as error:
            raise RegexSearchTimeout("Regular expression search exceeded its time limit.") from error
        return None if match is None else match.start()

    return find_bounded


@contextmanager
def regex_query_budget(connection: sqlite3.Connection) -> Iterator[None]:
    deadline = _deadline.get()
    if deadline is None:
        yield
        return

    remaining_ms = max(1, int(_remaining(deadline) * 1000))
    busy_timeout = connection.execute("PRAGMA busy_timeout").fetchone()[0]
    if busy_timeout > remaining_ms:
        connection.execute(f"PRAGMA busy_timeout = {remaining_ms}")
    connection.set_progress_handler(lambda: int(monotonic() >= deadline), 1000)
    try:
        yield
    except sqlite3.OperationalError as error:
        if monotonic() >= deadline:
            raise RegexSearchTimeout("Regular expression search exceeded its time limit.") from error
        raise
    finally:
        connection.set_progress_handler(None, 0)
        if busy_timeout > remaining_ms:
            connection.execute(f"PRAGMA busy_timeout = {busy_timeout}")
