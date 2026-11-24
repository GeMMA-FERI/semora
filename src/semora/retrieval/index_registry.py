"""Operator-configured, disjoint data roots for named Semora indexes."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from semora.retrieval.engine import SearchEngine

_INDEX_NAME = re.compile(r"[a-z][a-z0-9]*(?:[-_][a-z0-9]+)*")


@dataclass(frozen=True)
class IndexDefinition:
    name: str
    root: Path

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or len(self.name) > 64 or not _INDEX_NAME.fullmatch(self.name):
            raise ValueError(f"Invalid index name: {self.name!r}")
        object.__setattr__(self, "root", self.root.resolve())

    def path(self, relative_path: str) -> Path:
        return self.confine(self.root / relative_path)

    def confine(self, path: Path) -> Path:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError(f"Index {self.name!r} path escapes its root: {path}")
        return resolved

    @property
    def database_path(self) -> Path:
        return self.path("indexes/semora.sqlite")

    @property
    def semantic_dir(self) -> Path:
        return self.path("indexes/semantic")

    def open_reader(self, **options) -> SearchEngine:
        return SearchEngine(
            self.database_path, self.semantic_dir, entity_dir=self.path("indexes/entities"), **options
        )


class IndexRegistry:
    """Resolve index names without assigning search or publication policy."""

    def __init__(self, indexes: Iterable[IndexDefinition], default_index: str) -> None:
        self._indexes: dict[str, IndexDefinition] = {}
        for index in indexes:
            if index.name in self._indexes:
                raise ValueError(f"Duplicate index name: {index.name!r}")
            self._indexes[index.name] = index
        for left, right in combinations(self._indexes.values(), 2):
            if left.root.is_relative_to(right.root) or right.root.is_relative_to(left.root):
                raise ValueError(f"Overlapping roots for indexes {left.name!r} and {right.name!r}.")
        if not isinstance(default_index, str):
            raise ValueError("Expected a default index name.")
        self.resolve(default_index)
        self.default_index = default_index
        for index in self._indexes.values():
            self.validate_layout(index)

    @classmethod
    def load(cls, path: Path) -> IndexRegistry:
        path = path.resolve()
        config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(config, dict) or config.keys() != {"default_index", "indexes"}:
            raise ValueError("Expected default_index and indexes in the index configuration.")
        if not isinstance(config["default_index"], str) or not isinstance(config["indexes"], dict):
            raise ValueError("Expected a default index name and a map of index definitions.")
        definitions = []
        for name, definition in config["indexes"].items():
            if (
                not isinstance(definition, dict) or definition.keys() != {"root"}
                or not isinstance(definition["root"], str) or not definition["root"].strip()
            ):
                raise ValueError(f"Expected a root path for index {name!r}.")
            definitions.append(IndexDefinition(name, path.parent / definition["root"]))
        return cls(definitions, config["default_index"])

    def resolve(self, name: str | None = None, *, write: bool = False) -> IndexDefinition:
        if name is None:
            if write:
                raise ValueError("An explicit index name is required for writes.")
            name = self.default_index
        if not isinstance(name, str) or name not in self._indexes:
            raise ValueError(f"Unknown index: {name!r}")
        return self._indexes[name]

    @staticmethod
    def validate_layout(index: IndexDefinition) -> None:
        for relative in (
            "corpus", "indexes", "indexes/semantic", "indexes/entities", "indexes/curation",
            "indexes/semora.sqlite", "indexes/semora.sqlite-wal", "indexes/semora.sqlite-shm",
            "indexes/semora.sqlite-journal",
        ):
            index.path(relative)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate index configuration key: {key!r}")
        result[key] = value
    return result
