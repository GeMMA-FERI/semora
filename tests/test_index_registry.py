import json
from pathlib import Path

import pytest

from semora.retrieval.index_registry import IndexRegistry


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ('{"default_index":"main","indexes":{"main":{"root":"a"},"main":{"root":"b"}}}', "Duplicate"),
        ('{"default_index":"main","indexes":{"main":{"root":"a"},"other":{"root":"a/b"}}}', "Overlapping"),
        ('{"default_index":"main","indexes":{"../b":{"root":"b"}}}', "Invalid index name"),
        ('{"default_index":"main","indexes":{"other":{"root":"b"}}}', "Unknown index"),
    ],
)
def test_invalid_index_config(tmp_path: Path, config: str, message: str) -> None:
    path = tmp_path / "indexes.json"
    path.write_text(config, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        IndexRegistry.load(path)


def test_registry_resolves_paths_relative_to_config(tmp_path: Path) -> None:
    path = tmp_path / "indexes.json"
    path.write_text(json.dumps({"default_index": "main", "indexes": {"main": {"root": "archive"}}}), encoding="utf-8")
    assert IndexRegistry.load(path).resolve().database_path == tmp_path / "archive/indexes/semora.sqlite"
