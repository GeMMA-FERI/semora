from __future__ import annotations

import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from semora.pipeline.external_package import FORMAT, ExternalPackage, read_build_manifest

COLLECTION = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"
ISSUE = "example_1980-01_1980-02"
TITLE = "Example newspaper"


def _write(path: Path, content: str) -> str:
    raw = content.encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def package(tmp_path: Path):
    def create(*, corrupt: str | None = None, collection_id: str = COLLECTION, prefix: str = "Early") -> Path:
        root = tmp_path / collection_id
        issue = root / "issues" / ISSUE
        scans = root / "scans"
        scans.mkdir(parents=True)
        issue.mkdir(parents=True)
        markdown = f"{prefix} text before any heading.\r\n\r\n# A second scan\r\nA citation target.\r\n"
        markdown_path = f"issues/{ISSUE}/issue.md"
        period = {"precision": "month", "start_month": "1980-01", "end_month": "1980-02"}
        scan_data = [
            (1, "cover", "cover", {"start": 1, "end": 1}),
            (2, "blank", "page", None),
            (3, "next", "page", {"start": 3, "end": 4}),
        ]
        maps = []
        with (root / "scans.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "sequence", "scan_id", "original_filename", "scan_path", "sha256", "issue_id", "role", "markdown_path",
            ])
            for sequence, scan_id, role, span in scan_data:
                filename = f"IMG_{scan_id}.jpeg"
                path = f"scans/{filename}"
                digest = _write(scans / filename, scan_id)
                writer.writerow([sequence, scan_id, filename, path, digest, ISSUE, role, markdown_path])
                maps.append({
                    "scan_id": scan_id, "sequence": sequence, "scan_path": path, "role": role,
                    "ocr_status": "unverified" if span else "empty", "markdown_lines": span,
                })
            writer.writerow([4, "unassigned", "IMG_extra.jpeg", "scans/IMG_extra.jpeg", "0" * 64, "", "unassigned", ""])
        if corrupt == "overlap":
            maps[-1]["markdown_lines"]["start"] = 1
        if corrupt == "missing":
            maps.pop()
        if corrupt == "scan path":
            maps[0]["scan_path"] = "../../IMG_cover.jpeg"
        if corrupt == "hash":
            _write(scans / "IMG_cover.jpeg", "unexpected bytes")
        document = f"external:{collection_id}:{ISSUE}"
        metadata = {
            "schema_version": 1,
            "Record": {"identifier": document, "title": TITLE},
            "external": {
                "collection_id": collection_id, "source_identifier": document, "source_type": "external_collection",
                "relative_path": f"external/{collection_id}/{markdown_path}", "publication_period": period,
                "ocr_status": "unverified", "cover_scan_id": "cover", "page_map": maps,
            },
        }
        manifest = {
            "schema_version": 1, "collection_id": collection_id, "type": "external_collection",
            "title": TITLE, "scan_inventory": "scans.csv",
            "issues": [{
                "issue_id": ISSUE, "metadata_path": f"issues/{ISSUE}/metadata.json",
                "start_month": "1980-01", "end_month": "1980-02" if corrupt != "dates" else "1980-03",
                "cover_scan_id": "cover", "scan_count": 3,
                "markdown_sha256": _write(issue / "issue.md", markdown),
                "metadata_sha256": _write(issue / "metadata.json", json.dumps(metadata)),
            }],
        }
        contract = {
            "format": FORMAT,
            "collections": [{
                "collection_id": collection_id,
                "collection_sha256": _write(root / "collection.json", json.dumps(manifest)),
                "scans_sha256": hashlib.sha256((root / "scans.csv").read_bytes()).hexdigest(),
                "issue_ids": [ISSUE],
            }],
        }
        path = tmp_path / f"{collection_id}.json"
        _write(path, json.dumps(contract))
        return path

    return create


def test_external_package_retains_page_map_and_date_interval(tmp_path, package):
    manifest = package()
    reference, = read_build_manifest(manifest)
    parsed = ExternalPackage.read(tmp_path, reference)
    assert parsed.reference.revision == reference.revision
    issue, = parsed.issues
    assert issue.document_id == f"external:{COLLECTION}:{ISSUE}"
    assert (issue.date_from, issue.date_to) == (date(1980, 1, 1), date(1980, 2, 29))
    assert [page.scan.scan_id for page in issue.pages] == ["cover", "blank", "next"]
    assert issue.pages[0].text == "Early text before any heading.\r\n"
    assert issue.pages[1].start is None and not issue.pages[1].text
    assert issue.pages[2].text == "# A second scan\r\nA citation target.\r\n"


@pytest.mark.parametrize(("corrupt", "message"), [
    ("overlap", "overlapping"),
    ("missing", "does not account"),
    ("scan path", "inventory order or identity"),
    ("hash", "SHA-256 mismatch"),
    ("dates", "Inconsistent publication dates"),
])
def test_external_package_rejects_inconsistent_inputs(tmp_path, package, corrupt, message):
    reference, = read_build_manifest(package(corrupt=corrupt))
    with pytest.raises(ValueError, match=message):
        ExternalPackage.read(tmp_path, reference)



class FixtureEncoder:
    def encode(self, texts, **_):
        return [
            [1, 0] if text == "query" or text.startswith("Draft") else
            [0.8, 0.2] if text.startswith("Public") else [0, 1]
            for text in texts
        ]


def test_external_generation_scopes_before_top_k_and_reads(tmp_path, package):
    from contextlib import closing

    pytest.importorskip("faiss")

    from semora.pipeline.external_build import build_external_generation
    from semora.retrieval.external_artifacts import ExternalModel
    from semora.retrieval.external_reader import ExternalReader
    from semora.retrieval.index_registry import IndexDefinition

    hidden = "ffffffff-ffff-4fff-8fff-ffffffffffff"
    first = package(prefix="Public")
    second = package(collection_id=hidden, prefix="Draft")
    manifest = json.loads(first.read_text())
    manifest["collections"].extend(json.loads(second.read_text())["collections"])
    _write(first, json.dumps(manifest))

    main = IndexDefinition("main", tmp_path / "main")
    main.database_path.parent.mkdir(parents=True)
    main.database_path.write_bytes(b"existing main corpus")
    fixture = IndexDefinition("my-independent-repository", tmp_path / "external", external_generations=True)
    model = ExternalModel("fixture", None, 2)
    encoder = FixtureEncoder()
    with pytest.raises(ValueError, match="does not support external generations"):
        build_external_generation(main, first, tmp_path, model, encoder=encoder)
    report = build_external_generation(fixture, first, tmp_path, model, encoder=encoder)
    assert main.database_path.read_bytes() == b"existing main corpus"
    assert report["vectors"] == 4
    scope = {COLLECTION: report["collections"][COLLECTION]}

    with closing(ExternalReader(fixture, report["generation"], encoder=encoder)) as reader:
        assert reader.search("semantic", "query", scope={}, limit=1) == []
        all_hits = reader.search("semantic", "query", scope=reader.collections, limit=1)
        assert all_hits[0]["external"]["collection_id"] == hidden
        hits = reader.search("semantic", "query", scope=scope, limit=1, date_from="1980-02-29")
        assert hits[0]["external"]["collection_id"] == COLLECTION
        assert hits[0]["index_name"] == fixture.name
        assert reader.search("bm25", "Draft", scope=scope) == []
        assert reader.search("bm25", "before any", scope=scope)[0]["position"] == "1.1"
        assert reader.search("bm25", "Public", scope=scope, date_from="1980-03-01") == []
        regex_hits = reader.search("regex", "citation", scope=scope, date_from="1980-02-29", date_to="1980-02-29")
        assert regex_hits[0]["position"] == "4.1"
        assert reader.catalogue(scope=scope)[0]["collection_id"] == COLLECTION
        reader.verify_query_encoder()
        scans = reader.asset_inventory()
        assert set(scans[COLLECTION]) == {"cover", "blank", "next"}
        assert scans[COLLECTION]["next"]["path"] == "scans/IMG_next.jpeg"
        args = {
            "collection_id": COLLECTION, "collection_revision": scope[COLLECTION],
            "document_id": hits[0]["document_id"], "position": "4.1",
        }
        source = reader.read_source(scope=scope, **args)
        assert source["position_start"] == "3.1"
        assert source["text"].startswith("3.1  # A second scan")
        assert source["external"]["scan_id"] == "next"
        with pytest.raises(KeyError, match="unavailable"):
            reader.read_source(scope={}, **args)
        with pytest.raises(ValueError, match="absent from this generation"):
            reader.catalogue(scope={COLLECTION: "1" * 64})
