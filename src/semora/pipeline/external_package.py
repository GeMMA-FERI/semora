"""Validate explicitly selected external issues against a versioned package."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from uuid import UUID

from semora.pipeline.manifest import (
    BatchIssue,
    _hash,
    _invalid_constant,
    _keys,
    _read_verified,
    _relative_path,
    _unique_object,
    read_issue,
)

FORMAT = "semora.external-build.v1"
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_MONTH = re.compile(r"[0-9]{4}-[0-9]{2}")
_SCAN_FIELDS = {"sequence", "scan_id", "original_filename", "scan_path", "sha256", "issue_id", "role", "markdown_path"}
_PAGE_ROLES = {"cover", "page", "repeat_cover"}


def _id(value: object, field: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"Invalid {field}: {value!r}")
    return _relative_path(value, field)


def _json(content: str) -> dict:
    result = json.loads(content, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")
    return result


def _array(value: object, field: str) -> list:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a nonempty list.")
    return value


def _dates(period: dict) -> tuple[date, date]:
    if period.get("precision") != "month":
        raise ValueError("Expected month-precision publication dates.")
    start, end = period.get("start_month"), period.get("end_month")
    if not isinstance(start, str) or not isinstance(end, str):
        raise ValueError("Expected dates in YYYY-MM form.")
    if not _MONTH.fullmatch(start) or not _MONTH.fullmatch(end):
        raise ValueError("Expected dates in YYYY-MM form.")
    first = date.fromisoformat(start + "-01")
    last_month = date.fromisoformat(end + "-01")
    last = last_month.replace(day=monthrange(last_month.year, last_month.month)[1])
    if first > last:
        raise ValueError("Publication period starts after it ends.")
    return first, last


@dataclass(frozen=True)
class PackageReference:
    collection_id: str
    collection_sha256: str
    scans_sha256: str
    issue_ids: tuple[str, ...]

    @property
    def revision(self) -> str:
        contract = [self.collection_id, self.collection_sha256, self.scans_sha256, sorted(self.issue_ids)]
        return hashlib.sha256(json.dumps(contract, separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Scan:
    sequence: int
    scan_id: str
    path: str
    sha256: str
    issue_id: str
    role: str


@dataclass(frozen=True)
class ExternalPage:
    scan: Scan
    ocr_status: str
    start: int | None
    end: int | None
    text: str


@dataclass(frozen=True)
class ExternalIssue:
    issue_id: str
    title: str
    document_id: str
    relative_path: str
    date_from: date
    date_to: date
    pages: tuple[ExternalPage, ...]


@dataclass(frozen=True)
class ExternalPackage:
    reference: PackageReference
    issues: tuple[ExternalIssue, ...]

    @classmethod
    def read(cls, input_root: Path, reference: PackageReference) -> ExternalPackage:
        root = (input_root / reference.collection_id).resolve(strict=True)
        if root.parent != input_root.resolve() or root.name != reference.collection_id or not root.is_dir():
            raise ValueError("Collection path escapes its canonical package folder.")
        summary = _json(_read_verified(root, "collection.json", reference.collection_sha256).decode("utf-8-sig"))
        if (
            type(summary.get("schema_version")) is not int or summary["schema_version"] != 1
            or summary.get("collection_id") != reference.collection_id
            or summary.get("type") != "external_collection" or summary.get("scan_inventory") != "scans.csv"
        ):
            raise ValueError("Package collection identity or schema does not match the build manifest.")
        title = summary.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("Collection title must be a nonempty string.")
        records = {}
        for record in _array(summary.get("issues"), "collection issues"):
            if not isinstance(record, dict):
                raise ValueError("Expected an issue object in collection.json.")
            issue_id = _id(record.get("issue_id"), "issue ID")
            if issue_id.casefold() in records:
                raise ValueError(f"Duplicate issue ID: {issue_id}")
            records[issue_id.casefold()] = record
        inventory = _inventory(root, reference)
        issues = []
        for issue_id in sorted(reference.issue_ids):
            record = records.get(issue_id.casefold())
            if record is None or record["issue_id"] != issue_id:
                raise ValueError(f"Issue is absent from collection.json: {issue_id}")
            issue_scans = {scan.scan_id: scan for scan in inventory if scan.issue_id == issue_id}
            issues.append(_read_issue(root, reference, record, issue_scans, title))
        return cls(reference, tuple(issues))


def read_build_manifest(path: Path) -> tuple[PackageReference, ...]:
    manifest = _keys(_json(path.read_text(encoding="utf-8-sig")), {"format", "collections"}, set(), "build manifest")
    if manifest["format"] != FORMAT:
        raise ValueError("Unsupported external build manifest.")
    references = {}
    for raw in _array(manifest["collections"], "collections"):
        entry = _keys(raw, {"collection_id", "collection_sha256", "scans_sha256", "issue_ids"}, set(), "collection")
        collection = entry["collection_id"]
        if not isinstance(collection, str) or str(UUID(collection)) != collection:
            raise ValueError("Expected a canonical collection UUID.")
        if collection in references:
            raise ValueError(f"Duplicate collection: {collection}")
        issues = tuple(_id(issue, "issue ID") for issue in _array(entry["issue_ids"], "issue_ids"))
        if len({issue.casefold() for issue in issues}) != len(issues):
            raise ValueError(f"Duplicate selected issue in collection {collection}.")
        references[collection] = PackageReference(
            collection, _hash(entry["collection_sha256"], "collection_sha256"),
            _hash(entry["scans_sha256"], "scans_sha256"), issues,
        )
    return tuple(references[key] for key in sorted(references))


def _inventory(root: Path, reference: PackageReference) -> tuple[Scan, ...]:
    content = _read_verified(root, "scans.csv", reference.scans_sha256).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content, newline=""), strict=True)
    fields = reader.fieldnames
    if fields is None or len(fields) != len(_SCAN_FIELDS) or set(fields) != _SCAN_FIELDS:
        raise ValueError("Unexpected scan inventory columns.")
    ids: set[str] = set()
    paths: set[str] = set()
    inventory = []
    for sequence, row in enumerate(reader, start=1):
        if row.keys() != _SCAN_FIELDS or None in row.values() or row["sequence"] != str(sequence):
            raise ValueError(f"Invalid scan inventory row at sequence {sequence}.")
        scan_id = _id(row["scan_id"], "scan ID")
        filename = _relative_path(row["original_filename"], "original filename")
        path = _relative_path(row["scan_path"], "scan path")
        suffix = Path(filename).suffix.lower()
        if path != f"scans/{filename}" or "/" in filename or suffix not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Invalid original scan location: {path}")
        if scan_id.casefold() in ids or path.casefold() in paths:
            raise ValueError(f"Duplicate scan: {scan_id}")
        ids.add(scan_id.casefold())
        paths.add(path.casefold())
        digest = _hash(row["sha256"], "scan SHA-256")
        issue_id = row["issue_id"]
        role = row["role"]
        if role == "unassigned":
            if issue_id:
                raise ValueError("Unassigned scan has an issue ID.")
            continue
        _id(issue_id, "issue ID")
        if role not in _PAGE_ROLES or row["markdown_path"] != f"issues/{issue_id}/issue.md":
            raise ValueError(f"Wrong role or issue path for scan {scan_id}.")
        if issue_id in reference.issue_ids:
            _verify_scan(root, path, digest)
        inventory.append(Scan(sequence, scan_id, path, digest, issue_id, role))
    return tuple(inventory)


def _verify_scan(root: Path, path: str, expected: str) -> None:
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"Invalid scan file: {path}")
    digest = hashlib.sha256()
    with resolved.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def _read_issue(
    root: Path, reference: PackageReference, record: dict, scans: dict[str, Scan], title: str,
) -> ExternalIssue:
    issue_id = record["issue_id"]
    stem = f"issues/{issue_id}"
    document_id = f"external:{reference.collection_id}:{issue_id}"
    relative_path = f"external/{reference.collection_id}/{stem}/issue.md"
    if record.get("metadata_path") != f"{stem}/metadata.json":
        raise ValueError(f"Noncanonical issue metadata path for {issue_id}.")
    contract = BatchIssue(
        relative_path, f"{stem}/issue.md", record["metadata_path"],
        _hash(record.get("markdown_sha256"), "issue Markdown SHA-256"),
        _hash(record.get("metadata_sha256"), "issue metadata SHA-256"), document_id,
    )
    markdown, metadata = read_issue(root, contract, allow_empty_markdown=True)
    provenance = metadata.get("external")
    source = metadata.get("Record")
    if (
        type(metadata.get("schema_version")) is not int or metadata["schema_version"] != 1
        or not isinstance(provenance, dict) or not isinstance(source, dict)
        or provenance.get("collection_id") != reference.collection_id
        or provenance.get("source_identifier") != document_id or source.get("identifier") != document_id
        or provenance.get("relative_path") != relative_path
        or provenance.get("source_type") != "external_collection" or provenance.get("ocr_status") != "unverified"
        or source.get("title") != title
    ):
        raise ValueError(f"Invalid external provenance for {issue_id}.")
    period = provenance.get("publication_period")
    if not isinstance(period, dict) or any(period.get(key) != record.get(key) for key in ("start_month", "end_month")):
        raise ValueError(f"Inconsistent publication dates for {issue_id}.")
    start, end = _dates(period)
    cover = record.get("cover_scan_id")
    if (
        not isinstance(cover, str) or cover not in scans or scans[cover].role != "cover"
        or provenance.get("cover_scan_id") != cover
        or type(record.get("scan_count")) is not int or record["scan_count"] != len(scans)
    ):
        raise ValueError(f"Inconsistent scan inventory for {issue_id}.")
    pages = _pages(provenance.get("page_map"), scans, markdown)
    if pages[0].scan.scan_id != cover or any(page.scan.role == "cover" for page in pages[1:]):
        raise ValueError(f"Expected a single primary cover at the start of {issue_id}.")
    return ExternalIssue(issue_id, title, document_id, relative_path, start, end, pages)


def _pages(page_map: object, scans: dict[str, Scan], markdown: str) -> tuple[ExternalPage, ...]:
    lines = markdown.splitlines(keepends=True)
    pages = []
    previous_sequence = 0
    previous_end = 0
    for row in _array(page_map, "page map"):
        if not isinstance(row, dict):
            raise ValueError("Expected a page object.")
        scan = scans.get(_id(row.get("scan_id"), "scan ID"))
        if (
            scan is None or scan.sequence <= previous_sequence
            or type(row.get("sequence")) is not int or row["sequence"] != scan.sequence
            or row.get("scan_path") != scan.path or row.get("role") != scan.role
        ):
            raise ValueError("Page map disagrees with scan inventory order or identity.")
        previous_sequence = scan.sequence
        span, status = row.get("markdown_lines"), row.get("ocr_status")
        if span is None and status == "empty":
            pages.append(ExternalPage(scan, status, None, None, ""))
            continue
        span = _keys(span, {"start", "end"}, set(), "page line span")
        start, end = span["start"], span["end"]
        if status != "unverified" or type(start) is not int or type(end) is not int:
            raise ValueError("Expected unverified OCR and integer line bounds.")
        if not previous_end < start <= end <= len(lines):
            raise ValueError("Invalid or overlapping page line spans.")
        if any(line.strip() for line in lines[previous_end:start - 1]):
            raise ValueError("OCR text is missing from the page map.")
        text = "".join(lines[start - 1:end])
        if not text.strip():
            raise ValueError("A page with a line span has no OCR text.")
        pages.append(ExternalPage(scan, status, start, end, text))
        previous_end = end
    if len(pages) != len(scans) or any(line.strip() for line in lines[previous_end:]):
        raise ValueError("Page map does not account for all scans and OCR text.")
    return tuple(pages)
