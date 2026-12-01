from __future__ import annotations

from contextlib import closing

import pytest

from semora.pipeline.collection_build import CollectionDocument, build_collection_generation
from semora.retrieval.collection_artifacts import MANIFEST, VECTORS, CollectionModel
from semora.retrieval.collection_reader import CollectionReader

COLLECTION = "ac0b2810-425d-422e-9091-000000000001"
OTHER_COLLECTION = "ac0b2810-425d-422e-9091-000000000002"
FIRST_DOCUMENT = "ac0b2810-425d-422e-9091-000000000003"
SECOND_DOCUMENT = "ac0b2810-425d-422e-9091-000000000004"
GENERATION = "b" * 32


class FixtureEncoder:
    def encode(self, texts, **_):
        return [[1, 0] if "tokencoral" in text else [0, 1] for text in texts]


@pytest.fixture
def model():
    pytest.importorskip("faiss")
    return CollectionModel("fixture", None, 2)


def make_document(tmp_path, document_id, text, *, ocr=False, page_starts=()):
    location = tmp_path / f"{document_id}.txt"
    location.write_text(text, encoding="utf-8")
    return CollectionDocument(document_id, "Research notes.txt", location, ocr, page_starts)


def build(root, owner, documents, model, generation=GENERATION):
    return build_collection_generation(root, owner, documents, model, generation=generation, encoder=FixtureEncoder())


def test_collection_search_and_citations_stay_in_one_generation(tmp_path, model):
    root = tmp_path / "collections"
    first = make_document(
        tmp_path, FIRST_DOCUMENT, "Early evidence\n\nSecond page tokencoral\nMore evidence",
        ocr=True, page_starts=((1, 4), (3, 7)),
    )
    second = make_document(tmp_path, SECOND_DOCUMENT, "tokensepia")
    result = build(root, COLLECTION, [first], model)
    build(root, OTHER_COLLECTION, [second], model)
    assert result["documents"] == 1
    assert result["vectors"] == 2
    assert result["generation"] == GENERATION

    with closing(CollectionReader(root, COLLECTION, GENERATION, encoder=FixtureEncoder())) as reader:
        lexical, = reader.search("bm25", "tokencoral")
        semantic = reader.search("semantic", "tokencoral", limit=1)[0]
        assert lexical["document_id"] == semantic["document_id"] == FIRST_DOCUMENT
        assert lexical["ocr_status"] == semantic["ocr_status"] == "unverified"
        assert lexical["page"] == semantic["page"] == 7
        assert lexical["date"] is None
        assert lexical["relative_path"] == FIRST_DOCUMENT
        assert reader.search("bm25", "tokensepia") == []
        with pytest.raises(KeyError, match="unavailable"):
            reader.read_source(document_id=SECOND_DOCUMENT, position="1.1")

        read = reader.read_source(document_id=FIRST_DOCUMENT, position=lexical["position"])
        assert read["page"] == 7
        assert read["line_start"] == 1
        assert read["line_end"] == 4
        assert "3.1  Second page tokencoral" in read["text"]
        assert "1.1  Early evidence" in read["text"]
        assert not read["has_before"]
        assert not read["has_after"]


def test_collection_long_lines_can_be_found_and_read(tmp_path, model):
    root = tmp_path / "collections"
    document = make_document(tmp_path, FIRST_DOCUMENT, "x" * 6500 + " tokencoral\nEnd")
    build(root, COLLECTION, [document], model)
    with closing(CollectionReader(root, COLLECTION, GENERATION, encoder=FixtureEncoder())) as reader:
        hit, = reader.search("bm25", "tokencoral")
        result = reader.read_source(document_id=FIRST_DOCUMENT, position=hit["position"])
        assert hit["position"] == "5.4"
        assert "tokencoral" in result["text"]
        assert "End" in result["text"]
        assert result["has_before"]
        assert not result["has_after"]


def test_collection_chunk_boundary_and_literal_highlight_marker_preserve_anchor(tmp_path, model):
    root = tmp_path / "collections"
    document = make_document(tmp_path, FIRST_DOCUMENT, "x" * 1401 + "\n\x01 " + "word " * 25 + "tokencoral")
    build(root, COLLECTION, [document], model)
    with closing(CollectionReader(root, COLLECTION, GENERATION, encoder=FixtureEncoder())) as reader:
        hit, = reader.search("bm25", "tokencoral", wrap_chars=40, snippet_chars=25)
        line, section = hit["position"].split(".")
        assert int(line) == 2
        assert int(section) > 1
        assert "tokencoral" in hit["snippet"]


def test_collection_semantic_pages_are_stable_for_equal_scores(tmp_path, model):
    root = tmp_path / "collections"
    first = make_document(tmp_path, FIRST_DOCUMENT, "tokencoral evidence")
    second = make_document(tmp_path, SECOND_DOCUMENT, "more tokencoral evidence")
    build(root, COLLECTION, [first, second], model)
    with closing(CollectionReader(root, COLLECTION, GENERATION, encoder=FixtureEncoder())) as reader:
        one = reader.search("semantic", "tokencoral", limit=1)
        two = reader.search("semantic", "tokencoral", limit=1, offset=1)
        assert one + two == reader.search("semantic", "tokencoral", limit=2)
        assert [hit["document_id"] for hit in one + two] == [FIRST_DOCUMENT, SECOND_DOCUMENT]


def test_collection_rejects_corrupt_identity_and_failed_build_preserves_active_generation(tmp_path, model):
    root = tmp_path / "collections"
    document = make_document(tmp_path, FIRST_DOCUMENT, "tokencoral")
    build(root, COLLECTION, [document], model)
    active = root / COLLECTION / GENERATION
    manifest = (active / MANIFEST).read_bytes()
    with pytest.raises(FileExistsError):
        build(root, COLLECTION, [document], model)
    assert manifest == (active / MANIFEST).read_bytes()

    blank = make_document(tmp_path, SECOND_DOCUMENT, "\n \n\n")
    with pytest.raises(ValueError, match="no searchable text"):
        build(root, COLLECTION, [document, blank], model, generation="c" * 32)
    assert list(active.parent.iterdir()) == [active]

    (active / VECTORS).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        CollectionReader(root, COLLECTION, GENERATION)
    with pytest.raises(ValueError):
        CollectionReader(root, "../invalid", GENERATION)


def test_collection_revoked_during_verification_cannot_publish(tmp_path, model):
    root = tmp_path / "collections"
    document = make_document(tmp_path, FIRST_DOCUMENT, "tokencoral")
    revoked = False

    class RevokingEncoder(FixtureEncoder):
        def encode_query(self, texts, **kwargs):
            nonlocal revoked
            revoked = True
            return self.encode(texts, **kwargs)

    def authorize():
        if revoked:
            raise RuntimeError("Lease lost.")

    with pytest.raises(RuntimeError, match="Lease lost"):
        build_collection_generation(
            root, COLLECTION, [document], model, generation=GENERATION,
            encoder=RevokingEncoder(), authorize=authorize,
        )
    assert not list((root / COLLECTION).iterdir())
