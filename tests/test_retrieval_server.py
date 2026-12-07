import pytest

pytest.importorskip("faiss")
pytest.importorskip("torch")
pytest.importorskip("uvicorn")
pytest.importorskip("httpx")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from semora.retrieval import server  # noqa: E402


def test_inline_snippet_still_works():
    response = TestClient(server.app).post("/snippet", json={"content": "First sentence. Second.", "sentences": 1})
    assert response.status_code == 200
    assert response.json() == {"snippet": "First sentence."}


def test_file_snippets_require_an_indexed_article_within_the_corpus(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    article = corpus / "article.md"
    article.write_text("Indexed article.", encoding="utf-8")
    unindexed = corpus / "unindexed.md"
    unindexed.write_text("Unindexed article.", encoding="utf-8")
    outside = tmp_path / "other.md"
    outside.write_text("Outside the corpus.", encoding="utf-8")
    monkeypatch.setattr(server, "_SNIPPET_ROOT", None)
    monkeypatch.setattr(server, "_SNIPPET_PATHS", frozenset({article.name, str(outside)}))
    client = TestClient(server.app)

    assert client.post("/snippet", json={"path": article.name}).status_code == 404

    monkeypatch.setattr(server, "_SNIPPET_ROOT", corpus)
    response = client.post("/snippet", json={"path": article.name})
    assert response.status_code == 200
    assert response.json() == {"snippet": "Indexed article."}
    for path in (unindexed.name, str(outside)):
        denied = client.post("/snippet", json={"path": path})
        assert denied.status_code == 404
        assert denied.json() == {"detail": "Article not available"}


def test_query_and_snippet_have_input_limits():
    client = TestClient(server.app)
    query = client.post("/query", json={"query": "news", "topk": 101})
    snippet = client.post("/snippet", json={"content": "News.", "sentences": 51})
    assert query.status_code == snippet.status_code == 422
