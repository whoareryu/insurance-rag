"""실습 3·4·5 검색 테스트. 순수 함수는 모델 없이, 반환 키·동작은 캐시된 실제 모델로 확인한다."""
import json
import math
from pathlib import Path

import pytest

import search

LABS = Path(__file__).resolve().parent.parent / "labs"
KEYS = {"chunk_id", "page", "clause", "text", "score"}


def test_rrf_order_and_score():
    out = search.rrf([["A", "B", "C"], ["B", "C", "A"]])
    assert [cid for cid, _ in out] == ["B", "A", "C"]
    assert math.isclose(dict(out)["B"], 1 / 62 + 1 / 61)


def test_rrf_single_side_and_empty():
    assert search.rrf([["X", "Y"], []]) == [("X", 1 / 61), ("Y", 1 / 62)]
    assert search.rrf([]) == []


def test_tokenize_drops_particles_and_endings():
    toks = search.tokenize("보험금을 지급하지 않는 경우에는 파노라마 촬영을 받았을 때")
    assert {"보험금", "지급", "경우", "파노라마", "촬영"} <= set(toks)
    for bad in ("을", "는", "에", "지", "었", "을 ", "하"):
        assert bad not in toks
    assert search.tokenize("") == []


def test_blank_query_returns_empty_without_models():
    for fn in (search.vector_search, search.bm25_search, search.hybrid_search, search.retrieve):
        assert fn("") == []
        assert fn("   \n") == []


def test_k_nonpositive_returns_empty():
    assert search.bm25_search("파노라마 촬영", 0) == []


def test_chunks_have_null_clause_handled():
    rows = search.load_chunks()
    assert len(rows) == 83 and any(r["clause"] is None for r in rows)


@pytest.fixture(scope="module")
def db_ready(tmp_path_factory):
    """임시 폴더에 DB를 만들어 쓴다. 저장소의 labs/chroma_db는 건드리지 않는다."""
    import build_db

    real = search.DB_PATH
    before = (real.exists(), real.stat().st_mtime if real.exists() else None)
    mp = pytest.MonkeyPatch()
    mp.setattr(search, "DB_PATH", tmp_path_factory.mktemp("chroma") / "db")
    search._collection.cache_clear()
    build_db.build()
    yield
    mp.undo()
    search._collection.cache_clear()
    assert (real.exists(), real.stat().st_mtime if real.exists() else None) == before


def test_missing_db_gives_clear_error_and_creates_nothing(tmp_path, monkeypatch):
    missing = tmp_path / "nodb"
    monkeypatch.setattr(search, "DB_PATH", missing)
    search._collection.cache_clear()
    with pytest.raises(search.DBNotBuilt, match="build_db.py"):
        search.vector_search("파노라마 촬영", 3)
    assert not missing.exists()
    search._collection.cache_clear()


def test_server_returns_503_when_db_missing(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    missing = tmp_path / "nodb"
    monkeypatch.setattr(search, "DB_PATH", missing)
    search._collection.cache_clear()
    r = TestClient(server.app).get("/api/search", params={"q": "파노라마", "k": 3})
    assert r.status_code == 503 and "build_db.py" in r.json()["detail"]
    assert not missing.exists()
    search._collection.cache_clear()


def test_score_chart_fits_viewbox_and_negative_labels():
    import re
    import rerank_compare

    items = [(f"t{i:02d}", s, True) for i, s in enumerate([5, -4, 3, 2, 1, 6, 7, 8, 9, -2])]
    svg = rerank_compare.score_chart(items)
    width = float(re.search(r'viewBox="0 0 (\d+)', svg).group(1))
    assert max(float(x) + float(w) for x, w in re.findall(r'<rect x="([\d.]+)" y="[\d.]+" width="([\d.]+)"', svg)) <= width
    zero_y = float(re.search(r'<line x1="\d+" x2="\d+" y1="([\d.]+)"', svg).group(1))
    neg = re.search(r'<text x="[\d.]+" y="([\d.]+)"[^>]*>-4.0</text>', svg)
    assert float(neg.group(1)) > zero_y  # 음수 막대의 값 라벨은 0선 아래


def test_bm25_hits_are_real_matches():
    hits = search.bm25_search("파노라마 촬영 연간 한도", 5)
    assert hits and all(set(h) == KEYS for h in hits)
    assert all(h["score"] > 0 for h in hits)
    assert any("파노라마" in h["text"] for h in hits)
    assert search.bm25_search("qwertyzzz", 5) == []  # 점수 0인 결과는 매칭이 아님


def test_vector_search_keys_and_behavior(db_ready):
    hits = search.vector_search("파노라마 촬영 보험금은 연간 몇 회 지급되나요?", 5)
    assert len(hits) == 5 and all(set(h) == KEYS for h in hits)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True) and all(-1 <= s <= 1 for s in scores)
    assert any("파노라마" in h["text"] for h in hits)
    assert all(h["clause"] is None or isinstance(h["clause"], str) for h in hits)


def test_hybrid_and_retrieve(db_ready):
    q = "파노라마 촬영 보험금은 연간 몇 회 지급되나요?"
    hy = search.hybrid_search(q, 5)
    assert len(hy) == 5 and all(set(h) == KEYS for h in hy)
    assert len({h["chunk_id"] for h in hy}) == 5
    rr = search.retrieve(q)
    assert len(rr) == 5 and all(set(h) == KEYS for h in rr)
    scores = [h["score"] for h in rr]
    assert scores == sorted(scores, reverse=True)
    assert any("파노라마" in h["text"] for h in rr[:2])


def test_questions_file():
    qs = json.loads((LABS / "test_questions.json").read_text(encoding="utf-8"))
    assert len(qs) == 10 and sum(not q["in_policy"] for q in qs) == 2
    assert all(set(q) == {"id", "question", "in_policy"} for q in qs)
    assert any("파노라마" in q["question"] and "촬영" in q["question"] for q in qs)


def test_compare_helpers_escape_and_share_colors():
    import hybrid_compare
    import rerank_compare

    evil = {"chunk_id": "c1", "page": 1, "clause": "<b>x</b>", "text": "<script>alert(1)</script>", "score": 1.0}
    other = dict(evil, chunk_id="c2")
    colors = hybrid_compare.colors_for([[evil, other], [evil]])
    assert set(colors) == {"c1"}  # 두 열에 나온 청크만 같은 색
    html1 = hybrid_compare.render_col("t", [evil, other], colors, {"c2"}, "u")
    html2 = rerank_compare.hits_col("t", [evil], "u", ["c1"])
    for h in (html1, html2):
        assert "<script>" not in h and "<b>x</b>" not in h and "&lt;script&gt;" in h
    assert "BM25 전용" in html1 and html1.count("background:") == 1
    assert "↑1" in rerank_compare.rank_change(["a", "b"], "b", 1)
    assert "↓1" in rerank_compare.rank_change(["a", "b"], "a", 2)
    assert "신규" in rerank_compare.rank_change(["a"], "z", 1)
