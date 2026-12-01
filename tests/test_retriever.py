"""대회 검색기: 모델 없이 가짜 임베딩·리랭커로 동작을 검증한다."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from policyrag import index
from policyrag.chunk import Chunk
from policyrag.parse import load_sections
from policyrag.retriever import PolicyRetriever, RetrieverConfig, dedup, detect_riders, rrf

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "policy.pdf"
needs_pdf = pytest.mark.skipif(not PDF.exists(), reason="data/policy.pdf 없음")

RIDERS = ["가나치료보장특약A10(무배당, 갱신형)", "다라 대리청구 서비스특약Ⅱ", "신체·질병제한부 인수특약"]
LONG = "회사는 계약자가 보험료를 내지 않으면 납입을 최고하고 기한이 지나면 계약을 해지하며 그 사실을 서면이나 전화로 알립니다."


def make(i, text, rider="주계약", clause="제1조 (목적)"):
    return Chunk(f"k{i:04d}", text, f"{rider} {clause}\n{text}", i + 1, i + 1, rider, "", clause)


def bag(texts):
    """글자 해시 주머니 벡터."""
    out = np.zeros((len(texts), 512), dtype=np.float32)
    for r, t in enumerate(texts):
        for c in t:
            out[r, ord(c) % 512] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def retriever(chunks, rerank=None, riders=RIDERS, **kw):
    cfg = RetrieverConfig(**{"hybrid": False, "rerank": rerank is not None, "rider_aware": False,
                             "dedup": False, "pool": 20, **kw})
    return PolicyRetriever(cfg, chunks=chunks, riders=riders, embed=lambda t, kind: bag(t), rerank=rerank)


# ---------- 특약 감지 ----------
@pytest.mark.parametrize("query,expected", [
    ("가나치료보장특약A10(무배당, 갱신형)은 언제부터 보장되나요?", RIDERS[:1]),
    ("가나치료보장특약 들었는데요", RIDERS[:1]),
    ("가나 치료 보장 들었는데요", RIDERS[:1]),
    ("다라대리청구서비스특약Ⅱ 되살리기", RIDERS[1:2]),
    ("다라 대리청구 서비스 특약 II 되살리기", RIDERS[1:2]),
    ("신체 질병제한부 인수 특약은 뭔가요", RIDERS[2:]),
    ("가나치료보장이랑 다라 대리청구 서비스 둘 다", RIDERS[:2]),
    ("치료보장이 되나요", []),
    ("특약이 뭔가요?", []),
    ("", []),
])
def test_detect_riders(query, expected):
    assert detect_riders(query, RIDERS) == expected


def test_detect_prefers_the_longer_overlapping_name():
    names = ["치료보장특약", "가나치료보장특약", "가나치료보장특약Ⅱ"]
    assert detect_riders("가나치료보장특약Ⅱ 문의", names) == ["가나치료보장특약Ⅱ"]
    assert detect_riders("치료보장특약 문의", names) == ["치료보장특약"]


@needs_pdf
def test_detects_every_rider_extracted_from_the_pdf():
    names = [s.name for s in load_sections(PDF) if s.kind == "rider"]
    assert len(names) == 8
    for n in names:
        assert detect_riders(f"{n} 문의", names) == [n]
        assert detect_riders(n.replace(" ", "").split("특약")[0] + " 문의", names) == [n]


# ---------- 검색 ----------
def test_blank_query_and_nonpositive_k():
    r = retriever([make(0, LONG)])
    assert r.search("") == [] and r.search(" \n\t") == [] and r.search("보험", k=0) == []


def test_returns_k_hits_in_rank_order_with_stable_ties():
    r = retriever([make(i, LONG) for i in range(8)])
    hits = r.search("보험료", k=5)
    assert [h.chunk.id for h in hits] == [f"k{i:04d}" for i in range(5)]
    assert len(r.search("보험료", k=3)) == 3


def test_rerank_order_wins_and_tiny_noise_does_not_change_ranks():
    chunks = [make(i, f"{LONG} {i}") for i in range(6)]
    noise = iter(range(100))
    r = retriever(chunks, rerank=lambda q, ts: [(1.0 if t.endswith("4") else 0.0) + next(noise) * 1e-7 for t in ts])
    ids = [h.chunk.id for h in r.search("보험료", k=6)]
    assert ids[0] == "k0004"
    assert ids == [h.chunk.id for h in r.search("보험료", k=6)]


def test_named_rider_is_preferred_but_not_a_hard_filter():
    far = [make(i, f"보험료 납입 안내 {i}") for i in range(30)]
    mine = make(30, "전혀 다른 글자들 xyz", RIDERS[0])
    r = retriever(far + [mine], rerank=lambda q, ts: [0.0] * len(ts), rider_aware=True, pool=5)
    hits = r.search("가나치료보장특약 보험료 납입 안내", k=5)
    assert hits[0].chunk is mine                       # 후보 5개 밖이었지만 보장된다
    assert {h.chunk.rider for h in hits} == {RIDERS[0], "주계약"}
    strong = retriever(far + [mine], rerank=lambda q, ts: [9.0 if "납입" in t else -9.0 for t in ts],
                       rider_aware=True, pool=5)
    assert strong.search("가나치료보장특약 보험료", k=5)[0].chunk.rider == "주계약"


def test_rider_unaware_config_ignores_names_but_honours_the_argument():
    far = [make(i, f"보험료 납입 안내 {i}") for i in range(30)]
    mine = make(30, "전혀 다른 글자들 xyz", RIDERS[0])
    r = retriever(far + [mine], rerank=lambda q, ts: [0.0] * len(ts), pool=5)
    assert mine not in [h.chunk for h in r.search("가나치료보장특약 보험료 납입", k=5)]
    assert r.search("보험료 납입", k=5, rider="가나치료보장특약")[0].chunk is mine
    assert len(r.search("보험료 납입", k=5, rider="없는특약")) == 5


def test_rider_preference_without_reranker():
    far = [make(i, f"보험료 납입 안내 {i}") for i in range(30)]
    mine = make(30, "보험료 납입 안내 특", RIDERS[0])
    for hybrid in (False, True):
        r = retriever(far + [mine], hybrid=hybrid, rider_aware=True)
        assert r.search("가나치료보장특약 보험료 납입 안내", k=5)[0].chunk is mine


def test_hybrid_uses_lexical_matches():
    chunks = [make(i, f"{LONG} 안내 {i}") for i in range(20)] + [make(20, "임플란트 치조골 이식 수술")]
    r = retriever(chunks, hybrid=True)
    r._dense = lambda q: np.linspace(1, 0.9, 21)       # 벡터 순위에서는 꼴찌
    assert "k0020" in [h.chunk.id for h in r.search("치조골 이식", k=3)]


def test_rrf_is_stable():
    assert [i for i, _ in rrf([[2, 1], [1, 2]])] == [1, 2]   # 동점은 번호 순
    assert rrf([[5]])[0] == (5, pytest.approx(1 / 61))


# ---------- 중복 제거 ----------
def test_dedup_drops_near_identical_and_refills_k():
    chunks = [make(0, LONG), make(1, LONG.replace("회사는", "당사는"), RIDERS[0]), make(2, "치아 상태 확인 서류를 제출합니다."),
              make(3, "해지환급금은 별도로 계산합니다.")]
    assert [c.id for c in dedup(chunks, [])] == ["k0000", "k0002", "k0003", "k0001"]
    r = retriever(chunks, dedup=True)
    assert len(r.search(LONG, k=4)) == 4


def test_dedup_keeps_the_named_riders_version_at_the_better_rank():
    chunks = [make(0, LONG), make(1, "치아 상태 확인 서류를 제출합니다."), make(2, LONG, RIDERS[0]), make(3, LONG, RIDERS[1])]
    assert [c.id for c in dedup(chunks, [RIDERS[0]])] == ["k0002", "k0001", "k0000", "k0003"]


def test_dedup_never_drops_a_distinct_clause_of_the_named_rider():
    a = make(0, LONG + " 1%", RIDERS[0])
    b = make(1, LONG + " 0.4%", RIDERS[0], "제2조 (지급)")
    other = make(2, LONG + " 0.4%", RIDERS[1])
    assert [c.id for c in dedup([other, a, b], [RIDERS[0]])] == ["k0001", "k0000", "k0002"]
    # 서로 거의 같은 두 특약을 함께 물으면 둘 다 남긴다
    assert [c.id for c in dedup([a, other], RIDERS[:2])] == ["k0000", "k0002"]


def test_dedup_keeps_passages_whose_numbers_differ():
    a, b = make(0, LONG + " 90일"), make(1, LONG + " 180일", RIDERS[0])
    ref = make(2, LONG.replace("회사는", "제3조 회사는") + " 90일", RIDERS[1])  # 조 번호만 다른 것은 같은 글
    assert [c.id for c in dedup([a, b, make(3, LONG + " 90일", RIDERS[1]), ref], [])] == ["k0000", "k0001", "k0003", "k0002"]


# ---------- 조항 조회 ----------
def test_get_clause_and_riders():
    chunks = [make(0, "가", "주계약", "제1조 (목적)"), make(1, "나", "주계약", "제5조 (지급) / 제6조 (청구)"),
              make(2, "다", RIDERS[0], "제5조 (개시)"), make(3, "라", "주계약", "제5조의2 (특례)"),
              make(4, "마", "주계약", "부표 1｜지급기준표"), make(5, "바", "주계약", "부표 10｜기타")]
    r = retriever(chunks)
    ids = lambda *a: [c.id for c in r.get_clause(*a)]  # noqa: E731
    assert ids("제5조") == ["k0001", "k0002"] and ids("제 5 조", "주계약") == ["k0001"]
    assert ids("6조") == ["k0001"] and ids("제5조의2") == ["k0003"]
    assert ids("제5조", "가나치료보장특약") == ["k0002"] and ids("제5조", "없는특약") == []
    assert ids("부표 1") == ["k0004"] and ids("지급기준표") == ["k0004"] and ids("") == [] and ids("제99조") == []
    assert r.riders() == RIDERS


# ---------- 캐시 ----------
def test_embedding_cache_never_serves_stale_vectors(tmp_path):
    calls = []

    def encode(texts):
        calls.append(list(texts))
        return bag(texts)
    load = lambda texts, model="m", rev="1": index.cached_embeddings(  # noqa: E731
        texts, {"model": model, "revision": rev}, encode, tmp_path)
    first = load(["가", "나"])
    assert np.array_equal(load(["가", "나"]), first) and len(calls) == 1
    load(["가", "다"]), load(["나", "가"]), load(["가", "나"], "m2"), load(["가", "나"], rev="2")
    assert len(calls) == 5
    for f in tmp_path.glob("*.npy"):
        f.write_bytes(b"broken")
    assert np.array_equal(load(["가", "나"]), first) and len(calls) == 6


def test_score_cache_key_covers_meta_query_texts_and_order(tmp_path):
    cache = index.ScoreCache(tmp_path / "s.sqlite3")
    key = index.ScoreCache.key({"model": "m"}, "질문", ["가", "나"])
    cache.put(key, [0.5, 1.25])
    assert cache.get(key) == [0.5, 1.25]
    for other in (({"model": "m2"}, "질문", ["가", "나"]), ({"model": "m"}, "질문2", ["가", "나"]),
                  ({"model": "m"}, "질문", ["나", "가"]), ({"model": "m"}, "질문", ["가나"])):
        assert cache.get(index.ScoreCache.key(*other)) is None
    assert "질문" not in (tmp_path / "s.sqlite3").read_bytes().decode("latin1")


def test_missing_model_message(monkeypatch):
    with pytest.raises(index.ModelMissing, match="모델"):
        index.local_model("no-such/model-xyz")


# ---------- 말뭉치 ----------
@needs_pdf
def test_fixed_corpus_is_verbatim_and_within_limit():
    import pymupdf
    pages = [p.get_text() for p in pymupdf.open(PDF)]
    chunks = index.fixed_chunks(PDF, 500, 100)
    assert len(chunks) > 300
    for c in chunks:
        assert 0 < len(c.text) <= 500 and c.text in pages[c.page - 1]
    assert {c.rider for c in chunks} >= {s.name for s in load_sections(PDF) if s.kind == "rider"}


# ---------- 실험 기록 ----------
def test_decision_rule_and_paired_bootstrap():
    from contest.experiment import adopt, paired_ci
    d, lo, hi = paired_ci([1.0] * 70, [0.0] * 70)
    assert (d, lo, hi) == (1.0, 1.0, 1.0)
    mixed = ([1, 0] * 35, [0, 1] * 35)
    assert paired_ci(*mixed) == paired_ci(*mixed)      # seed 고정
    assert paired_ci(*mixed)[1] < 0 < paired_ci(*mixed)[2]
    assert adopt(0.01, 0.2, simpler=False) and not adopt(0.0, 0.2, simpler=False)
    assert adopt(-0.1, 0.1, simpler=True) and not adopt(-0.2, -0.01, simpler=True)


def test_holdout_runs_once_and_only_with_the_frozen_config(tmp_path):
    from contest import experiment
    path = tmp_path / "runs.csv"
    with pytest.raises(SystemExit, match="확정"):
        experiment.check_holdout_allowed(path, RetrieverConfig.default())
    experiment.append_row(path, {"run_id": "final", "split": "tune", "config": RetrieverConfig.default().to_json()})
    experiment.check_holdout_allowed(path, RetrieverConfig.default())
    with pytest.raises(SystemExit, match="다릅니다"):
        experiment.check_holdout_allowed(path, RetrieverConfig(pool=7))
    experiment.append_row(path, {"run_id": "holdout", "split": "holdout", "config": RetrieverConfig.default().to_json()})
    with pytest.raises(SystemExit, match="이미"):
        experiment.check_holdout_allowed(path, RetrieverConfig.default())


def test_tune_is_frozen_after_holdout(tmp_path):
    from contest import experiment
    path = tmp_path / "runs.csv"
    experiment.append_row(path, {"run_id": "holdout", "split": "holdout"})
    with pytest.raises(SystemExit, match="이미"):
        experiment.check_tune_allowed(path)


def test_tune_loader_never_returns_holdout():
    from contest.experiment import load_split
    ids = {q["id"] for q in json.loads((ROOT / "contest" / "devset.json").read_text(encoding="utf-8"))
           if q["split"] == "holdout"}
    tune = load_split("tune")
    assert len(tune) == 70 and not ids & {q["id"] for q in tune}


def test_holdout_at_most_once_and_then_default_is_the_frozen_config():
    with open(ROOT / "contest" / "runs.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    holdout = [r for r in rows if r["split"] == "holdout"]
    assert len(holdout) <= 1
    if holdout:  # 확정 전에는 default가 아직 정해지지 않았다
        final = [r for r in rows if r["run_id"] == "final"]
        assert RetrieverConfig.default().to_json() == final[-1]["config"] == holdout[0]["config"]


# ---------- 제출 파일 ----------
def test_submission_build_is_valid_escaped_and_silent(tmp_path, capsys):
    from contest import make_submission
    chunks = [make(i, f"<script>alert({i})</script> {LONG} {i}") for i in range(9)]
    template = [{"id": f"q{i:03d}", "question": f"<b>비밀질문{i}</b>", "contexts": []} for i in range(1, 251)]
    sub, pages, errors = make_submission.build(template, retriever(chunks))
    assert errors == [] and all(len(r["contexts"]) == 5 for r in sub["results"])
    make_submission.write(sub, pages, errors, tmp_path)
    page = (tmp_path / "submit_check.html").read_text(encoding="utf-8")
    assert "<script>" not in page and "<b>비밀질문" not in page and "http" not in page
    assert "비밀질문" not in capsys.readouterr().out
