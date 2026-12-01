"""실습 3·4·5 검색 모듈: 벡터(Chroma) / BM25 / 하이브리드(RRF) / 리랭크.

모든 검색 함수는 list[dict](chunk_id, page, clause, text, score)를 돌려준다.
모델은 처음 쓸 때 불러온다(지연 로딩). 실습은 CPU에서 돌린다.
"""
import json
from functools import lru_cache
from pathlib import Path

LABS = Path(__file__).resolve().parent
CHUNKS_PATH = LABS / "chunks.jsonl"
DB_PATH = LABS / "chroma_db"
COLLECTION = "policy"
EMBED_MODEL = "intfloat/multilingual-e5-small"
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEVICE = "cpu"
POOL = 20  # RRF·리랭커 후보 수(각 검색기에서 가져오는 수)
CONTENT_TAGS = ("NN", "VV", "VA", "XR", "SL", "SN")  # 명사·용언 어간·어근·외국어·숫자
STOP_STEMS = {"하", "되", "있", "이"}  # 의미 없는 흔한 어간


@lru_cache(maxsize=1)
def load_chunks() -> list[dict]:
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=1)
def _by_id() -> dict[str, dict]:
    return {c["chunk_id"]: c for c in load_chunks()}


def get_chunk(chunk_id: str) -> dict:
    return _by_id()[chunk_id]


def _hit(chunk_id: str, score: float) -> dict:
    c = get_chunk(chunk_id)
    return {"chunk_id": chunk_id, "page": c["page"], "clause": c["clause"],
            "text": c["text"], "score": float(score)}


# ---------- 형태소 토큰화 / RRF (순수 함수) ----------
@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi
    return Kiwi()


def tokenize(text: str) -> list[str]:
    """내용어(명사·용언 어간 등)만 남긴다. 조사·어미·접사는 버린다."""
    out = []
    for t in _kiwi().tokenize(text):
        if t.tag == "NNB" or not t.tag.startswith(CONTENT_TAGS):
            continue
        if t.tag.startswith(("VV", "VA")) and t.form in STOP_STEMS:
            continue
        out.append(t.form)
    return out


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: 점수 = sum(1/(k+순위)), 순위는 1부터. 동점은 먼저 나온 순."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


# ---------- 벡터 검색 ----------
@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device=DEVICE)


def embed(texts: list[str], prefix: str):
    """e5 규칙: 문서는 'passage: ', 질의는 'query: '. 정규화된 벡터."""
    return _embedder().encode([prefix + t for t in texts], normalize_embeddings=True,
                              show_progress_bar=False)


class DBNotBuilt(RuntimeError):
    """벡터 DB(labs/chroma_db)가 없거나 비어 있을 때."""


DB_HINT = "벡터 DB가 없습니다. labs/build_db.py를 먼저 실행하세요."


@lru_cache(maxsize=1)
def _collection():
    import chromadb
    if not DB_PATH.is_dir():  # PersistentClient가 빈 폴더를 만들지 않도록 먼저 확인
        raise DBNotBuilt(DB_HINT)
    try:
        return chromadb.PersistentClient(path=str(DB_PATH)).get_collection(COLLECTION)
    except Exception as e:
        raise DBNotBuilt(DB_HINT) from e


def vector_search(query: str, k: int = 5) -> list[dict]:
    """코사인 유사도(1 - 거리) 내림차순."""
    if not query.strip() or k <= 0:
        return []
    qv = embed([query], "query: ")[0].tolist()
    res = _collection().query(query_embeddings=[qv], n_results=min(k, len(load_chunks())))
    return [_hit(cid, 1.0 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]


# ---------- BM25 ----------
@lru_cache(maxsize=1)
def _bm25():
    from rank_bm25 import BM25Okapi
    return BM25Okapi([tokenize(c["text"]) for c in load_chunks()])


def bm25_search(query: str, k: int = 5) -> list[dict]:
    """점수 0인 청크(질의 토큰이 하나도 없음)는 매칭이 아니므로 뺀다."""
    if not query.strip() or k <= 0:
        return []
    toks = tokenize(query)
    if not toks:
        return []
    scores = _bm25().get_scores(toks)
    chunks = load_chunks()
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [_hit(chunks[i]["chunk_id"], scores[i]) for i in order[:k] if scores[i] > 0]


# ---------- 하이브리드 / 리랭크 ----------
def hybrid_search(query: str, k: int = 5) -> list[dict]:
    """벡터 Top-20 + BM25 Top-20 을 RRF로 합친다. score는 RRF 점수."""
    if not query.strip() or k <= 0:
        return []
    ranks = [[h["chunk_id"] for h in vector_search(query, POOL)],
             [h["chunk_id"] for h in bm25_search(query, POOL)]]
    return [_hit(cid, s) for cid, s in rrf(ranks)[:k]]


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    from torch.nn import Identity
    # Identity: sigmoid 없이 원시 logit을 그대로 쓴다(임계값 -3과 호환)
    return CrossEncoder(RERANK_MODEL, device=DEVICE, activation_fn=Identity())


def retrieve(query: str, k: int = 5) -> list[dict]:
    """하이브리드 후보 20개를 교차 인코더로 다시 정렬. score는 원시 logit."""
    if not query.strip() or k <= 0:
        return []
    cands = hybrid_search(query, POOL)
    if not cands:
        return []
    logits = _reranker().predict([(query, c["text"]) for c in cands], show_progress_bar=False)
    ranked = sorted(zip(cands, logits), key=lambda p: -float(p[1]))
    return [dict(c, score=float(s)) for c, s in ranked[:k]]
