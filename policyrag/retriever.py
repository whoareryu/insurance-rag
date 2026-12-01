"""약관 검색기: 벡터(+BM25 RRF) 후보 → 리랭킹 → 특약 우선 → 거의 같은 passage 정리.

특약 이름은 PDF 책갈피에서 얻은 목록만 쓴다(코드에 특약 이름·질문별 규칙 없음).
"""
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from math import exp

import numpy as np

from policyrag import index
from policyrag.chunk import Chunk, build_chunks
from policyrag.parse import MAIN_NAME, load_sections
from policyrag.scoring import bigrams, normalize

RRF_K = 60
RIDER_POOL = 10       # 특약이 지정되면 후보에 꼭 넣는 그 특약 청크 수
# 특약 가산점: 리랭커 확률 / 코사인 / RRF(목록 하나의 1위 몫)
RIDER_BOOST = {"rerank": 0.2, "dense": 0.05, "rrf": 1 / (RRF_K + 1)}
DUP_DICE = 0.9        # 2-gram Dice가 이 이상이고 숫자가 같으면 거의 같은 passage
LOGIT_DIGITS = 3      # 배치 구성에 따른 부동소수 잡음이 순위를 바꾸지 않게 반올림
COS_DIGITS = 5


@dataclass(frozen=True)
class RetrieverConfig:
    corpus: str = "fixed"       # fixed(원문 고정 500자) | clause(조항 청크)
    max_chars: int = 500
    overlap: int = 100
    embed_model: str = index.E5
    hybrid: bool = False
    rerank: bool = False
    pool: int = 20              # 리랭킹 후보 수
    rider_aware: bool = False
    dedup: bool = False
    rerankers: tuple[str, ...] = (index.RERANKER,)   # 둘 이상이면 logit 평균
    fp16: bool = False          # 리랭커를 반정밀도로(MPS)
    window: int = 0             # 0보다 크면 조항 청크의 passage를 앞뒤 원문으로 이 길이까지 채운다
    rerank_window: bool = False  # 리랭커에 채운 passage를 보여 준다
    window_side: bool = False   # 앞뒤 이웃 청크 가운데 점수가 높은 쪽부터 창을 채운다
    skip_contained: bool = False  # 앞선 passage에 본문이 통째로 들어 있는 청크는 뒤로 보낸다

    @classmethod
    def default(cls) -> "RetrieverConfig":
        """확정 구성(runs.csv run32). 학습한 가중치는 쓰지 않는다."""
        return cls(corpus="clause", max_chars=200, overlap=0, window=500, embed_model=index.BGE_M3, hybrid=True,
                   rerank=True, pool=50, fp16=True, skip_contained=True)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "RetrieverConfig":
        raw = json.loads(text)
        if "rerankers" in raw:
            raw["rerankers"] = tuple(raw["rerankers"])
        return cls(**raw)


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # 모델 관련도(리랭커 확률·코사인·RRF). 순위에 쓰는 특약 가산점은 넣지 않는다


def rrf(rankings: list[list[int]]) -> list[tuple[int, float]]:
    """점수 = Σ 1/(60+순위). 동점은 번호 순."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda kv: (-round(kv[1], 12), kv[0]))


# ---------- 특약 이름 감지 ----------
def _forms(name: str) -> list[str]:
    """이름 전체 → 괄호 뺀 것 → 뒤 영문 코드 뺀 것 → '특약' 앞부분(정규화한 글, 긴 것부터)."""
    base = re.sub(r"\([^)]*\)", "", name)
    raw = [name, base, re.sub(r"[A-Z]\d+$", "", base.strip()), base.partition("특약")[0]]
    forms = {normalize(f).casefold() for f in raw}
    return sorted((f for f in forms if len(f) >= 4), key=lambda f: (-len(f), f))


def detect_riders(query: str, names: list[str]) -> list[str]:
    """질문에 나온 특약 이름. 더 긴 이름의 일부로만 나온 이름은 뺀다."""
    q = normalize(query).casefold()
    found = {}
    for n in names:
        form = next((f for f in _forms(n) if f in q), None)
        if form:
            found[n] = form
    return [n for n, f in found.items()
            if not any(f != g and f in g and f not in q.replace(g, "\0") for g in found.values())]


# ---------- 중복 제거 ----------
@lru_cache(maxsize=4096)
def _shape(text: str) -> tuple[Counter, Counter]:
    body = re.sub(r"제\s*\d+\s*(?:조(?:의\s*\d+)?|항|호|관)", "", text)  # 조·항 번호는 달라도 된다
    return bigrams(text), Counter(re.findall(r"\d+(?:[.,]\d+)*", body))


def near_identical(a: str, b: str) -> bool:
    (ga, na), (gb, nb) = _shape(a), _shape(b)
    total = sum(ga.values()) + sum(gb.values())
    return na == nb and (total == 0 or 2 * sum((ga & gb).values()) / total >= DUP_DICE)


def dedup(chunks: list[Chunk], riders: list[str]) -> list[Chunk]:
    """거의 같은 것 가운데 앞선 하나만 앞에 두고 나머지는 맨 뒤로 보낸다(k개를 채울 때만 쓰임).

    지정 특약의 청크는 절대 빠지지 않으며, 앞선 다른 구역 청크와 거의 같으면 그 자리를 차지한다.
    """
    kept: list[Chunk] = []
    dropped: list[Chunk] = []
    for c in chunks:
        same = [i for i, k in enumerate(kept) if near_identical(c.text, k.text)]
        if c.rider in riders:
            spot = next((i for i in same if kept[i].rider not in riders), None)
            if spot is None:
                kept.append(c)
            else:
                dropped.append(kept[spot])
                kept[spot] = c
        elif same:
            dropped.append(c)
        else:
            kept.append(c)
    return kept + dropped


def skip_contained(ranked: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    """앞선 passage에 본문이 통째로 들어 있는 청크를 맨 뒤로 보낸다(k개를 채울 때만 쓰임)."""
    kept: list[tuple[Chunk, float]] = []
    dropped: list[tuple[Chunk, float]] = []
    for c, s in ranked:
        (dropped if any(c.body in k.text for k, _ in kept) else kept).append((c, s))
    return kept + dropped


# ---------- 조항 이름 ----------
CLAUSE_NO = re.compile(r"^제?(\d+)조(?:의(\d+))?(?!\d)")


def _clause_key(text: str) -> tuple | None:
    m = CLAUSE_NO.match(re.sub(r"\s+", "", text))
    return m.groups() if m else None


def _clause_matches(wanted: str, label: str) -> bool:
    key = _clause_key(wanted)
    if key:
        return _clause_key(label) == key
    w, have = normalize(wanted), normalize(label)
    return bool(w) and bool(re.search(re.escape(w) + (r"(?!\d)" if w[-1].isdigit() else ""), have))


class PolicyRetriever:
    """chunks·riders·embed·rerank는 테스트용 주입 자리다. 비우면 실제 PDF와 로컬 모델을 쓴다."""

    def __init__(self, config: RetrieverConfig | None = None, *, chunks=None, riders=None, embed=None, rerank=None,
                 use_cache: bool = True):
        self.config = cfg = config or RetrieverConfig.default()
        if cfg.corpus not in ("fixed", "clause"):
            raise ValueError(f"알 수 없는 corpus: {cfg.corpus}")
        self.use_cache = use_cache   # 리랭커 점수 캐시(문서 임베딩 캐시는 항상 쓴다)
        self._injected = chunks is not None
        if chunks is None:
            chunks = (build_chunks(index.PDF, cfg.max_chars, cfg.overlap, cfg.window) if cfg.corpus == "clause"
                      else index.fixed_chunks(index.PDF, cfg.max_chars, cfg.overlap))
        self.chunks: list[Chunk] = chunks
        self._riders = riders if riders is not None else [s.name for s in load_sections(index.PDF) if s.kind == "rider"]
        self._embed, self._rerank = embed, rerank
        self._vecs = self._bm25 = self._clauses = None

    # --- 공개 ---
    def riders(self) -> list[str]:
        return list(self._riders)

    def search(self, query: str, k: int = 5, rider: str | None = None) -> list[Hit]:
        """rider를 주면 설정과 상관없이 그 특약을 우선한다. 모르는 이름이면 우선 없이 검색한다."""
        if not query.strip() or k <= 0 or not self.chunks:
            return []
        if rider:
            riders = self._resolve(rider)
        else:
            riders = detect_riders(query, self._riders) if self.config.rider_aware else []
        kind, first = self._first_stage(query)
        cand = first[:max(self.config.pool, k)]
        if riders:
            cand += [x for x in first if self.chunks[x[0]].rider in riders][:RIDER_POOL]
            cand = list(dict.fromkeys(cand))
        if self.config.rerank:
            kind = "rerank"
            logits = self._score(query, [self._rerank_text(self.chunks[i]) for i, _ in cand])
            cand = [(i, 1 / (1 + exp(-round(s, LOGIT_DIGITS)))) for (i, _), s in zip(cand, logits)]
        boost = [RIDER_BOOST[kind] if self.chunks[i].rider in riders else 0.0 for i, _ in cand]
        order = sorted(range(len(cand)), key=lambda j: (-(cand[j][1] + boost[j]), j))  # 동점은 1단계 순위
        ranked = [(self.chunks[cand[j][0]], cand[j][1]) for j in order]
        if self.config.window_side and self.config.window:
            ranked = self._fill_sides(cand, ranked)
        if self.config.skip_contained:
            ranked = skip_contained(ranked)
        if self.config.dedup:
            scores = {c.id: s for c, s in ranked}
            ranked = [(c, scores[c.id]) for c in dedup([c for c, _ in ranked], riders)]
        return [Hit(c, float(s)) for c, s in ranked[:k]]

    def get_clause(self, clause: str, rider: str | None = None) -> list[Chunk]:
        """조 번호('제5조')나 이름('부표 1', 조 제목)으로 조항 청크를 문서 순서로. 검색 말뭉치와 상관없이 조항 청크에서 찾는다."""
        if not clause.strip():
            return []
        if self._clauses is None:
            self._clauses = self.chunks if self._injected else build_chunks(index.PDF)
        names = self._resolve(rider) if rider else None
        return [c for c in self._clauses if (names is None or c.rider in names)
                and any(_clause_matches(clause, label) for label in c.clause.split(" / "))]

    # --- 내부 ---
    def _fill_sides(self, cand: list[tuple[int, float]], ranked: list[tuple[Chunk, float]]):
        """점수가 매겨진 이웃 청크가 있는 쪽의 원문을 먼저 채운 passage로 바꾼다(없거나 같으면 그대로)."""
        score = {self.chunks[i].id: s for i, s in cand}
        where = {c.id: n for n, c in enumerate(self.chunks)}

        def near(c: Chunk, step: int) -> float:
            n = where[c.id] + step
            return score.get(self.chunks[n].id, 0.0) if 0 <= n < len(self.chunks) else 0.0
        out = []
        for c, s in ranked:
            after, before = near(c, 1), near(c, -1)
            if after != before:
                c = replace(c, text=c.text_after if after > before else c.text_before)
            out.append((c, s))
        return out

    def _resolve(self, rider: str) -> list[str]:
        if normalize(rider) == MAIN_NAME:
            return [MAIN_NAME]
        return detect_riders(rider, self._riders)

    def _dense(self, query: str) -> np.ndarray:
        texts = [c.index_text for c in self.chunks]
        if self._embed:
            if self._vecs is None:
                self._vecs = self._embed(texts, "passage")
            return self._vecs @ self._embed([query], "query")[0]
        model = index.embedder(self.config.embed_model)
        if self._vecs is None:
            self._vecs = model.passages(texts)
        return self._vecs @ model.encode([query], "query")[0]

    def _first_stage(self, query: str) -> tuple[str, list[tuple[int, float]]]:
        """모든 청크의 1단계 순위."""
        cos = self._dense(query)
        dense = sorted(range(len(self.chunks)), key=lambda i: (-round(float(cos[i]), COS_DIGITS), i))
        if not self.config.hybrid:
            return "dense", [(i, float(cos[i])) for i in dense]
        if self._bm25 is None:
            self._bm25 = index.Bm25([c.index_text for c in self.chunks])
        bm = self._bm25.scores(query)
        lexical = [] if bm is None else sorted((i for i in range(len(bm)) if bm[i] > 0), key=lambda i: (-bm[i], i))
        return "rrf", rrf([dense, lexical])

    def _score(self, query: str, texts: list[str]) -> list[float]:
        if self._rerank:
            return self._rerank(query, texts)
        cfg = self.config
        each = [index.reranker(name, cfg.fp16).score(query, texts, self.use_cache) for name in cfg.rerankers]
        return [sum(s) / len(s) for s in zip(*each)]

    def _rerank_text(self, c: Chunk) -> str:
        if not (self.config.rerank_window and self.config.window):
            return c.index_text
        return c.index_text.partition("\n")[0] + "\n" + c.text
