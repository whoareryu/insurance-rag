"""검색 재료: 말뭉치(조항 청크·고정 500자 청크), 로컬 모델(임베딩·리랭커), BM25, 디스크 캐시.

- 모델은 이미 내려받은 로컬 파일만 쓴다(실행 중 네트워크 호출 없음).
- 캐시 키는 모델·리비전·설정·글 전체의 해시라서 내용이 바뀌면 옛 값이 나오지 않는다. 질문 원문은 저장하지 않는다.
"""
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

from policyrag.chunk import Chunk
from policyrag.parse import load_sections

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "policy.pdf"
CACHE = ROOT / ".cache"

E5 = "intfloat/multilingual-e5-small"
BGE_M3 = "BAAI/bge-m3"
RERANKER = "BAAI/bge-reranker-v2-m3"
PREFIX = {E5: {"query": "query: ", "passage": "passage: "}}  # bge-m3는 접두어를 쓰지 않는다
BATCH = 16
RERANK_MAX_TOKENS = 1024
CACHE_VERSION = 1

# 한국어 형태소: 명사·용언 어간·어근·외국어·숫자만 남긴다
CONTENT_TAGS = ("NN", "VV", "VA", "XR", "SL", "SN")
STOP_STEMS = {"하", "되", "있", "이"}


class ModelMissing(RuntimeError):
    """로컬에 모델 파일이 없음."""


# ---------- 말뭉치 ----------
@lru_cache(maxsize=4)
def fixed_chunks(pdf=PDF, size: int = 500, overlap: int = 100) -> list[Chunk]:
    """Baseline과 같은 재귀 분할(쪽 단위)을 PyMuPDF 원문에 적용한 청크. 조 이름은 모르고 구역은 쪽으로 정한다."""
    import pymupdf
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    sections = load_sections(pdf)
    chunks: list[Chunk] = []
    with pymupdf.open(pdf) as doc:
        for no, page in enumerate(doc, 1):
            name = next((s.name for s in sections if s.start <= no <= s.end), "")
            for piece in splitter.split_text(page.get_text()):
                if piece.strip():
                    chunks.append(Chunk(f"f{len(chunks):04d}", piece, piece, no, no, name, "", ""))
    return chunks


# ---------- 캐시 ----------
def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8", "surrogatepass")).hexdigest()


def cached_embeddings(texts: list[str], meta: dict, encode, cache_dir: Path = CACHE / "emb") -> np.ndarray:
    path = Path(cache_dir) / f"{_digest([CACHE_VERSION, meta, texts])}.npy"
    try:
        vecs = np.load(path, allow_pickle=False)
        if len(vecs) == len(texts):
            return vecs
    except (OSError, ValueError, EOFError):
        pass  # 없거나 깨진 캐시는 다시 만든다
    vecs = np.asarray(encode(texts), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        np.save(f, vecs)
    os.replace(tmp, path)
    return vecs


class ScoreCache:
    """(모델, 질문, 후보 글 전체) → 리랭커 점수. 배치 구성이 같을 때만 같은 값을 쓰도록 후보 목록 전체를 키로 쓴다."""

    def __init__(self, path: Path = CACHE / "rerank.sqlite3"):
        self.path = Path(path)

    @staticmethod
    def key(meta: dict, query: str, texts: list[str]) -> str:
        return _digest([CACHE_VERSION, meta, query, texts])

    def _open(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path)
        db.execute("CREATE TABLE IF NOT EXISTS score (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        return db

    def get(self, key: str) -> list[float] | None:
        db = self._open()
        try:
            row = db.execute("SELECT value FROM score WHERE key = ?", (key,)).fetchone()
        finally:
            db.close()
        return json.loads(row[0]) if row else None

    def put(self, key: str, scores: list[float]) -> None:
        db = self._open()
        try:
            with db:
                db.execute("INSERT OR REPLACE INTO score VALUES (?, ?)", (key, json.dumps(scores)))
        finally:
            db.close()


# ---------- 로컬 모델 ----------
@lru_cache(maxsize=1)
def device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def local_model(name: str) -> Path:
    """허깅페이스 캐시의 스냅샷 폴더(쓰는 파일만 받아 두었으므로 config.json으로 찾는다)."""
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(name, "config.json", local_files_only=True)).parent
    except Exception as e:
        raise ModelMissing(f"로컬에 모델이 없습니다: {name}. 먼저 내려받으세요(hf download {name}).") from e


_LOCK = threading.Lock()  # 한 모델을 여러 스레드가 동시에 돌리지 않게 한다


class Embedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        path = local_model(name)
        self.name = name
        self.model = SentenceTransformer(str(path), device=device(), local_files_only=True)
        self.meta = {"model": name, "revision": path.name, "device": device(), "dtype": "float32", "batch": BATCH}

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = PREFIX.get(self.name, {}).get(kind, "")
        with _LOCK:
            return self.model.encode([prefix + t for t in texts], normalize_embeddings=True,
                                     batch_size=BATCH, show_progress_bar=False)

    def passages(self, texts: list[str]) -> np.ndarray:
        return cached_embeddings(texts, {**self.meta, "kind": "passage"}, lambda t: self.encode(t, "passage"))


class Reranker:
    def __init__(self, name: str = RERANKER):
        from sentence_transformers import CrossEncoder
        from torch.nn import Identity
        path = local_model(name)
        self.model = CrossEncoder(str(path), device=device(), activation_fn=Identity(),
                                  max_length=RERANK_MAX_TOKENS, local_files_only=True)
        self.meta = {"model": name, "revision": path.name, "device": device(), "dtype": "float32",
                     "batch": BATCH, "max_tokens": RERANK_MAX_TOKENS}
        self.cache = ScoreCache()

    def score(self, query: str, texts: list[str], use_cache: bool = True) -> list[float]:
        """원시 logit."""
        key = ScoreCache.key(self.meta, query, texts) if use_cache else ""
        if use_cache and (hit := self.cache.get(key)) is not None:
            return hit
        with _LOCK:
            out = [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=BATCH,
                                                        show_progress_bar=False)]
        if use_cache:
            self.cache.put(key, out)
        return out


@lru_cache(maxsize=2)
def embedder(name: str) -> Embedder:
    return Embedder(name)


@lru_cache(maxsize=1)
def reranker() -> Reranker:
    return Reranker()


# ---------- BM25 ----------
@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi
    return Kiwi()


def tokenize(text: str) -> list[str]:
    out = []
    for t in _kiwi().tokenize(text):
        if t.tag == "NNB" or not t.tag.startswith(CONTENT_TAGS):
            continue
        if t.tag.startswith(("VV", "VA")) and t.form in STOP_STEMS:
            continue
        out.append(t.form)
    return out


class Bm25:
    def __init__(self, texts: list[str]):
        from rank_bm25 import BM25Okapi
        self.model = BM25Okapi([tokenize(t) or [""] for t in texts])

    def scores(self, query: str) -> np.ndarray | None:
        """질의 토큰이 없으면 None."""
        toks = tokenize(query)
        return self.model.get_scores(toks) if toks else None
