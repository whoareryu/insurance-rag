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
QWEN_RERANKER = "Qwen/Qwen3-Reranker-0.6B"
KO_RERANKER = "Dongjin-kr/ko-reranker"
MODELS = CACHE / "models"                       # 우리가 학습한 가중치(gitignore). 이름은 "local/<폴더>"
LOCAL = "local/"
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
    """(모델, 질문, 글 목록) → 리랭커 점수. 실험에서는 (질문, 글) 쌍마다 저장해 후보 수를 바꿔도 다시 계산하지 않는다.

    배치 구성에 따른 부동소수 잡음이 있을 수 있어 최종 측정·제출은 캐시를 쓰지 않는다.
    """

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
        return self.get_many([key])[0]

    def put(self, key: str, scores: list[float]) -> None:
        self.put_many({key: scores})

    def get_many(self, keys: list[str]) -> list[list[float] | None]:
        db = self._open()
        try:
            found = [db.execute("SELECT value FROM score WHERE key = ?", (k,)).fetchone() for k in keys]
        finally:
            db.close()
        return [json.loads(r[0]) if r else None for r in found]

    def put_many(self, values: dict[str, list[float]]) -> None:
        db = self._open()
        try:
            with db:
                db.executemany("INSERT OR REPLACE INTO score VALUES (?, ?)",
                               [(k, json.dumps(v)) for k, v in values.items()])
        finally:
            db.close()


# ---------- 로컬 모델 ----------
@lru_cache(maxsize=1)
def device() -> str:
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def local_model(name: str) -> Path:
    """허깅페이스 캐시의 스냅샷 폴더 또는 학습한 가중치 폴더. 없으면 다른 모델로 바꾸지 않고 멈춘다."""
    if name.startswith(LOCAL):
        path = MODELS / name[len(LOCAL):]
        if not (path / "model.safetensors").exists():
            raise ModelMissing(f"학습한 가중치가 없습니다: {path}. contest/RUNS.md의 재현 순서대로 "
                               "contest/train.py를 먼저 실행하세요.")
        return path
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(name, "config.json", local_files_only=True)).parent
    except Exception as e:
        raise ModelMissing(f"로컬에 모델이 없습니다: {name}. 먼저 내려받으세요(hf download {name}).") from e


def revision(name: str, path: Path) -> str:
    """캐시 키에 쓰는 판 번호. 학습한 가중치는 파일 내용의 해시."""
    if not name.startswith(LOCAL):
        return path.name
    with open(path / "model.safetensors", "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


_LOCK = threading.Lock()  # 한 모델을 여러 스레드가 동시에 돌리지 않게 한다


class Embedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        path = local_model(name)
        self.name = name
        self.model = SentenceTransformer(str(path), device=device(), local_files_only=True)
        self.meta = {"model": name, "revision": revision(name, path), "device": device(), "dtype": "float32",
                     "batch": BATCH}

    def encode(self, texts: list[str], kind: str) -> np.ndarray:
        prefix = PREFIX.get(self.name, {}).get(kind, "")
        with _LOCK:
            return self.model.encode([prefix + t for t in texts], normalize_embeddings=True,
                                     batch_size=BATCH, show_progress_bar=False)

    def passages(self, texts: list[str]) -> np.ndarray:
        return cached_embeddings(texts, {**self.meta, "kind": "passage"}, lambda t: self.encode(t, "passage"))


class Reranker:
    """교차 인코더. fp16은 MPS에서만 쓴다(CPU는 fp32)."""

    def __init__(self, name: str = RERANKER, fp16: bool = False):
        path = local_model(name)
        self.fp16 = fp16 and device() != "cpu"
        self.meta = {"model": name, "revision": revision(name, path), "device": device(),
                     "dtype": "float16" if self.fp16 else "float32", "batch": BATCH, "max_tokens": RERANK_MAX_TOKENS}
        self.cache = ScoreCache()
        self._load(path)

    def _load(self, path: Path) -> None:
        from sentence_transformers import CrossEncoder
        from torch.nn import Identity
        self.model = CrossEncoder(str(path), device=device(), activation_fn=Identity(),
                                  max_length=RERANK_MAX_TOKENS, local_files_only=True)
        if self.fp16:
            self.model.half()

    def _predict(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=BATCH,
                                                     show_progress_bar=False)]

    def score(self, query: str, texts: list[str], use_cache: bool = True) -> list[float]:
        """원시 logit."""
        if not use_cache:
            with _LOCK:
                return self._predict(query, texts)
        keys = [ScoreCache.key(self.meta, query, [t]) for t in texts]
        found = self.cache.get_many(keys)
        miss = [i for i, f in enumerate(found) if f is None]
        if miss:
            with _LOCK:
                fresh = self._predict(query, [texts[i] for i in miss])
            self.cache.put_many({keys[i]: [s] for i, s in zip(miss, fresh)})
            for i, s in zip(miss, fresh):
                found[i] = [s]
        return [f[0] for f in found]


class QwenReranker(Reranker):
    """Qwen3-Reranker: 모델 카드의 프롬프트로 yes/no 다음 토큰 logit 차이를 점수로 쓴다."""
    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
              'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    INSTRUCT = "Given a customer question, retrieve the insurance policy passage that answers it"

    def _load(self, path: Path) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(str(path), padding_side="left", local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(path), dtype=torch.float16 if self.fp16 else torch.float32, local_files_only=True).to(device()).eval()
        self.ids = [self.tok.convert_tokens_to_ids(w) for w in ("no", "yes")]

    def _predict(self, query: str, texts: list[str]) -> list[float]:
        import torch
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out = [0.0] * len(texts)
        for at in range(0, len(order), BATCH):
            part = order[at:at + BATCH]
            body = [f"{self.PREFIX}<Instruct>: {self.INSTRUCT}\n<Query>: {query}\n<Document>: {texts[i]}{self.SUFFIX}"
                    for i in part]
            enc = self.tok(body, padding=True, return_tensors="pt").to(device())
            with torch.no_grad():
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, self.ids].float().cpu()
            for i, (no, yes) in zip(part, logits.tolist()):
                out[i] = yes - no
        return out


@lru_cache(maxsize=2)
def embedder(name: str) -> Embedder:
    return Embedder(name)


@lru_cache(maxsize=3)
def reranker(name: str = RERANKER, fp16: bool = False) -> Reranker:
    return (QwenReranker if name == QWEN_RERANKER else Reranker)(name, fp16)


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
