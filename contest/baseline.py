"""공식 Baseline(data/official_baseline/baseline.py)을 이 저장소 경로에 맞춘 것. 알고리즘은 같다.

PDF → pymupdf4llm(OCR 끔) → 재귀 청킹 500/100 → multilingual-e5-small(CPU) → Chroma 코사인 → Top-5.
사용: .venv/bin/python contest/baseline.py         제출 파일을 contest/out/run01/에 쓴다
     .venv/bin/python contest/baseline.py --dev   만들어 둔 DB로 devset tune 점수만 잰다(holdout은 다루지 않음)
질문 본문은 화면에 출력하지 않는다.
"""
import html
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chromadb  # noqa: E402
import pymupdf4llm  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from contest.validate import MAX_PASSAGE, check, dump  # noqa: E402
from policyrag.scoring import evaluate  # noqa: E402

PDF = ROOT / "data" / "policy.pdf"
TEMPLATE = ROOT / "data" / "submission_template.json"
DEVSET = ROOT / "contest" / "devset.json"
OUT_DIR = ROOT / "contest" / "out" / "run01"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
EMBED_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 5


def parse_pdf() -> list[str]:
    pages = pymupdf4llm.to_markdown(str(PDF), page_chunks=True, use_ocr=False)
    print(f"[1] 파싱: {len(pages)}쪽")
    return [p["text"] for p in pages]


def chunk_pages(pages: list[str]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for page_no, text in enumerate(pages, 1):
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append({"id": f"c{len(chunks):05d}", "page": page_no, "text": piece})
    print(f"[2] 청킹: {len(chunks)}개")
    return chunks


def build_db(chunks: list[dict], model):
    client = chromadb.PersistentClient(str(OUT_DIR / "chroma_db"))
    try:
        client.delete_collection("contest")
    except Exception:
        pass
    col = client.create_collection("contest", metadata={"hnsw:space": "cosine"})
    emb = model.encode(["passage: " + c["text"] for c in chunks], normalize_embeddings=True,
                       batch_size=32, show_progress_bar=False).tolist()
    col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
            embeddings=emb, metadatas=[{"page": c["page"]} for c in chunks])
    print(f"[3] DB 저장: {col.count()}개")
    return col


def search_all(col, model, questions: list[dict]) -> list[dict]:
    q_emb = model.encode(["query: " + q["question"] for q in questions], normalize_embeddings=True).tolist()
    res = col.query(query_embeddings=q_emb, n_results=TOP_K)
    out = []
    for q, docs, metas in zip(questions, res["documents"], res["metadatas"]):
        out.append({"id": q["id"], "question": q["question"],
                    "contexts": [d[:MAX_PASSAGE] for d in docs], "pages": [m["page"] for m in metas]})
    print(f"[4] 검색: 질문 {len(out)}개")
    return out


def write_outputs(results: list[dict], n_chunks: int) -> list[str]:
    submission = {"results": [{k: r[k] for k in ("id", "question", "contexts")} for r in results]}
    errors = check(submission, n=len(results))
    body = dump(submission)
    (OUT_DIR / "submission.json").write_text(body, encoding="utf-8")
    size = len(body.encode("utf-8")) / 1024
    print(f"[5] 저장: submission.json ({size:.0f}KB) · 형식 검사: {'통과' if not errors else errors}")
    rows = "".join(
        f"<details><summary><b>{html.escape(r['id'])}</b> {html.escape(r['question'])}</summary>"
        + "".join(f"<p><b>{i}위 · p.{int(pg)}</b><br>{html.escape(c)}</p>"
                  for i, (c, pg) in enumerate(zip(r["contexts"], r["pages"]), 1))
        + "</details>" for r in results)
    status = "통과" if not errors else "실패: " + html.escape("; ".join(errors[:10]))
    (OUT_DIR / "submit_check.html").write_text(
        "<!doctype html><html lang=ko><meta charset=utf-8><title>submit_check</title>"
        "<style>body{font-family:sans-serif;max-width:960px;margin:24px auto;padding:0 16px}"
        "details{border-bottom:1px solid #ddd;padding:6px 0}"
        "p{font-size:14px;white-space:pre-wrap;background:#f6f6f6;padding:6px}</style>"
        f"<h1>제출 전 점검</h1><p>질문 {len(results)}개 · 청크 {n_chunks}개 · 파일 {size:.0f}KB · 형식 검사: {status}</p>"
        f"{rows}", encoding="utf-8")
    return errors


def run_dev(model) -> dict:
    """devset tune 점수. run01의 DB를 그대로 쓴다."""
    db = OUT_DIR / "chroma_db"
    if not db.exists():
        sys.exit("contest/out/run01/chroma_db가 없습니다. 먼저 contest/baseline.py를 실행하세요.")
    col = chromadb.PersistentClient(str(db)).get_collection("contest")
    tune = [q for q in json.loads(DEVSET.read_text(encoding="utf-8")) if q["split"] == "tune"]
    found = search_all(col, model, tune)
    score = evaluate({r["id"]: r["contexts"] for r in found}, {q["id"]: q["gold"] for q in tune})
    print(f"tune {len(tune)}문항: MRR@5 {score['mrr5']:.4f} · Hit@1 {score['hit1']:.4f} · Hit@5 {score['hit5']:.4f}")
    return score


def main() -> int:
    t0 = time.time()
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    if "--dev" in sys.argv[1:]:
        run_dev(model)
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]
    chunks = chunk_pages(parse_pdf())
    col = build_db(chunks, model)
    errors = write_outputs(search_all(col, model, template), len(chunks))
    print(f"완료: {time.time() - t0:.0f}초")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
