"""실습 3 검색 데모 서버. 127.0.0.1:8001 에만 바인딩한다.

사용: .venv/bin/python labs/server.py   (먼저 labs/build_db.py 실행)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import search  # noqa: E402
from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402

LABS = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8001
MAX_QUERY = 200
MAX_K = 20

app = FastAPI(title="약관 검색 데모", docs_url=None, redoc_url=None)


def clean_query(q: str) -> str:
    q = q.strip()
    if not q:
        raise HTTPException(400, "질문을 입력하세요.")
    if len(q) > MAX_QUERY:
        raise HTTPException(400, f"질문은 {MAX_QUERY}자 이하여야 합니다.")
    return q


@app.get("/", response_class=HTMLResponse)
def index():
    return (LABS / "search_demo.html").read_text(encoding="utf-8")


@app.get("/api/search")
def api_search(q: str = Query(""), k: int = Query(5, ge=1, le=MAX_K)):
    q = clean_query(q)
    try:
        hits = search.vector_search(q, k)
    except search.DBNotBuilt as e:
        raise HTTPException(503, str(e))
    return {"query": q, "k": k, "hits": hits}


@app.get("/api/chunks")
def api_chunks():
    return search.load_chunks()


@app.get("/api/questions")
def api_questions():
    return json.loads((LABS / "test_questions.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
