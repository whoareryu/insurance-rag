"""실습 4: 벡터 / BM25 / 하이브리드 Top-5를 질문마다 3열로 비교해 hybrid_compare.html을 만든다.

사용: .venv/bin/python labs/hybrid_compare.py   (먼저 build_db.py)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import search  # noqa: E402
from html_utils import esc, html_page  # noqa: E402

LABS = Path(__file__).resolve().parent
OUT = LABS / "hybrid_compare.html"
TOP = 5
PALETTE = ["#fecaca", "#bfdbfe", "#bbf7d0", "#fde68a", "#e9d5ff", "#fbcfe8", "#a5f3fc", "#fed7aa"]
EXTRA_CSS = ".chunk{color:#1c1917}.only{outline:3px solid #dc2626}.snip{font-size:12px}"


def colors_for(columns: list[list[dict]]) -> dict[str, str]:
    """2개 이상 열에 나온 청크마다 같은 색을 준다."""
    seen: dict[str, int] = {}
    for col in columns:
        for h in col:
            seen[h["chunk_id"]] = seen.get(h["chunk_id"], 0) + 1
    shared = [cid for cid, n in seen.items() if n >= 2]
    return {cid: PALETTE[i % len(PALETTE)] for i, cid in enumerate(shared)}


def render_col(title: str, hits: list[dict], colors: dict[str, str], only_ids: set[str], unit: str) -> str:
    out = [f"<div class=\"col\"><h2>{esc(title)}</h2>"]
    if not hits:
        out.append("<div class=\"meta\">매칭 없음</div>")
    for i, h in enumerate(hits, 1):
        style = f" style=\"background:{colors[h['chunk_id']]}\"" if h["chunk_id"] in colors else ""
        cls = "chunk only" if h["chunk_id"] in only_ids else "chunk"
        tag = "<span class=\"tag\">BM25 전용</span>" if h["chunk_id"] in only_ids else ""
        out.append(
            f"<div class=\"{cls}\"{style}><div class=\"meta\">{tag}{i}위 · {esc(h['chunk_id'])} · "
            f"{esc(h['page'])}쪽 · {esc(h['clause'] or '조항 없음')} · {esc(unit)} {h['score']:.3f}</div>"
            f"<pre class=\"snip\">{esc(h['text'][:160])}</pre></div>")
    out.append("</div>")
    return "".join(out)


def build_html(rows: list[dict]) -> str:
    body = ["<h1>실습 4: 벡터 vs BM25 vs 하이브리드(RRF)</h1>",
            "<p class=\"meta\">여러 열에 함께 나온 청크는 같은 색, BM25에만 있고 벡터 Top-5에는 없는 청크는 빨간 테두리입니다.</p>"]
    for r in rows:
        v, b, h = r["vector"], r["bm25"], r["hybrid"]
        colors = colors_for([v, b, h])
        vec_ids = {x["chunk_id"] for x in v}
        only = {x["chunk_id"] for x in b} - vec_ids
        flag = "" if r["in_policy"] else " (약관에 없는 질문)"
        body.append(f"<h2>{esc(r['id'])} · {esc(r['question'])}{esc(flag)}</h2>"
                    "<div class=\"cols\" style=\"grid-template-columns:repeat(3,1fr)\">"
                    + render_col("벡터", v, colors, set(), "유사도")
                    + render_col("BM25", b, colors, only, "BM25")
                    + render_col("하이브리드", h, colors, set(), "RRF")
                    + "</div>")
    return html_page("하이브리드 검색 비교", "".join(body)).replace("</style>", EXTRA_CSS + "</style>", 1)


def main():
    qs = json.loads((LABS / "test_questions.json").read_text(encoding="utf-8"))
    rows = [{**q, "vector": search.vector_search(q["question"], TOP),
             "bm25": search.bm25_search(q["question"], TOP),
             "hybrid": search.hybrid_search(q["question"], TOP)} for q in qs]
    OUT.write_text(build_html(rows), encoding="utf-8")
    for r in rows:
        only = {x["chunk_id"] for x in r["bm25"]} - {x["chunk_id"] for x in r["vector"]}
        print(r["id"], "BM25 전용:", sorted(only) or "-", "| 하이브리드:", [x["chunk_id"] for x in r["hybrid"]])
    print("생성:", OUT)


if __name__ == "__main__":
    try:
        main()
    except search.DBNotBuilt as e:
        sys.exit(str(e))
