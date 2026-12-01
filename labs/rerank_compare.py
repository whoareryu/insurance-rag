"""실습 5: 벡터 / 하이브리드 / 하이브리드+리랭크를 비교해 rerank_compare.html을 만든다.

사용: .venv/bin/python labs/rerank_compare.py   (먼저 build_db.py)
시간은 모델을 미리 한 번 데운 뒤 질문마다 잰 값이다(첫 호출의 모델 로딩 시간 제외).
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import search  # noqa: E402
from html_utils import esc, html_page  # noqa: E402

LABS = Path(__file__).resolve().parent
OUT = LABS / "rerank_compare.html"
TOP = 5
THRESHOLD = -3.0  # 리랭커 logit 임계값(이 미만이면 "약관에 근거 없음" 후보)
STRATEGIES = [("벡터", search.vector_search), ("하이브리드", search.hybrid_search),
              ("하이브리드+리랭크", search.retrieve)]
EXTRA_CSS = ".up{color:#16a34a;font-weight:700}.down{color:#dc2626;font-weight:700}.same{color:var(--mut)}svg{max-width:100%;height:auto}"


def rank_change(prev_ids: list[str], cid: str, new_rank: int) -> str:
    """하이브리드 순위 대비 변화(순위는 1부터). 하이브리드 Top-5 밖이면 '신규'."""
    if cid not in prev_ids:
        return "<span class=\"up\">신규</span>"
    diff = prev_ids.index(cid) + 1 - new_rank
    if diff > 0:
        return f"<span class=\"up\">↑{diff}</span>"
    if diff < 0:
        return f"<span class=\"down\">↓{-diff}</span>"
    return "<span class=\"same\">-</span>"


def hits_col(title: str, hits: list[dict], unit: str, prev_ids: list[str] | None = None) -> str:
    out = [f"<div class=\"col\"><h2>{esc(title)}</h2>"]
    for i, h in enumerate(hits, 1):
        ch = " " + rank_change(prev_ids, h["chunk_id"], i) if prev_ids is not None else ""
        out.append(f"<div class=\"chunk\"><div class=\"meta\">{i}위{ch} · {esc(h['chunk_id'])} · "
                   f"{esc(h['page'])}쪽 · {esc(h['clause'] or '조항 없음')} · {esc(unit)} {h['score']:.2f}</div>"
                   f"<pre>{esc(h['text'][:140])}</pre></div>")
    return "".join(out) + "</div>"


def score_chart(items: list[tuple[str, float, bool]]) -> str:
    """질문별 리랭커 1위 logit 막대그래프(SVG). items=(id, score, in_policy)."""
    w, h, pad_l, pad_b, bw = 0, 240, 40, 28, 40
    w = pad_l + 10 + len(items) * (bw + 22)
    lo = min(-6.0, min(s for _, s, _ in items) - 1)
    hi = max(10.0, max(s for _, s, _ in items) + 1)

    def y(v):
        return 10 + (hi - v) / (hi - lo) * (h - pad_b - 10)

    parts = [f"<svg viewBox=\"0 0 {w} {h}\" role=\"img\" aria-label=\"리랭커 1위 점수 분포\">",
             f"<line x1=\"{pad_l}\" x2=\"{w}\" y1=\"{y(0):.1f}\" y2=\"{y(0):.1f}\" stroke=\"currentColor\" opacity=\".4\"/>",
             f"<text x=\"2\" y=\"{y(0) + 4:.1f}\" font-size=\"11\" fill=\"currentColor\">0</text>",
             f"<line x1=\"{pad_l}\" x2=\"{w}\" y1=\"{y(THRESHOLD):.1f}\" y2=\"{y(THRESHOLD):.1f}\" stroke=\"#dc2626\" stroke-dasharray=\"4\"/>",
             f"<text x=\"2\" y=\"{y(THRESHOLD) + 4:.1f}\" font-size=\"11\" fill=\"#dc2626\">{THRESHOLD:g}</text>"]
    for i, (qid, s, inp) in enumerate(items):
        x = pad_l + 10 + i * (bw + 22)
        top, base = sorted((y(s), y(0)))
        color = "#2563eb" if inp else "#f59e0b"
        parts.append(f"<rect x=\"{x}\" y=\"{top:.1f}\" width=\"{bw}\" height=\"{max(base - top, 1):.1f}\" fill=\"{color}\"/>"
                     f"<text x=\"{x + bw / 2}\" y=\"{h - 12}\" font-size=\"11\" text-anchor=\"middle\" fill=\"currentColor\">{esc(qid)}</text>"
                     f"<text x=\"{x + bw / 2}\" y=\"{(top - 3) if s >= 0 else (base + 12):.1f}\" font-size=\"10\" text-anchor=\"middle\" fill=\"currentColor\">{s:.1f}</text>")
    parts.append("</svg>")
    return "".join(parts)


def build_html(rows: list[dict], avg_ms: dict[str, float]) -> str:
    body = ["<h1>실습 5: 리랭킹</h1>", "<h2>질문당 평균 시간(CPU)</h2>",
            "<table><tr><th>전략</th><th>평균 ms</th></tr>"
            + "".join(f"<tr><td>{esc(n)}</td><td>{avg_ms[n]:.1f}</td></tr>" for n, _ in STRATEGIES)
            + "</table>",
            "<h2>리랭커 1위 점수(logit) 분포</h2>"
            "<p class=\"meta\">파랑=약관 내 질문, 주황=약관에 없는 질문, 빨간 점선=임계값.</p>"
            + score_chart([(r["id"], r["retrieve"][0]["score"], r["in_policy"]) for r in rows])]
    for r in rows:
        prev = [h["chunk_id"] for h in r["hybrid"]]
        flag = "" if r["in_policy"] else " (약관에 없는 질문)"
        body.append(f"<h2>{esc(r['id'])} · {esc(r['question'])}{esc(flag)}</h2>"
                    "<div class=\"cols\" style=\"grid-template-columns:repeat(3,1fr)\">"
                    + hits_col("벡터", r["vector"], "유사도")
                    + hits_col("하이브리드", r["hybrid"], "RRF")
                    + hits_col("하이브리드+리랭크", r["retrieve"], "logit", prev)
                    + "</div>")
    return html_page("리랭킹 비교", "".join(body)).replace("</style>", EXTRA_CSS + "</style>", 1)


def main():
    qs = json.loads((LABS / "test_questions.json").read_text(encoding="utf-8"))
    for _, fn in STRATEGIES:  # 모델 로딩 시간을 측정에서 뺀다
        fn(qs[0]["question"], TOP)
    total = {n: 0.0 for n, _ in STRATEGIES}
    rows = []
    for q in qs:
        row = dict(q)
        for (name, fn), key in zip(STRATEGIES, ("vector", "hybrid", "retrieve")):
            t = time.perf_counter()
            row[key] = fn(q["question"], TOP)
            total[name] += time.perf_counter() - t
        rows.append(row)
    avg_ms = {n: total[n] / len(qs) * 1000 for n in total}
    OUT.write_text(build_html(rows, avg_ms), encoding="utf-8")
    for n, ms in avg_ms.items():
        print(f"{n}: 평균 {ms:.1f} ms/질문")
    for r in rows:
        print(r["id"], "in_policy" if r["in_policy"] else "OUT      ", f"리랭커 1위 {r['retrieve'][0]['score']:.2f}",
              "| 리랭크 Top5:", [h["chunk_id"] for h in r["retrieve"]])
    print("생성:", OUT)


if __name__ == "__main__":
    try:
        main()
    except search.DBNotBuilt as e:
        sys.exit(str(e))
