"""실습 6: test_questions.json에 답해 answer_review.html로 저장한다.

사용: .venv/bin/python labs/answer_review.py   (먼저 build_db.py)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "labs")]

import answer as ans  # noqa: E402
import search  # noqa: E402
from html_utils import esc, html_page  # noqa: E402
from llm.client import FATAL, LLMError, Usage, default_model  # noqa: E402

LABS = ROOT / "labs"
OUT = LABS / "answer_review.html"


def collect(questions: list[dict], answer_fn) -> list[dict]:
    """질문마다 답한다. 키·비용처럼 계속 실패할 오류면 나머지는 '미실행'으로 남긴다."""
    rows, stopped = [], ""
    for q in questions:
        row = {**q, "result": None, "error": stopped}
        if not stopped:
            try:
                row["result"] = answer_fn(q["question"])
            except LLMError as e:
                row["error"] = f"미실행: {e}" if isinstance(e, FATAL) else str(e)
                stopped = row["error"] if isinstance(e, FATAL) else ""
        rows.append(row)
    return rows


def citation_table(cites: list[dict]) -> str:
    if not cites:
        return "<p class=\"meta\">인용 없음</p>"
    head = "<tr><th>번호</th><th>쪽</th><th>조항</th><th>근거 문장(quote)</th><th>quote 검사</th></tr>"
    body = "".join(
        f"<tr><td>[{esc(c['number'])}]</td><td>{esc(c['page'])}</td><td>{esc(c['clause'] or '조항 없음')}</td>"
        f"<td style=\"text-align:left\">{esc(c['quote'])}</td>"
        f"<td>{'확인됨' if c['verified'] else '실패: ' + esc(c['reason'])}</td></tr>" for c in cites)
    return f"<table>{head}{body}</table>"


def result_html(r: dict) -> str:
    out = [f"<pre>{esc(r['answer'])}</pre>"]
    if r["held"]:
        out.append(f"<p class=\"meta\">보류: {esc(r.get('hold_reason', ''))}</p>")
    out += [f"<p><span class=\"tag\">주의</span>{esc(w)}</p>" for w in r["warnings"]]
    out.append(citation_table(r["citations"]))
    if r["rejected"]:
        out.append("<p class=\"meta\">버린 인용</p>" + citation_table(r["rejected"]))
    out += ["<details><summary>검색 청크</summary>"] + [
        f"<div class=\"chunk\"><div class=\"meta\">{esc(c['chunk_id'])} · {esc(c['page'])}쪽 · "
        f"{esc(c['clause'] or '조항 없음')} · logit {c['score']:.2f}</div><pre>{esc(c['text'])}</pre></div>"
        for c in r["retrieved"]] + ["</details>"]
    return "".join(out)


def build_html(rows: list[dict], model: str) -> str:
    done = [r["result"] for r in rows if r["result"]]
    usage = sum((r["usage"] for r in done), Usage())
    body = [f"<h1>실습 6: 답변 검토</h1><p class=\"meta\">모델 {esc(model)} · 임계값 {ans.THRESHOLD:g} · "
            f"실행 {len(done)}/{len(rows)} · 비용 ${usage.cost_usd:.4f}</p>"]
    for r in rows:
        body.append(f"<div class=\"col\"><h2>{esc(r['id'])} · {esc(r['question'])}"
                    f"{'' if r['in_policy'] else ' (약관에 없는 질문)'}</h2>"
                    + (result_html(r["result"]) if r["result"] else f"<p>{esc(r['error'])}</p>") + "</div><br>")
    return html_page("답변 검토", "".join(body))


def main() -> None:
    qs = json.loads((LABS / "test_questions.json").read_text(encoding="utf-8"))
    rows = collect(qs, ans.answer)
    OUT.write_text(build_html(rows, default_model()), encoding="utf-8")
    for r in rows:
        if r["result"]:
            c = r["result"]["citations"]
            print(r["id"], "보류" if r["result"]["held"] else f"답변(인용 {sum(x['verified'] for x in c)}/{len(c)} 확인)")
        else:
            print(r["id"], r["error"])
    print("생성:", OUT)


if __name__ == "__main__":
    try:
        main()
    except (LLMError, search.DBNotBuilt) as e:
        sys.exit(str(e))
