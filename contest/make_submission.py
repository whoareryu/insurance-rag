"""최종 제출 파일: RetrieverConfig.default()로 contest/out/final/에 submission.json과 submit_check.html을 쓴다.

사용: .venv/bin/python contest/make_submission.py [--out final2 --config '<RetrieverConfig JSON>']
     기본은 RetrieverConfig.default()로 contest/out/final/. 2순위 후보는 --out·--config로 따로 쓴다.
질문은 프로그램이 읽기만 하고 화면에 출력하지 않는다. 로컬 모델만 쓰고 점수 캐시도 쓰지 않는다(매번 새로 계산).
"""
import argparse
import hashlib
import html
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from contest.validate import MAX_CONTEXTS, check, dump  # noqa: E402
from policyrag.index import ModelMissing  # noqa: E402
from policyrag.retriever import PolicyRetriever, RetrieverConfig  # noqa: E402

TEMPLATE = ROOT / "data" / "submission_template.json"
OUT_DIR = ROOT / "contest" / "out" / "final"


def build(template: list[dict], retriever: PolicyRetriever) -> tuple[dict, list[list[str]], list[str]]:
    results, sources = [], []
    for q in template:
        hits = retriever.search(q["question"], MAX_CONTEXTS)
        results.append({"id": q["id"], "question": q["question"], "contexts": [h.chunk.text for h in hits]})
        sources.append([f"p.{h.chunk.page} · {h.chunk.rider} {h.chunk.clause}".strip() for h in hits])
    submission = {"results": results}
    errors = check(submission)
    errors += [f"{r['id']}: passage {len(r['contexts'])}개" for r in results if len(r["contexts"]) != MAX_CONTEXTS]
    return submission, sources, errors


def write(submission: dict, sources: list[list[str]], errors: list[str], out_dir: Path = OUT_DIR) -> str:
    """저장하고 submission.json의 SHA256을 돌려준다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    body = dump(submission).encode("utf-8")
    (out_dir / "submission.json").write_bytes(body)
    digest = hashlib.sha256(body).hexdigest()
    esc = html.escape
    rows = "".join(
        f"<details><summary><b>{esc(r['id'])}</b> {esc(r['question'])}</summary>"
        + "".join(f"<p><b>{i}위 · {esc(s)}</b><br>{esc(c)}</p>"
                  for i, (c, s) in enumerate(zip(r["contexts"], src), 1)) + "</details>"
        for r, src in zip(submission["results"], sources))
    status = "통과" if not errors else "실패: " + esc("; ".join(errors[:10]))
    (out_dir / "submit_check.html").write_text(
        "<!doctype html><html lang=ko><meta charset=utf-8><title>제출 전 점검</title>"
        "<style>body{font-family:sans-serif;max-width:960px;margin:24px auto;padding:0 16px}"
        "details{border-bottom:1px solid #ddd;padding:6px 0}"
        "p{font-size:14px;white-space:pre-wrap;background:#f6f6f6;padding:6px}</style>"
        f"<h1>제출 전 점검</h1><p>질문 {len(submission['results'])}개 · {len(body):,}B · 형식 검사: {status}"
        f"<br>SHA256 {digest}</p>{rows}</html>", encoding="utf-8")
    return digest


def load_template() -> list[dict]:
    return json.loads(TEMPLATE.read_text(encoding="utf-8"))["results"]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=OUT_DIR.name, help="contest/out/ 아래 폴더 이름")
    p.add_argument("--config", help="RetrieverConfig JSON(없으면 default)")
    a = p.parse_args(argv or [])
    config = RetrieverConfig.from_json(a.config) if a.config else RetrieverConfig.default()
    t0 = time.time()
    template = load_template()
    try:  # 가중치가 없으면 다른 모델로 바꾸지 않고 멈춘다
        submission, sources, errors = build(template, PolicyRetriever(config=config, use_cache=False))
    except ModelMissing as e:
        print(e)
        return 1
    digest = write(submission, sources, errors, OUT_DIR.parent / a.out)
    print(f"질문 {len(template)}개 · 형식 검사 {'통과' if not errors else errors} · {time.time() - t0:.0f}초")
    print(f"SHA256 {digest}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
