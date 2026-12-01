"""제출 파일 형식 검사. 오류 문자열에는 id만 쓰고 질문 본문은 쓰지 않는다.

사용: .venv/bin/python contest/validate.py contest/out/run01/submission.json
"""
import json
import sys
from pathlib import Path

MAX_CONTEXTS = 5
MAX_PASSAGE = 500
MAX_FILE_BYTES = 3_000_000


def dump(submission) -> str:
    """제출 파일 직렬화(공식 Baseline과 같은 형식)."""
    return json.dumps(submission, ensure_ascii=False, indent=1)


def check(submission: dict, n: int = 250) -> list[str]:
    """형식 오류 목록. 빈 목록이면 통과."""
    results = submission.get("results") if isinstance(submission, dict) else None
    if not isinstance(results, list):
        return ["results 목록이 없음"]
    errors = []
    seen = set()
    expected = {f"q{i:03d}" for i in range(1, n + 1)}
    for pos, r in enumerate(results, 1):
        qid = r.get("id") if isinstance(r, dict) else None
        if not isinstance(qid, str):
            errors.append(f"{pos}번째 항목: id가 없음")
            continue
        if qid in seen:
            errors.append(f"{qid}: id 중복")
        elif qid not in expected:
            errors.append(f"{qid}: 알 수 없는 id")
        seen.add(qid)
        contexts = r.get("contexts")
        if not isinstance(contexts, list):
            errors.append(f"{qid}: contexts 목록이 없음")
            continue
        if not 1 <= len(contexts) <= MAX_CONTEXTS:
            errors.append(f"{qid}: contexts 개수 {len(contexts)}")
        for i, c in enumerate(contexts, 1):
            if not isinstance(c, str) or not c.strip():
                errors.append(f"{qid}: {i}번째 빈 passage")
            elif len(c) > MAX_PASSAGE:
                errors.append(f"{qid}: {i}번째 passage {MAX_PASSAGE}자 초과({len(c)}자)")
    errors += [f"{qid}: id 누락" for qid in sorted(expected - seen)]
    size = len(dump(submission).encode("utf-8"))
    if size > MAX_FILE_BYTES:
        errors.append(f"파일 크기 {size:,}B > 3MB")
    return errors


def main(argv: list[str]) -> int:
    path = Path(argv[1])
    errors = check(json.loads(path.read_text(encoding="utf-8")))
    if path.stat().st_size > MAX_FILE_BYTES and not any("3MB" in e for e in errors):
        errors.append(f"파일 크기 {path.stat().st_size:,}B > 3MB")
    print("형식 검사 통과" if not errors else "\n".join(errors))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
