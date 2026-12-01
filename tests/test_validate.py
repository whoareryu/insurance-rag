"""제출 파일 형식 검사."""
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from contest.validate import check, dump

VALIDATE = Path(__file__).resolve().parent.parent / "contest" / "validate.py"


def ok(n=3):
    return {"results": [{"id": f"q{i:03d}", "question": "질문", "contexts": ["근거"] * 5} for i in range(1, n + 1)]}


def test_valid():
    assert check(ok(), n=3) == []
    assert check(ok(250)) == []


def test_missing_duplicate_unknown_id():
    s = ok(); s["results"].pop()
    assert any("누락" in e and "q003" in e for e in check(s, n=3))
    s = ok(); s["results"].append(copy.deepcopy(s["results"][0]))
    assert any("중복" in e and "q001" in e for e in check(s, n=3))
    s = ok(); s["results"][0]["id"] = "q999"
    errs = check(s, n=3)
    assert any("q999" in e for e in errs) and any("누락" in e for e in errs)


def test_context_counts():
    for bad in ([], ["a"] * 6):
        s = ok(); s["results"][1]["contexts"] = bad
        errs = check(s, n=3)
        assert len(errs) == 1 and "q002" in errs[0] and "개수" in errs[0]
    s = ok(); s["results"][1]["contexts"] = ["a"]
    assert check(s, n=3) == []


def test_empty_and_non_string_passage():
    for bad in ("", "  \n", None, 3):
        s = ok(); s["results"][0]["contexts"][2] = bad
        errs = check(s, n=3)
        assert len(errs) == 1 and "빈 passage" in errs[0] and "q001" in errs[0]


def test_500_limit():
    s = ok(); s["results"][0]["contexts"][0] = "가" * 500
    assert check(s, n=3) == []
    s["results"][0]["contexts"][0] = "가" * 501
    errs = check(s, n=3)
    assert len(errs) == 1 and "500자 초과" in errs[0]


def test_3mb_limit():
    s = ok(250)
    for r in s["results"]:
        r["contexts"] = ["가" * 490] * 5
    s["results"][0]["question"] = "x" * 3_000_000
    errs = check(s)
    assert len(errs) == 1 and "3MB" in errs[0]
    assert len(dump(s).encode()) > 3_000_000


def test_malformed_never_raises():
    for s in ({}, {"results": None}, {"results": "x"}, [], {"results": [1, {}, {"id": "q001"}]},
              {"results": [{"id": "q001", "contexts": "문자열"}]}):
        assert check(s, n=1), s
    s = ok(); s["results"][0]["id"] = ["x"]
    assert check(s, n=3)


def test_errors_never_echo_question_text():
    s = ok(); s["results"][0].update(question="비밀질문", contexts=[])
    assert not any("비밀질문" in e for e in check(s, n=3))


def test_lone_surrogate_and_non_json_values_return_errors():
    s = ok(); s["results"][0]["contexts"][0] = "근거\ud800"
    errs = check(s, n=3)
    assert errs and any("q001" in e and "UTF-8" in e for e in errs)
    s = ok(); s["results"][0]["question"] = "질문\udc00"
    assert any("UTF-8" in e for e in check(s, n=3))
    for bad in (object(), {1, 2}, float("nan"), b"x"):
        s = ok(); s["results"][0]["extra"] = bad
        assert any("JSON" in e for e in check(s, n=3)), bad
    s = ok(); s["results"][0]["self"] = s
    assert any("JSON" in e for e in check(s, n=3))
    s = ok(); s["results"][0]["id"] = "q\ud800"
    assert all(e.encode("utf-8") for e in check(s, n=3))


@pytest.mark.parametrize("make", ["missing_arg", "missing_file", "directory", "not_json", "not_utf8", "deep", "surrogate"])
def test_cli_reports_errors_without_traceback(tmp_path, make):
    f = tmp_path / "submission.json"
    if make == "directory":
        f.mkdir()
    elif make == "not_json":
        f.write_text("{이건 json이 아님", encoding="utf-8")
    elif make == "not_utf8":
        f.write_bytes('{"results": "한글"}'.encode("cp949"))
    elif make == "deep":
        f.write_text("[" * 200_000, encoding="utf-8")
    elif make == "surrogate":
        f.write_text(json.dumps({"results": [{"id": "q\ud800", "contexts": ["\ud800"]}]}), encoding="utf-8")
    args = [] if make == "missing_arg" else [str(f)]
    r = subprocess.run([sys.executable, str(VALIDATE), *args], capture_output=True, text=True)
    assert r.returncode == 1
    assert "Traceback" not in r.stderr + r.stdout
    assert r.stdout.strip()
    if make == "missing_arg":
        assert "사용" in r.stdout


def test_cli_accepts_valid_file(tmp_path):
    f = tmp_path / "submission.json"
    f.write_text(dump(ok(250)), encoding="utf-8")
    r = subprocess.run([sys.executable, str(VALIDATE), str(f)], capture_output=True, text=True)
    assert r.returncode == 0 and "통과" in r.stdout
