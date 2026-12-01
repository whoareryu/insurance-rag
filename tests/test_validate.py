"""제출 파일 형식 검사."""
import copy

from contest.validate import check, dump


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
