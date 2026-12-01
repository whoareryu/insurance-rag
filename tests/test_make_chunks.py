"""make_chunks의 쪽·조항 귀속과 위치 탐색 테스트(합성 2쪽 문서)."""
import pytest

from make_chunks import PageText, build_all, clause_at, locate

DUP = "같은 문장이 반복됩니다 보험금을 지급합니다. "
PAGES = {
    10: "## 제1조 목적\n\n" + DUP * 12 + "\n",   # 한 조가 쪽 경계를 넘도록 길게
    11: DUP * 12 + "\n\n## 제2조 정의\n\n" + DUP * 2,
}


def test_page_at_and_clause_at():
    pt = PageText(PAGES)
    assert pt.page_at(0) == 10
    second = pt.starts[1]
    assert pt.page_at(second - 1) == 10
    assert pt.page_at(second) == 11
    assert clause_at(pt.text, second + 1) == "제1조"  # 쪽을 넘어도 유지
    assert clause_at(pt.text, pt.text.index("제2조") + 1) == "제2조"
    assert clause_at(pt.text, 0) == "제1조"


def test_build_all_page_and_clause_attribution_with_duplicates():
    pt = PageText(PAGES)
    rows = build_all(pt, [[1, "관", 10]])
    assert all(len(r["text"]) <= 200 for r in rows)
    assert [r["clause"] for r in rows if r["page"] == 10] == ["제1조"] * sum(r["page"] == 10 for r in rows)
    crossing = [r for r in rows if r["page"] == 11 and r["clause"] == "제1조"]
    assert crossing, "쪽을 넘어 이어지는 조항은 clause를 유지해야 함"
    assert rows[-1]["clause"] == "제2조" and rows[-1]["page"] == 11
    assert {r["section"] for r in rows} == {"관"}
    assert [r["chunk_id"] for r in rows] == [f"c{i:04d}" for i in range(1, len(rows) + 1)]
    # 중복 문장 때문에 모든 조각의 쪽이 첫 위치로 쏠리지 않는다: 쪽이 10에서 11로 단조 증가
    pages = [r["page"] for r in rows]
    assert pages == sorted(pages)


def test_locate_uses_cursor_for_duplicates_and_raises_when_missing():
    text = "AAAA BBBB AAAA BBBB"
    assert locate(text, ["AAAA", "BBBB", "AAAA", "BBBB"]) == [0, 5, 10, 15]
    with pytest.raises(ValueError):
        locate(text, ["AAAA", "ZZZZ"])


def test_locate_skips_earlier_duplicate_inside_previous_piece():
    # 두 번째 조각 "abab"은 첫 조각 안(2번)에도 있지만, 오버랩 2를 감안한 실제 시작은 4
    text = "abababab"
    assert locate(text, ["ababab", "abab"], overlap=2) == [0, 4]
    # 앞뒤 공백이 strip된 조각이어도 하한이 깨지지 않는다
    assert locate("xx ab ab ab yy", ["xx ab ab", "ab ab yy"], overlap=3) == [0, 6]
