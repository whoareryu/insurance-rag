"""약관 파서·조항 청킹: 실제 PDF로 검증. PDF가 없으면 건너뛴다."""
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf
import pytest

from policyrag import chunk as chunk_mod
from policyrag.chunk import build_chunks
from policyrag.parse import is_furniture, load_lines, load_sections

PDF = Path(__file__).resolve().parent.parent / "data" / "policy.pdf"
needs_pdf = pytest.mark.skipif(not PDF.exists(), reason="data/policy.pdf 없음")

TOC_PAGES = {7, 8, 9, 84, 85, 118, 119, 150, 151, 186, 194, 198, 206, 222, 233}
BLANK_PAGES = {2, 116, 148, 184, 192, 204, 264, 292, 294}
TITLE_PAGES = {1, 6, 10, 11, 27, 29, 83, 117, 149, 185, 193, 197, 205, 221, 231}


def norm(text):
    return re.sub(r"[\s\x01]+", "", unicodedata.normalize("NFKC", text))


@pytest.fixture(scope="module")
def chunks():
    return build_chunks(PDF)


@pytest.fixture(scope="module")
def lines():
    return load_lines(PDF)


@pytest.mark.parametrize("text", [
    "SHINHAN LIFE", "SHINHAN LIFE 5", "221215220000000204", "2212152200000002133", "- 12 -", "38",
    "ThePride신한우리아이치아보험PlusⅢ(무배당, 갱신형) 38", "표준하체인수특약",
])
def test_furniture_in_footer_zone(text):
    assert is_furniture(text, y=810, size=9.0, font="AllAndNone")


def test_body_is_not_furniture():
    assert not is_furniture("보험금을 지급합니다.", y=300, size=14.0, font="OneShinhan-Light")
    assert not is_furniture("100", y=484, size=11.7, font="OneShinhan-Light")  # 장해 지급률 표 값
    # 꼬리글 높이까지 내려온 본문(15쪽)
    assert not is_furniture("실제 보장은 가입하신 특약에 한해 이뤄집니다.", y=809, size=11.0, font="OneShinhan-Light")


@needs_pdf
def test_no_furniture_left(lines, chunks):
    for t in [l.text for l in lines] + [c.text for c in chunks]:
        assert "SHINHAN LIFE" not in t
        assert not re.search(r"22121522\d{8,}", t)
        assert not re.search(r"^\s*- \d+ -\s*$", t, re.M)
        assert not re.search(r"^ThePride신한우리아이치아보험PlusⅢ\(무배당, 갱신형\) *\d+$", t, re.M)
        assert "\x01" not in t


@needs_pdf
def test_toc_blank_title_pages_have_no_lines(lines, chunks):
    pages = {l.page for l in lines}
    assert pages == set(range(1, 295)) - TOC_PAGES - BLANK_PAGES - TITLE_PAGES
    # 목차 쪽에서 시작하거나 끝나는 청크도 없다
    for c in chunks:
        assert c.page not in TOC_PAGES | BLANK_PAGES | TITLE_PAGES
        assert c.page_end not in TOC_PAGES | BLANK_PAGES | TITLE_PAGES
        assert "목 차" not in c.text
    # 232쪽: 목차 앞 안내문은 남고 목차 항목은 없다
    p232 = norm("".join(l.text for l in lines if l.page == 232))
    assert "실제법령의내용이우선합니다" in p232 and "6-1." not in p232


@needs_pdf
def test_length_and_index_text(chunks):
    assert len({c.id for c in chunks}) == len(chunks)
    for c in chunks:
        assert 0 < len(c.text) <= 500
        assert c.rider and c.rider in c.index_text
        assert c.clause in c.index_text and c.gwan in c.index_text
        assert c.text in c.index_text
        assert c.page <= c.page_end
    # 조항 본문(주계약·특약)은 모두 조항명이 있고 대부분 200~500자
    body = [c for c in chunks if re.search(r"제\d+조", c.clause)]
    assert len(body) > 300
    assert sum(200 <= len(c.text) <= 500 for c in body) / len(body) > 0.9


@needs_pdf
def test_text_is_verbatim(chunks):
    """passage에 PDF에 없는 글자를 덧붙이지 않는다: 글자 개수가 원문 쪽을 넘지 않고 2-gram 95% 이상이 원문에 있다.

    가이드북(다단 그림 쪽)은 읽기 순서가 원문 스트림과 달라 글자 개수만 본다.
    """
    doc = pymupdf.open(PDF)
    raw = {i + 1: norm(p.get_text()) for i, p in enumerate(doc)}
    weak = []
    for c in chunks:
        pages = "".join(raw[p] for p in range(c.page, c.page_end + 1))
        assert not Counter(norm(c.text)) - Counter(pages), (c.id, c.page)
        bi = [norm(c.text)[i:i + 2] for i in range(len(norm(c.text)) - 1)]
        if c.page >= 32 and sum(b in pages for b in bi) / len(bi) < 0.95:
            weak.append(c.id)
    assert not weak


@needs_pdf
def test_body_line_coverage(chunks):
    """파서와 독립적으로 읽은 원문 줄의 98% 이상이 어떤 청크에 통째로 들어 있다."""
    by_page = {}
    for c in chunks:
        for p in range(c.page, c.page_end + 1):
            by_page.setdefault(p, []).append(norm(c.text))
    total = missing = 0
    for pno, page in enumerate(pymupdf.open(PDF), 1):
        if pno in TOC_PAGES | TITLE_PAGES or pno == 232:
            continue
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                t = norm("".join(s["text"] for s in ln["spans"]))
                if not t or (ln["bbox"][1] > 800 and ln["spans"][0]["font"] in ("AllAndNone", "Haansoft20Batang")):
                    continue
                total += 1
                missing += not any(t in text for text in by_page.get(pno, []))
    assert total > 6000
    assert (total - missing) / total >= 0.98, (missing, total)


@needs_pdf
def test_sentence_across_page_break_not_lost(chunks):
    # 40→41쪽, 41→42쪽, 44→45쪽에 걸친 문장이 한 청크에 이어져 있다
    for a, b in [(40, 41), (41, 42), (44, 45)]:
        cross = [c for c in chunks if c.page <= a and c.page_end >= b]
        assert cross, (a, b)
    joined = [norm(c.text) for c in chunks]
    assert any(norm("보험금 지급사유 중 해당 재해와 관련한 보험금을 지급하지 않고, 보험료 납입면제사유 중 해당 재해와 관련한 "
                    "보험료납입을 면제하지 않습니다.") in t for t in joined)
    c = next(c for c in chunks if norm("최초계약의 계약일부터 1년 미만에 크라운치료보험금") in norm(c.text) and c.page == 44)
    assert c.rider == "주계약" and c.clause.startswith("제4조") and c.page_end == 45


@needs_pdf
def test_sections_come_from_document():
    sections = load_sections(PDF)
    main = [s for s in sections if s.kind == "main"]
    riders = [s.name for s in sections if s.kind == "rider"]
    assert len(main) == 1 and (main[0].start, main[0].end) == (32, 82)
    assert len(riders) == 8 and all("특약" in r for r in riders)
    doc = pymupdf.open(PDF)
    for s in sections:
        if s.kind == "rider":  # 표지 쪽에 같은 이름이 적혀 있다
            assert norm(s.name) in norm(doc[s.start - 1].get_text())
    src = Path(chunk_mod.__file__).read_text() + Path(chunk_mod.__file__).with_name("parse.py").read_text()
    assert not any(r in src for r in riders)


@needs_pdf
def test_rider_separates_same_numbered_clauses(chunks):
    sub = [c for c in chunks if c.rider == "표준하체인수특약"]
    assert sub and all(221 <= c.page <= 230 for c in sub)
    purpose = [c for c in chunks if "제1조 목적" in c.clause]
    assert {"주계약", "표준하체인수특약"} <= {c.rider for c in purpose}
    assert all(32 <= c.page <= 82 for c in chunks if c.rider == "주계약")
    assert len({c.rider for c in chunks if c.rider == "주계약" or c.rider.find("특약") >= 0}) in range(9, 12)


@needs_pdf
def test_clause_names(chunks):
    main = " ".join(c.clause for c in chunks if c.rider == "주계약")
    for n in range(1, 45):
        assert f"제{n}조 " in main, n
    assert "제2조의4" in main
    c = next(c for c in chunks if norm("① 이 계약에 있어서 “충전치료”란") in norm(c.text) and c.rider == "주계약")
    assert "제2조의6" in c.clause and "제1관" in c.gwan
    assert any("부표1" in c.clause for c in chunks if c.rider == "주계약")


@needs_pdf
def test_table_rows_intact(chunks):
    """장해분류표: 항목과 지급률이 같은 줄에 온다."""
    t = next(c.text for c in chunks if c.page <= 266 <= c.page_end and "두 눈이 멀었을 때" in c.text)
    assert re.search(r"1\) 두 눈이 멀었을 때\s*100", t)
    assert re.search(r"2\) 한 눈이 멀었을 때\s*50", t)
    # 지급기준표: 치수치료 행이 한 청크
    assert any(norm("치료치아 1개당") in norm(c.text) and "보험가입금액의 0.3%" in c.text and "치수치료" in c.text
               for c in chunks if c.page <= 79 <= c.page_end)


@needs_pdf
def test_deterministic(chunks):
    assert build_chunks(PDF) == chunks


def test_long_sentence_split_keeps_all_text():
    s = "가나다라마바사아자차 " * 120
    parts = chunk_mod.split_long(s.strip(), 500)
    assert all(len(p) <= 500 for p in parts)
    assert norm("".join(parts)) == norm(s)
    s2 = ("보험금을 지급합니다. " * 50).strip()
    parts = chunk_mod.split_long(s2, 500)
    assert all(p.rstrip().endswith("다.") for p in parts) and norm("".join(parts)) == norm(s2)


@needs_pdf
def test_bad_max_chars():
    with pytest.raises(ValueError):
        build_chunks(PDF, max_chars=100, overlap=100)


@needs_pdf
def test_minus_sign_kept(chunks):
    """61쪽 감액 예시의 빼기 표시(soft hyphen으로 저장됨)를 지우면 뜻이 바뀐다."""
    assert any("400만원\xad200만원" in norm(c.text) for c in chunks if c.page <= 61 <= c.page_end)


def raw_body(doc, pno):
    """쪽 원문(스트림 순서)에서 꼬리글만 뺀 글자."""
    out = []
    for b in doc[pno - 1].get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            t = "".join(s["text"] for s in ln["spans"])
            if not t.strip() or (ln["bbox"][1] > 800 and ln["spans"][0]["font"] in ("AllAndNone", "Haansoft20Batang")):
                continue
            out.append(norm(t))
    return "".join(out)


def is_verbatim(segment, raws):
    """원문에 연속으로 있거나, 쪽 경계에서 둘로 나뉘어 이웃한 두 쪽에 연속으로 있다."""
    s = norm(segment)
    if any(s in r for r in raws):
        return True
    return any(s[:k] in a and s[k:] in b for a, b in zip(raws, raws[1:]) for k in range(1, len(s)))


@needs_pdf
def test_paragraphs_and_cells_are_contiguous_in_source(chunks):
    """줄바꿈으로 구분된 문단·칸마다 PDF 원문에 글자 그대로 이어져 있다(칸 사이 섞임 없음)."""
    doc = pymupdf.open(PDF)
    raw = {p: raw_body(doc, p) for p in range(1, doc.page_count + 1)}
    bad, seen = [], set()
    for c in chunks:
        if c.page < 32:
            continue
        raws = [raw[p] for p in range(c.page, c.page_end + 1) if raw[p]]
        seen.update(range(c.page, c.page_end + 1))
        bad += [(c.id, c.page, seg[:60]) for seg in c.text.split("\n") if not is_verbatim(seg, raws)]
    assert {79, 94, 113, 144, 181} <= seen
    assert not bad, (len(bad), bad[:20])


@needs_pdf
def test_wrapped_cells_not_interleaved(chunks):
    def on(page):
        return [norm(c.text) for c in chunks if c.page <= page <= c.page_end]

    for days in ("31일 이후부터 60일", "61일 이후부터 90일"):
        rate = "4.0" if days.startswith("31") else "6.0"
        row = norm(f"지급기일의 {days} 이내 기간 보험계약대출이율 + 가산이율({rate}%)")
        for page in (113, 181):
            assert any(row in t for t in on(page)), (page, days)
    row79 = norm("구 분 지급금액 유 치 보험가입금액의 0.2% 영구치 보험가입금액의 1%")
    assert any(row79 in t for t in on(79))
    for c in chunks:
        if c.page <= 144 <= c.page_end:
            assert not re.search(r"지급함\)[ ]?크라운", c.text)
