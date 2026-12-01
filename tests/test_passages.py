"""기본 설정(200/0/500)의 제출 passage가 PDF 쪽 원문의 변환인지 검사한다(chunk.body가 아니라 쪽 원문과 비교).

변환 정의는 contest/RUNS.md 'passage 정의와 검증'. 글자 순서가 원문 줄 순서와 어긋나는 passage는
고치지 않고 개수만 고정해 둔다(Task 5c에서 처리). data/policy.pdf가 없으면 건너뛴다.
"""
import re
from collections import Counter
from pathlib import Path

import pymupdf
import pytest

from policyrag.chunk import build_chunks
from policyrag.parse import _clean, is_furniture
from policyrag.retriever import RetrieverConfig

PDF = Path(__file__).resolve().parent.parent / "data" / "policy.pdf"
pytestmark = pytest.mark.skipif(not PDF.exists(), reason="data/policy.pdf 없음")

# RUNS.md에 적은 값. 파서가 나아져 줄면 통과하고, 늘면 실패한다.
MAX_NOT_CONTIGUOUS_AFTER_FOOTER_REMOVAL = 441
MAX_PIECES_OUT_OF_ORDER = 55


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


@pytest.fixture(scope="module")
def world():
    cfg = RetrieverConfig.default()
    assert (cfg.max_chars, cfg.overlap, cfg.window) == (200, 0, 500)
    chunks = build_chunks(PDF, cfg.max_chars, cfg.overlap, cfg.window)
    raw, clean = {}, {}
    with pymupdf.open(PDF) as doc:
        for page in doc:
            n = page.number + 1
            raw[n] = squash(page.get_text())
            lines = []
            for block in page.get_text("dict")["blocks"]:
                for ln in block.get("lines", []):
                    text = _clean("".join(s["text"] for s in ln["spans"]))
                    span = next((s for s in ln["spans"] if s["text"].strip()), ln["spans"][0])
                    if text.strip() and not is_furniture(text, ln["bbox"][1], span["size"], span["font"]):
                        lines.append(text)
            clean[n] = squash("\n".join(lines))
    return chunks, raw, clean


def span_of(source: dict, c) -> str:
    return "".join(source.get(p, "") for p in range(c.page, c.page_end + 1))


def test_every_passage_within_500_chars(world):
    chunks, _, _ = world
    assert len(chunks) > 1000
    assert max(len(c.text) for c in chunks) <= 500


def test_no_character_that_is_not_in_the_page_text(world):
    chunks, raw, _ = world
    bad = []
    for c in chunks:
        have, want = Counter(span_of(raw, c)), Counter(squash(c.text))
        if any(want[ch] > have[ch] for ch in want):
            bad.append((c.id, c.page, c.page_end))
    assert not bad, bad[:10]


def test_reading_order_is_explained_by_page_text_except_known_cases(world):
    chunks, _, clean = world
    not_contiguous, out_of_order = 0, 0
    for c in chunks:
        text = span_of(clean, c)
        not_contiguous += squash(c.text) not in text
        out_of_order += any(squash(x) not in text for x in c.text.split("\n") if squash(x))
    assert out_of_order <= MAX_PIECES_OUT_OF_ORDER
    assert not_contiguous <= MAX_NOT_CONTIGUOUS_AFTER_FOOTER_REMOVAL
