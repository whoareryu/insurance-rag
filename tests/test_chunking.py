"""청킹 함수 단위 테스트."""
import re

from chunking import clean_markdown, clause_sections, fixed_chunks, recursive_chunks

TEXT = "가나다라마바사아자차카타파하 " * 40


def test_fixed_size_and_overlap():
    chunks = fixed_chunks(TEXT, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert all(len(c) == 200 for c in chunks[:-1])
    for a, b in zip(chunks, chunks[1:]):
        assert a[-40:] == b[:40]


def test_fixed_no_loss():
    chunks = fixed_chunks(TEXT, size=200, overlap=40)
    rebuilt = chunks[0] + "".join(c[40:] for c in chunks[1:])
    assert rebuilt == TEXT


def test_recursive_size_and_no_loss():
    text = "\n\n".join(f"{i}번 문단입니다. 보험금을 지급합니다 {i * 7919 % 1000}." for i in range(60))
    chunks = recursive_chunks(text, size=200, overlap=40)
    assert len(chunks) > 3
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[0].startswith("0번")
    # 공백을 무시하고, 이웃 조각이 겹칠 수 있음을 감안해 모든 글자가 어느 조각에든 포함되는지 확인
    norm = lambda s: re.sub(r"\s+", "", s)
    full = norm(text)
    covered = [False] * len(full)
    cur = 0
    for c in chunks:
        piece = norm(c)
        pos = full.find(piece, max(cur - 80, 0))
        assert pos >= 0, "조각이 원문에 없음"
        for k in range(pos, pos + len(piece)):
            covered[k] = True
        cur = pos + 1
    assert all(covered)


def test_empty():
    assert fixed_chunks("") == []
    assert recursive_chunks("") == []
    assert clause_sections("") == []


def test_clause_sections_detects_suffix_article():
    text = "제2조의4 정의\n① 내용\n제2조의5 크라운치료의 정의\n본문\n"
    secs = clause_sections(text)
    assert [c for c, _ in secs] == ["제2조의4", "제2조의5"]


def test_midsentence_reference_not_split():
    text = "제3조 보험금\n① 제2조의5에서 정한 치료를 받은 때\n제2조의5에서 정한 경우도 같습니다.\n"
    secs = clause_sections(text)
    assert [c for c, _ in secs] == ["제3조"]


def test_markdown_prefix_allowed():
    text = "## 제5조 지급\n본문\n**제6조(의무)** 내용\n"
    assert [c for c, _ in clause_sections(text)] == ["제5조", "제6조"]


def test_text_before_first_clause_is_none_and_lossless():
    text = "머리말입니다.\n제1조 목적\n내용\n제2조 정의\n내용2"
    secs = clause_sections(text)
    assert secs[0][0] is None
    assert secs[0][1].startswith("머리말")
    assert "".join(t for _, t in secs) == text


def test_clause_sections_lossless_on_empty_prefix():
    text = "제1조 목적\n내용"
    secs = clause_sections(text)
    assert secs == [("제1조", text)]


def test_wrapped_reference_with_paren_is_not_heading():
    text = "제3조 보험금\n본문\n제3조(의료기관)에서 규정한 기관을 말합니다.\n"
    assert [c for c, _ in clause_sections(text)] == ["제3조"]


def test_particles_after_number_mean_reference():
    for line in ("제3조에 따라 지급", "제3조 및 제4조에서", "제3조, 제4조", "제3조의 규정", "제3조를 적용", "제3조(의료기관)를 말합니다"):
        assert clause_sections("제1조 목적\n" + line + "\n")[-1][0] == "제1조", line


def test_plain_and_paren_headings_still_recognised():
    text = "제3조 보험금의 지급사유\n본문\n제4조(보험료) 납입\n본문\n## 제5조의2 특례\n본문"
    assert [c for c, _ in clause_sections(text)] == ["제3조", "제4조", "제5조의2"]


def test_list_prefix_is_reference_not_heading():
    text = "제3조 보험금\n- 제3조 보험금의 지급사유에 해당하면\n- 제4조 에 따라\n"
    assert [c for c, _ in clause_sections(text)] == ["제3조"]


def test_clean_markdown_unescapes_and_strips_image_markers():
    md = "<!-- image -->\n\n## 제1조 정의\n\n&lt;부표5&gt; A &amp; B\n<!-- image -->\n끝"
    out = clean_markdown(md)
    assert "<!--" not in out
    assert "<부표5> A & B" in out
    assert "&lt;" not in out and "&amp;" not in out
    assert "## 제1조 정의" in out
    assert "\n\n\n" not in out
