"""청킹 함수 단위 테스트."""
from chunking import clause_sections, fixed_chunks, recursive_chunks

TEXT = "가나다라마바사아자차카타파하 " * 40


def test_fixed_size_and_overlap():
    chunks = fixed_chunks(TEXT, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    for a, b in zip(chunks, chunks[1:]):
        assert a[-40:] == b[:40]


def test_fixed_no_loss():
    chunks = fixed_chunks(TEXT, size=200, overlap=40)
    rebuilt = chunks[0] + "".join(c[40:] for c in chunks[1:])
    assert rebuilt == TEXT


def test_recursive_size_and_no_loss():
    text = ("제1항 내용입니다. 보험금을 지급합니다.\n\n" * 30)
    chunks = recursive_chunks(text, size=200, overlap=40)
    assert all(len(c) <= 200 for c in chunks)
    joined = "".join(chunks)
    for word in ("제1항", "지급합니다"):
        assert word in joined
    assert chunks[0].startswith("제1항")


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
