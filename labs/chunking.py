"""청킹 함수 모음: 고정 길이, 재귀 분할, 조항(조) 단위 분할."""
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

# 줄 맨 앞(Markdown '#', '**', 목록 기호 허용)의 "제n조" 또는 "제n조의m".
# 뒤에는 공백·괄호·'*'·줄끝만 허용하여 "제2조의5에서 정한" 같은 문장 중간 참조를 거른다.
# "제2조 및 제3조" 처럼 이어지는 참조는 "및/또는"으로 거른다.
CLAUSE_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*|>[ \t]*|[-*][ \t]+)?\**[ \t]*"
    r"(제\d+조(?:의\d+)?)"
    r"(?=\**(?:[ \t]*$|[ \t(\[“\"'*]))"
    r"(?![ \t]*(?:및|또는)[ \t])",
    re.MULTILINE,
)


def fixed_chunks(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """글자 수 기준 고정 길이 조각. 이웃 조각은 overlap자 겹친다."""
    if not text:
        return []
    if overlap >= size:
        raise ValueError("overlap은 size보다 작아야 합니다")
    step = size - overlap
    chunks = []
    start = 0
    while True:
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += step
    return chunks


def recursive_chunks(text: str, size: int = 200, overlap: int = 40) -> list[str]:
    """문단 -> 줄 -> 공백 -> 글자 순으로 의미 경계를 우선해 자른다."""
    if not text or not text.strip():
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_text(text)


def clause_sections(text: str) -> list[tuple[str | None, str]]:
    """조 제목 줄에서 잘라 (조 이름, 본문) 목록을 만든다.

    조 앞의 텍스트는 clause None. 이어 붙이면 원문과 같다(유실 없음).
    """
    if not text:
        return []
    starts = [(m.start(), m.group(1)) for m in CLAUSE_RE.finditer(text)]
    sections: list[tuple[str | None, str]] = []
    first = starts[0][0] if starts else len(text)
    if first > 0:
        sections.append((None, text[:first]))
    for i, (pos, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        sections.append((name, text[pos:end]))
    return sections
