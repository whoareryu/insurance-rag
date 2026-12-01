"""청킹 함수 모음: 고정 길이, 재귀 분할, 조항(조) 단위 분할."""
import html
import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

# 줄 맨 앞(Markdown '#', '**' 허용)의 "제n조" 또는 "제n조의m". 목록 기호('- ')가 붙은 줄은 본문 참조로 본다.
# 번호 바로 뒤에는 공백·괄호·'*'·줄끝만 허용한다("제2조의5에서 정한" 같은 문장 중간 참조 제외).
# 제목 뒤 괄호 "(의료기관)" 다음에 조사(에서/에/의/를/을/은/는/로/…)나 쉼표가 붙으면 참조 문장이므로 제외한다.
# 공백을 두고 "및/또는/에 따라…"가 이어지는 경우도 참조로 본다.
_PARTICLE = r"(?:에서|에게|에는|에도|에|의|를|을|은|는|이|가|과|와|로|으로|도|만|부터|까지|,|，)"
CLAUSE_RE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?\**[ \t]*"
    r"(제\d+조(?:의\d+)?)"
    r"(?=\**(?:[ \t]*$|[ \t(\[“\"'*]))"
    r"(?![ \t]*(?:및|또는|에 따라|에 의하여|에 의해)[ \t])"
    r"(?!\**[ \t]*[(（\[][^)）\]\n]*[)）\]]\**" + _PARTICLE + r")",
    re.MULTILINE,
)

_IMAGE_RE = re.compile(r"^[ \t]*<!--\s*image\s*-->[ \t]*\n?", re.MULTILINE)


def clean_markdown(md: str) -> str:
    """Docling 출력 정리: 이미지 표지(<!-- image -->) 제거, HTML 엔티티 복원(&lt; -> <)."""
    md = _IMAGE_RE.sub("", md)
    md = html.unescape(md)
    return re.sub(r"\n{3,}", "\n\n", md).strip("\n") + "\n"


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
