"""약관 PDF 파서(PyMuPDF): 꼬리글·목차·표지·빈 쪽을 뺀 본문 줄을 읽기 순서로 돌려준다.

- 줄 끝 공백은 남긴다. 이 PDF는 어절 경계에서 줄이 바뀔 때만 줄 끝에 공백이 있어 줄 잇기에 쓴다.
- 표는 행 단위로 모아 같은 row 값을 준다(칸 → 위에서 아래 순).
- 구역(주계약·특약·별첨) 이름은 PDF 책갈피와 표지에서 읽는다.
"""
import re
import unicodedata
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import pymupdf

FOOTER_Y = 800
FOOTER_FONT = "AllAndNone"
FOOTER_RE = re.compile(r"^(?:SHINHAN LIFE(?: \d+)?|\d{14,}|- ?\d+ ?-|\d{1,3})$")
# 같은 시각 줄로 볼 수직 차이(pt)
Y_TOL = 4.0

# 제목 글자 색(남색 계열·회색)과 표/상자 머리글(흰색)
HEADING_COLORS = {0x13366D, 0x4C4C4C}
WHITE = 0xFFFFFF


@dataclass(frozen=True)
class Line:
    page: int
    text: str
    y: float = 0.0
    x0: float = 0.0
    x1: float = 0.0
    size: float = 0.0
    color: int = 0
    block: int = 0
    row: tuple | None = None  # (쪽, 표, 병합 묶음, 행). 표 밖이면 None


@dataclass(frozen=True)
class Section:
    name: str
    kind: str  # guide | main | rider | appendix
    start: int
    end: int


def squash(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


def is_furniture(text: str, y: float, size: float, font: str) -> bool:
    """쪽 아래 꼬리글(회사명·상품/특약명·쪽 번호·일련번호)인지 판정."""
    if y <= FOOTER_Y:
        return False
    return font == FOOTER_FONT or bool(FOOTER_RE.match(text.strip()))


def _clean(text: str) -> str:
    """추출 과정의 제어 문자(\\x01)는 어절 구분 자리에 쓰였으므로 공백으로 바꾼다."""
    if "\x01" in text:
        text = re.sub(r"[\x01 ]+", " ", text)
    return text


def _raw_lines(page) -> list[Line]:
    out = []
    for block in page.get_text("dict")["blocks"]:
        for ln in block.get("lines", []):
            text = _clean("".join(s["text"] for s in ln["spans"]))
            if not text.strip():
                continue
            span = next((s for s in ln["spans"] if s["text"].strip()), ln["spans"][0])
            x0, y0, x1, _ = ln["bbox"]
            if is_furniture(text, y0, span["size"], span["font"]):
                continue
            out.append(Line(page.number + 1, text, (ln["bbox"][1] + ln["bbox"][3]) / 2, x0, x1,
                            round(span["size"], 1), span["color"], block["number"]))
    return out


def _visual_rows(lines: list[Line]) -> list[list[Line]]:
    """높이가 같은 줄끼리 묶어 위→아래, 묶음 안은 왼쪽→오른쪽."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda l: (l.y, l.x0)):
        if rows and ln.y - rows[-1][0].y <= Y_TOL:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return [sorted(r, key=lambda l: l.x0) for r in rows]


VALUE_RE = re.compile(r"^[A-Z]?\d[\d.,~∼*+%]*$")
LIST_RE = re.compile(r"^\s*\d{1,2}\)")


def _pair_list(cols: list[list[Line]]) -> list[list[Line]] | None:
    """한 칸에 항목 목록, 다른 칸에 값(지급률·코드) 목록이 든 행을 항목별로 나눈다. 아니면 None.

    줄바꿈된 항목은 통째로 두고 그 뒤에 값을 붙인다. 한글이 든 칸은 값으로 보지 않는다.
    """
    if len(cols) != 2 or len(cols[1]) < 2 or not all(VALUE_RE.match(l.text.strip()) for l in cols[1]):
        return None
    numbered = any(LIST_RE.match(l.text) for l in cols[0])
    items: list[list[Line]] = []
    for ln in cols[0]:
        if not items or not numbered or LIST_RE.match(ln.text):
            items.append([ln])
        else:
            items[-1].append(ln)
    if len(items) != len(cols[1]):
        return None
    if not all(it[0].y - Y_TOL <= v.y <= it[-1].y + Y_TOL for it, v in zip(items, cols[1])):
        return None
    return [it + [v] for it, v in zip(items, cols[1])]


def _table_lines(table, lines: list[Line], tag: tuple) -> list[Line]:
    """표 하나에 속한 줄을 행 순서로 돌려준다. 세로 병합 칸이 걸친 행들은 같은 묶음 번호를 갖는다."""
    by_row: dict[int, dict[tuple, list[Line]]] = {}
    for ln in lines:
        cx = ln.x0 + min(5.0, (ln.x1 - ln.x0) / 2)
        hits = [(r, c) for r, row in enumerate(table.rows) for c in row.cells
                if c and c[0] - 2 <= cx <= c[2] + 2 and c[1] - 1 <= ln.y <= c[3] + 1]
        if hits:
            r, cell = min(hits, key=lambda h: (h[1][2] - h[1][0]) * (h[1][3] - h[1][1]))
            by_row.setdefault(r, {}).setdefault(tuple(cell), []).append(ln)
    out: list[Line] = []
    group, reach = -1, float("-inf")
    for r in sorted(by_row):
        cells = by_row[r]
        if min(c[1] for c in cells) >= reach - 1:
            group += 1
        reach = max(reach, *(c[3] for c in cells))
        # 칸 안은 PDF 스트림 순서(겹친 표도 이 순서에서는 칸이 섞이지 않는다)
        cols = [cells[c] for c in sorted(cells, key=lambda c: c[0])]
        pairs = _pair_list(cols)
        if pairs:
            for k, sub in enumerate(pairs):
                out += [replace(l, row=(*tag, f"{group}-{k}", f"{r}-{k}")) for l in sub]
        else:
            out += [replace(l, row=(*tag, str(group), str(r))) for col in cols for l in col]
    return out


def _page_lines(page) -> list[Line]:
    rest = _raw_lines(page)
    tables: list[list[Line]] = []
    for n, table in enumerate(page.find_tables().tables if rest else []):
        if table.row_count < 2 or table.col_count < 2:
            continue
        members = _table_lines(table, rest, (page.number + 1, n))
        if members:
            tables.append(members)
            taken = {(l.x0, l.y, l.text) for l in members}
            rest = [l for l in rest if (l.x0, l.y, l.text) not in taken]
    tables.sort(key=lambda t: min(l.y for l in t))
    # 칸이 감지되지 않은 다단 글이 섞이지 않게, 표 밖은 PDF 텍스트 블록 단위로 위→아래 정렬
    blocks: dict[int, list[Line]] = {}
    for ln in rest:
        blocks.setdefault(ln.block, []).append(ln)
    out: list[Line] = []
    for row in _visual_rows([min(ls, key=lambda l: (l.y, l.x0)) for ls in blocks.values()]):
        while tables and min(l.y for l in tables[0]) < row[0].y:
            out += tables.pop(0)
        for first in row:
            out += blocks[first.block]
    return out + [l for t in tables for l in t]


TOC_TITLES = {"목차", "약관목차"}
TOC_ENTRY = re.compile(r"^(?:제\d+(?:관|조)|\[|\d+(?:-\d+)?\.|\d+$)")


def _is_toc_continuation(lines: list[Line]) -> bool:
    texts = [l.text.strip() for l in lines]
    if not texts or any(t.endswith("다.") or t.endswith("다") and len(t) > 30 for t in texts):
        return False
    return sum(bool(TOC_ENTRY.match(t)) for t in texts) >= len(texts) * 0.6


def load_sections(pdf) -> list[Section]:
    """PDF 책갈피 → 구역. 주계약은 관·부표 묶음, 특약은 제목에 '특약'이 있는 항목."""
    return list(_load(str(pdf))[1])


def load_lines(pdf) -> list[Line]:
    """본문 줄(읽기 순서). 꼬리글·목차·표지·빈 쪽은 없다."""
    return list(_load(str(pdf))[0])


MAIN_NAME = "주계약"


def _sections(doc) -> list[Section]:
    entries = [(t.strip(), p) for lvl, t, p in doc.get_toc() if lvl >= 2]
    heads: list[tuple[str, str, int]] = []
    for title, page in entries:
        if re.match(r"제\d+관|\[부표", title):
            name, kind = MAIN_NAME, "main"
        elif title.startswith("[별첨"):
            name, kind = title, "appendix"
        elif "특약" in title:
            name, kind = title, "rider"
        else:
            name, kind = title, "guide"
        if not heads or heads[-1][0] != name:
            heads.append((name, kind, page))
    first = heads[0][2] if heads else doc.page_count + 1
    if first > 1:
        heads.insert(0, ("안내문", "guide", 1))
    ends = [h[2] - 1 for h in heads[1:]] + [doc.page_count]
    return [Section(n, k, s, e) for (n, k, s), e in zip(heads, ends)]


@lru_cache(maxsize=2)
def _load(pdf: str) -> tuple[tuple[Line, ...], tuple[Section, ...]]:
    doc = pymupdf.open(Path(pdf))
    sections = _sections(doc)
    names = squash(doc[0].get_text()) + "".join(squash(t) for _, t, _ in doc.get_toc())
    lines: list[Line] = []
    in_toc = False
    for page in doc:
        body = _page_lines(page)
        if not body:
            continue
        marker = next((i for i, l in enumerate(body) if squash(l.text) in TOC_TITLES), None)
        if marker is not None:  # 목차 시작: 앞의 안내문만 남긴다
            in_toc = True
            body = body[:marker]
            if not any(l.text.strip().endswith(("다.", "다. ")) for l in body):
                continue
        elif in_toc and _is_toc_continuation(body):
            continue
        else:
            in_toc = False
        # 표지: 쪽의 모든 글이 상품명·구역 이름뿐
        if len(body) <= 4 and all(squash(l.text).strip("<>[]") in names or
                                  re.sub(r"^[<\[][^>\]]*[>\]]", "", squash(l.text)) in names for l in body):
            continue
        lines += body
    return tuple(lines), tuple(sections)
