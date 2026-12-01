"""조항 단위 청킹.

줄 → 문단(원자) → 관 안에서 동적 계획법으로 200~500자 청크. 항·조 경계에서 나누는 것을 선호하고
문장 중간이나 표 행 중간은 피한다. text는 PDF 원문만 담고, 구역·관·조 이름은 index_text에만 덧붙인다.
"""
import re
from dataclasses import dataclass

from policyrag.parse import HEADING_COLORS, WHITE, Line, load_lines, load_sections

MIN_CHARS = 200
TITLE_GRAY = 0x4C4C4C  # 부표·별표 제목 글자 색

GWAN_RE = re.compile(r"^제\d+관\s")
CLAUSE_RE = re.compile(r"^제\d+조(?:의\d+)?\s")
TABLE_TITLE_RE = re.compile(r"^(?:부표|표)\s*\d+\s*｜")
NUMBERED_RE = re.compile(r"^\d+(?:-\d+)?\.\s")
HANG_RE = re.compile(r"^\s*[①-⑳㉑-㉟]")
ITEM_RE = re.compile(r"^\s*(?:\d{1,2}(?:-\d+)?[.)]|[가-하][.)]|[（(][가-하\d][)）]|[-·◦○▪※*☞➡•]|주\)|\(주\)|예시?\d*\)|<)\s*")

# 청크 경계 비용(낮을수록 나누기 좋은 자리)
BREAK_COST = {"clause": 0.0, "hang": 0.1, "item": 0.35, "para": 0.3, "row": 0.6, "merged": 1.2, "mid": 1.5}
SHORT_COST = 1.5     # 200자 미만
SPAN_COST = 0.7      # 한 청크에 조가 하나 더 섞일 때마다


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    index_text: str
    page: int
    page_end: int
    rider: str
    gwan: str
    clause: str
    # window를 썼을 때만: 뒤쪽·앞쪽 원문을 먼저 채운 passage
    text_after: str = ""
    text_before: str = ""

    @property
    def body(self) -> str:
        """넓히기 전 조항 청크 본문(머리 줄을 뺀 index_text)."""
        return self.text if self.index_text == self.text else self.index_text.partition("\n")[2]


@dataclass
class Atom:
    """더 나누지 않는 글 조각. brk는 이 조각 '앞'에서 나눌 때의 종류, None이면 나눌 수 없음."""
    text: str
    page: int
    page_end: int
    brk: str | None
    sep: str          # 앞 조각과 이을 때 쓰는 글자
    clause: str
    gwan: str


def split_long(text: str, limit: int) -> list[str]:
    """문장 끝 → 공백 → 글자 순으로 limit 이하로 자른다. 글자는 잃지 않는다."""
    pieces = [p for p in re.split(r"(?<=[다요음함임][.])\s+|(?<=;)\s+", text) if p]
    flat: list[str] = []
    for p in pieces:
        while len(p) > limit:
            cut = p.rfind(" ", limit // 2, limit)
            cut = cut if cut > 0 else limit
            flat.append(p[:cut])
            p = p[cut:].lstrip()
        flat.append(p)
    out: list[str] = []
    for p in flat:
        if out and len(out[-1]) + 1 + len(p) <= limit:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def _is_heading_color(ln: Line) -> bool:
    return ln.color in HEADING_COLORS


def _heading_kind(ln: Line, section_kind: str) -> str | None:
    """gwan | clause | None. 색(제목색)과 번호 형식을 함께 본다."""
    if ln.row is not None or not _is_heading_color(ln):
        return None
    t = ln.text.strip()
    if GWAN_RE.match(t):
        return "gwan"
    if CLAUSE_RE.match(t) or TABLE_TITLE_RE.match(t):
        return "clause"
    if section_kind == "appendix" and (NUMBERED_RE.match(t) or ln.size >= 13.0 and not t.startswith("<")):
        return "clause"
    if section_kind == "guide" and ln.size >= 13.9 and re.search("[가-힣]", t) and not t.startswith(("<", "(제")):
        return "clause"
    return None


def _joins_heading(prev: Line, ln: Line) -> bool:
    """제목이 두 줄로 이어졌는지: 같은 색, 같은 크기(부표 번호 다음의 제목은 크기가 달라도 됨), 바로 아래."""
    return (ln.page == prev.page and ln.color == prev.color and ln.row is None and abs(ln.y - prev.y) < (70 if prev.color == TITLE_GRAY else 32)
            and (abs(ln.size - prev.size) < 0.3 or prev.color == TITLE_GRAY)
            and not CLAUSE_RE.match(ln.text) and not GWAN_RE.match(ln.text) and not NUMBERED_RE.match(ln.text)
            and not ln.text.lstrip().startswith(("<", "[", "별첨")))


def _continues(prev: Line, ln: Line) -> bool:
    """ln이 prev 문단의 다음 줄인지(새 문단이 아닌지)."""
    if prev.row != ln.row or HANG_RE.match(ln.text):
        return False
    # 줄 끝에서 잘린 "…니|다."는 '다.' 목 번호가 아니다
    cut_word = ln.text.startswith("다.") and prev.x1 > 530 and re.search(r"[가-힣]$", prev.text)
    if ITEM_RE.match(ln.text) and not cut_word:
        return False
    if (prev.color == WHITE) != (ln.color == WHITE):
        return False
    if prev.row is not None:
        # 값 칸(지급률·점수·코드)의 짧은 줄은 이어 붙이지 않는다
        if len(ln.text.strip()) <= 4 and len(prev.text.strip()) <= 4:
            return False
        return prev.x0 - 40 < ln.x0 < prev.x1 and 0 < ln.y - prev.y < 30
    # 같은 쪽에서 위로 올라가거나 옆으로 벗어나면 다른 칸·단이다
    if prev.page == ln.page and (ln.y < prev.y - 4 or ln.x0 >= prev.x1 or ln.x1 <= prev.x0):
        return False
    if abs(prev.size - ln.size) > 0.7 or prev.color != ln.color and _is_heading_color(prev):
        return False
    if re.search(r"[다요음함임]\.\s*$|경우\s*$", prev.text) and (prev.x1 < 520 and ln.x0 <= prev.x0 + 2):
        return False
    return prev.x1 > 480


def _join_sep(prev_text: str) -> str:
    """줄 끝에 공백이 있으면 어절 경계, 없으면 단어가 잘린 것."""
    return " " if prev_text.endswith(" ") else ""


def _atoms(lines: list[Line], section_kind: str, max_chars: int) -> list[list[Atom]]:
    """관별 원자 묶음. 관이 바뀌면 청크를 잇지 않는다."""
    groups: list[tuple[str, list[Atom]]] = [("", [])]
    clause = ""
    prev: Line | None = None
    prev_heading = False
    i = 0
    while i < len(lines):
        ln = lines[i]
        kind = _heading_kind(ln, section_kind)
        if kind:
            title = ln.text.strip()
            last = ln
            j = i + 1
            while j < len(lines) and _joins_heading(last, lines[j]):
                title += (_join_sep(last.text) if last.color != TITLE_GRAY else " ") + lines[j].text.strip()
                last = lines[j]
                j += 1
            title = re.sub(r"\s+", " ", title)
            if kind == "gwan":
                groups.append((title, []))
                clause, prev_heading = "", False
            else:
                clause = title
                # 주계약·특약의 부표는 앞 관에 속하지 않는다
                if TABLE_TITLE_RE.match(title) and groups[-1][0]:
                    groups.append(("", []))
                    prev_heading = False
            groups[-1][1].append(Atom(title, ln.page, last.page, None if prev_heading else "clause",
                                      "\n", clause, groups[-1][0]))
            prev, prev_heading, i = None, True, j
            continue
        para = [ln]
        j = i + 1
        while j < len(lines) and not _heading_kind(lines[j], section_kind) and _continues(lines[j - 1], lines[j]):
            para.append(lines[j])
            j += 1
        # 줄 끝 공백(어절 경계)은 한 칸으로 남기고 이어 붙인다
        text = "".join(p.text.strip() + (" " if p.text.endswith(" ") else "") for p in para).strip()
        if prev_heading:
            brk = None                       # 제목은 본문과 떨어지지 않는다
        elif ln.row is not None and prev is not None and prev.row is not None and prev.row[:2] == ln.row[:2]:
            if prev.row == ln.row:
                brk = "mid"
            elif prev.row[2] == ln.row[2]:
                brk = "merged"
            else:
                brk = "row"
        elif HANG_RE.match(text):
            brk = "hang"
        elif ITEM_RE.match(text):
            brk = "item"
        else:
            brk = "para"
        if prev is not None and prev.color == WHITE and prev.row is None:
            brk = None                       # 상자 머리글은 내용과 붙인다
        sep = "\n"                           # 칸·문단마다 줄을 바꿔 서로 붙지 않게 한다
        for k, piece in enumerate(split_long(text, max_chars)):
            groups[-1][1].append(Atom(piece, para[0].page, para[-1].page, brk if k == 0 else "mid",
                                      sep if k == 0 else " ", clause, groups[-1][0]))
        prev, prev_heading, i = para[-1], False, j
    return _merge_small([a for _, a in groups if a])


def _merge_small(groups: list[list[Atom]]) -> list[list[Atom]]:
    """200자 미만 묶음(구역 첫 제목, 한 줄짜리 조)은 이웃 묶음에 붙인다."""
    out: list[list[Atom]] = []
    for g in groups:
        if out and (_length(g) < MIN_CHARS or _length(out[-1]) < MIN_CHARS):
            out[-1] = out[-1] + g
        else:
            out.append(g)
    return out


def _length(atoms: list[Atom]) -> int:
    return len(_text(atoms))


def _text(atoms: list[Atom]) -> str:
    return "".join((a.sep if i else "") + a.text for i, a in enumerate(atoms))


def _segment(atoms: list[Atom], max_chars: int) -> list[tuple[int, int]]:
    """원자 열을 [i, j) 구간으로 나누는 최소 비용 분할."""
    n = len(atoms)
    inf = float("inf")
    best = [inf] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for i in range(n):
        if best[i] == inf:
            continue
        length = 0
        for j in range(i + 1, n + 1):
            a = atoms[j - 1]
            length += len(a.text) + (len(a.sep) if j - 1 > i else 0)
            if length > max_chars:
                break
            # None 경계는 다른 길이 없을 때만(제목+긴 첫 문단이 max_chars를 넘는 경우)
            cut = 0.0 if j == n else (5.0 if atoms[j].brk is None else BREAK_COST[atoms[j].brk])
            spans = sum(1 for k in range(i + 1, j) if atoms[k].brk == "clause")
            cost = best[i] + cut + (1 - length / max_chars) ** 2 + SPAN_COST * spans
            if length < MIN_CHARS:
                cost += SHORT_COST * (1 - length / MIN_CHARS) + 0.5
            if cost < best[j]:
                best[j], back[j] = cost, i
    out = []
    j = n
    while j > 0:
        out.append((back[j], j))
        j = back[j]
    return out[::-1]


def _overlap_start(atoms: list[Atom], i: int, j: int, max_chars: int, overlap: int) -> tuple[int, str]:
    """항 중간에서 시작하는 청크 앞에 붙일 겹침: (시작 원자, 잘라 쓸 앞 문장)."""
    if i == 0 or atoms[i].brk in ("clause", "hang"):
        return i, ""
    room = min(overlap, max_chars - _length(atoms[i:j]) - 1)
    best = k = i
    while k > 0 and atoms[k].brk not in ("clause", "hang", None) and _length(atoms[k - 1:i]) <= room:
        k -= 1
        if atoms[k].brk not in ("mid", None):  # 표 행·문장 조각에서 시작하지 않는다
            best = k
    if best < i or atoms[i - 1].brk in ("mid", "row", "merged", None):
        return best, ""
    tail = re.split(r"(?<=[다요음함임][.])\s+", atoms[i - 1].text)[-1]
    return i, tail if len(tail) <= room and len(tail) < len(atoms[i - 1].text) else ""


def _widen(atoms: list[Atom], k: int, j: int, limit: int, order: str = "ab") -> tuple[int, int]:
    """[k, j) 구간을 limit자까지 넓힌다(같은 관 안, 원문 그대로).

    order: ab=뒤·앞 번갈아, a=뒤를 다 채운 다음 앞, b=앞을 다 채운 다음 뒤.
    """
    def after():
        nonlocal j
        ok = j < len(atoms) and _length(atoms[k:j + 1]) <= limit
        j += ok
        return ok

    def before():
        nonlocal k
        ok = k > 0 and _length(atoms[k - 1:j]) <= limit
        k -= ok
        return ok

    if order == "ab":
        while after() | before():
            pass
    else:
        for step in ((after, before) if order == "a" else (before, after)):
            while step():
                pass
    return k, j


def build_chunks(pdf, max_chars: int = 500, overlap: int = 100, window: int = 0) -> list[Chunk]:
    """window를 주면 text만 앞뒤 원문으로 window자까지 넓힌다(index_text는 그대로 조항 청크)."""
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap은 0 이상 max_chars 미만이어야 합니다")
    lines = load_lines(pdf)
    chunks: list[Chunk] = []
    for sec in load_sections(pdf):
        body = [l for l in lines if sec.start <= l.page <= sec.end]
        for atoms in _atoms(body, sec.kind, max_chars):
            for i, j in _segment(atoms, max_chars):
                k, tail = _overlap_start(atoms, i, j, max_chars, overlap)
                text = (tail + atoms[i].sep if tail else "") + _text(atoms[k:j])
                page = atoms[i - 1].page_end if tail else atoms[k].page
                names = list(dict.fromkeys(a.clause for a in atoms[i:j] if a.clause))
                clause = " / ".join(names)
                gwan = " / ".join(dict.fromkeys(a.gwan for a in atoms[i:j] if a.gwan))
                head = " ".join(x for x in (sec.name, gwan, clause) if x)
                index_text, end, sides = f"{head}\n{text}", j, ("", "")
                if window:
                    core = i if tail else k      # 앞 문장 조각 대신 앞 원자를 통째로 쓴다
                    a, end = _widen(atoms, core, j, window)
                    text, page = _text(atoms[a:end]), atoms[a].page
                    sides = tuple(_text(atoms[slice(*_widen(atoms, core, j, window, o))]) for o in "ab")
                chunks.append(Chunk(f"k{len(chunks):04d}", text, index_text, page,
                                    atoms[end - 1].page_end, sec.name, gwan, clause, *sides))
    return chunks
