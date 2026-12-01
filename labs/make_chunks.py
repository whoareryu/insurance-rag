"""실습 2: 36~45쪽을 Docling으로 변환하고 청킹 3종을 비교한 뒤 chunks.jsonl을 만든다.

사용: .venv/bin/python labs/make_chunks.py   (labs/md/가 있으면 변환을 건너뜀; 다시 변환하려면 삭제)
"""
import bisect
import json
import sys
import tempfile
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).parent))
from chunking import CLAUSE_RE, clean_markdown, clause_sections, fixed_chunks, recursive_chunks  # noqa: E402
from html_utils import esc, html_page, page_image_uri  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "policy.pdf"
MD_DIR = ROOT / "labs" / "md"
FIRST, LAST = 36, 45
COMPARE_PAGE = 38
SIZE, OVERLAP = 200, 40


def convert_pages(doc: pymupdf.Document) -> dict[int, str]:
    """쪽마다 Docling(CPU, OCR·VLM 끔) 변환 -> labs/md/pNNN.md."""
    MD_DIR.mkdir(exist_ok=True)
    pages = range(FIRST, LAST + 1)
    if all((MD_DIR / f"p{p:03d}.md").exists() for p in pages):
        print("labs/md 재사용(다시 변환하려면 삭제)")
    else:
        from pdf_parser_compare import make_docling, single_page_pdf

        conv = make_docling()
        tmp = Path(tempfile.mkdtemp(prefix="mkchunks_"))
        for p in pages:
            one = single_page_pdf(doc, p - 1, tmp / f"p{p:03d}.pdf")
            md = clean_markdown(conv.convert(one).document.export_to_markdown())
            (MD_DIR / f"p{p:03d}.md").write_text(md, encoding="utf-8")
            print(f"p{p:03d}: {len(md)}자")
    out = {}
    for p in pages:  # 이전 실행의 md도 같은 규칙으로 정리(멱등)해 md와 청크가 항상 일치
        path = MD_DIR / f"p{p:03d}.md"
        out[p] = clean_markdown(path.read_text(encoding="utf-8"))
        path.write_text(out[p], encoding="utf-8")
    return out


def section_for_page(toc: list, page: int) -> str:
    """get_toc 기준, 시작 쪽이 page 이하인 마지막 항목의 제목."""
    best = ""
    for _lvl, title, start in toc:
        if start <= page:
            best = title
    return best


class PageText:
    """쪽별 Markdown을 이어 붙이고, 위치(offset) -> 쪽 번호를 찾는다."""

    SEP = "\n\n"

    def __init__(self, pages: dict[int, str]):
        self.starts: list[int] = []
        self.numbers: list[int] = []
        parts, pos = [], 0
        for p, md in pages.items():
            self.starts.append(pos)
            self.numbers.append(p)
            parts.append(md)
            pos += len(md) + len(self.SEP)
        self.text = self.SEP.join(parts)

    def page_at(self, offset: int) -> int:
        return self.numbers[max(0, bisect.bisect_right(self.starts, offset) - 1)]


def clause_at(text: str, offset: int) -> str | None:
    """offset 이전(포함)에 마지막으로 나온 조 제목. 쪽을 넘어 이어지면 유지된다."""
    last = None
    for m in CLAUSE_RE.finditer(text):
        if m.start() > offset:
            break
        last = m.group(1)
    return last


def locate(text: str, pieces: list[str], overlap: int = 0) -> list[int]:
    """각 조각이 text에서 시작하는 위치. 다음 조각의 시작은 (이전 끝 - overlap)과
    (이전 시작+1) 중 큰 값 이상이므로 거기서부터 찾는다(splitter의 strip은 하한을 느슨하게만 하므로 안전).
    중복 문장이 앞쪽 오버랩 안에서 잘못 매칭되는 것을 막고, 못 찾으면 ValueError."""
    offsets, cur = [], 0
    for piece in pieces:
        pos = text.find(piece, cur)
        if pos < 0:
            raise ValueError(f"조각을 원문에서 찾지 못함: {piece[:30]!r}")
        offsets.append(pos)
        cur = max(pos + 1, pos + len(piece) - overlap)
    return offsets


def annotate(pt: PageText, toc: list, pieces: list[str], offsets: list[int]) -> list[dict]:
    rows = []
    for piece, off in zip(pieces, offsets):
        page = pt.page_at(off)
        rows.append({
            "text": piece,
            "page": page,
            "section": section_for_page(toc, page),
            "clause": clause_at(pt.text, off),
            "length": len(piece),
        })
    return rows


def three_ways(pt: PageText, toc: list, page_text: str, base: int) -> dict[str, list[dict]]:
    """p038 한 쪽에 대한 고정/재귀/조항 청킹. base는 이 쪽 시작 offset."""
    full = pt.text
    out = {}
    fx = fixed_chunks(page_text, SIZE, OVERLAP)
    step = SIZE - OVERLAP
    out["고정 길이(200/40)"] = annotate(pt, toc, fx, [base + i * step for i in range(len(fx))])
    rc = recursive_chunks(page_text, SIZE, OVERLAP)
    out["재귀 분할(200/40)"] = annotate(pt, toc, rc, [base + o for o in locate(page_text, rc, OVERLAP)])
    cl_pieces, cl_offsets, pos = [], [], 0
    for _name, sec in clause_sections(page_text):
        subs = recursive_chunks(sec, SIZE, OVERLAP)
        cl_pieces += subs
        cl_offsets += [base + pos + o for o in locate(sec, subs, OVERLAP)]
        pos += len(sec)
    out["조항 단위 → 조 안 200/40"] = annotate(pt, toc, cl_pieces, cl_offsets)
    assert full[base:base + len(page_text)] == page_text
    return out


def build_all(pt: PageText, toc: list) -> list[dict]:
    """36~45쪽 전체: 조 단위 -> 조 안 recursive 200/40. 쪽·조항은 조각 시작 위치 기준."""
    rows, pos = [], 0
    for name, sec in clause_sections(pt.text):
        pieces = recursive_chunks(sec, SIZE, OVERLAP)
        offsets = [pos + o for o in locate(sec, pieces, OVERLAP)]
        for r in annotate(pt, toc, pieces, offsets):
            # 조 단위로 잘랐으므로 조각이 속한 조를 그대로 쓴다. 조 앞 텍스트(None)는 이전 쪽에서 이어진 조.
            r["clause"] = name if name else r["clause"]
            rows.append(r)
        pos += len(sec)
    for i, r in enumerate(rows, 1):
        r["chunk_id"] = f"c{i:04d}"
    return [{k: r[k] for k in ("chunk_id", "text", "page", "section", "clause")} for r in rows]


def render_compare(doc, ways: dict[str, list[dict]], page_md: str) -> str:
    rows = "".join(
        f"<tr><td>{esc(n)}</td><td>{len(c)}</td><td>{sum(x['length'] for x in c) / len(c):.1f}</td></tr>"
        for n, c in ways.items()
    )
    cols = [
        f'<div class="col"><h2>원문 {COMPARE_PAGE}쪽 (Docling Markdown)</h2>'
        f'<img alt="{COMPARE_PAGE}쪽 원본" src="{page_image_uri(doc, COMPARE_PAGE - 1)}">'
        f"<pre>{esc(page_md)}</pre></div>"
    ]
    for name, chunks in ways.items():
        items = "".join(
            f'<div class="chunk"><span class="tag">{i}</span>'
            f'<span class="tag">page {esc(c["page"])}</span>'
            f'<span class="tag">clause {esc(c["clause"])}</span>'
            f'<span class="tag">length {esc(c["length"])}</span>'
            f'<div class="meta">section: {esc(c["section"])}</div><pre>{esc(c["text"])}</pre></div>'
            for i, c in enumerate(chunks, 1)
        )
        cols.append(f'<div class="col"><h2>{esc(name)}</h2>{items}</div>')
    body = (
        f"<h1>청킹 비교: {COMPARE_PAGE}쪽</h1>"
        "<table><tr><th>방식</th><th>청크 수</th><th>평균 길이(자)</th></tr>" + rows + "</table>"
        '<div class="cols" style="grid-template-columns:repeat(4,minmax(0,1fr))">' + "".join(cols) + "</div>"
    )
    return html_page("청킹 비교", body)


def main() -> None:
    doc = pymupdf.open(PDF)
    toc = doc.get_toc()
    pages = convert_pages(doc)
    pt = PageText(pages)
    base = pt.starts[pt.numbers.index(COMPARE_PAGE)]
    ways = three_ways(pt, toc, pages[COMPARE_PAGE], base)
    for n, c in ways.items():
        print(f"{n}: {len(c)}개, 평균 {sum(x['length'] for x in c) / len(c):.1f}자")
    out = ROOT / "labs" / "chunk_compare.html"
    out.write_text(render_compare(doc, ways, pages[COMPARE_PAGE]), encoding="utf-8")
    print("저장:", out, f"{out.stat().st_size / 1e6:.2f}MB")

    rows = build_all(pt, toc)
    jl = ROOT / "labs" / "chunks.jsonl"
    with jl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lens = [len(r["text"]) for r in rows]
    print(f"chunks.jsonl: {len(rows)}개, 평균 {sum(lens) / len(lens):.1f}자, 최대 {max(lens)}자 -> {jl}")


if __name__ == "__main__":
    main()
