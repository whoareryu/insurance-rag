"""실습 1: 같은 쪽을 pymupdf4llm / Docling / MarkItDown 으로 변환해 비교한다.

사용: .venv/bin/python labs/pdf_parser_compare.py
"""
import random
import sys
import tempfile
import time
from pathlib import Path

import pymupdf
import pymupdf4llm

sys.path.insert(0, str(Path(__file__).parent))
from html_utils import esc, html_page, page_image_uri  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "policy.pdf"
OUT = ROOT / "labs" / "pdf_parser_compare.html"
MUST = [38, 78]  # 1-based 쪽 번호
SEED = 42
PARSERS = ["pymupdf4llm", "Docling", "MarkItDown"]


def pick_pages(total: int) -> list[int]:
    rng = random.Random(SEED)
    rest = [p for p in range(1, total + 1) if p not in MUST]
    return sorted(MUST + rng.sample(rest, 8))


def single_page_pdf(doc: pymupdf.Document, page_index: int, path: Path) -> Path:
    one = pymupdf.open()
    one.insert_pdf(doc, from_page=page_index, to_page=page_index)
    one.save(path)
    one.close()
    return path


def make_docling():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False  # OCR 끔
    opts.do_picture_description = False  # VLM 끔
    opts.accelerator_options = AcceleratorOptions(device="cpu", num_threads=4)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def main() -> None:
    from markitdown import MarkItDown

    doc = pymupdf.open(PDF)
    pages = pick_pages(len(doc))
    print("선택 쪽:", pages)
    docling = make_docling()
    mid = MarkItDown()
    tmp = Path(tempfile.mkdtemp(prefix="parsercmp_"))

    # 모델 로딩 시간이 첫 쪽 시간에 섞이지 않게 예열(측정에서 제외).
    t0 = time.perf_counter()
    docling.convert(single_page_pdf(doc, pages[0] - 1, tmp / "warm.pdf"))
    warm = time.perf_counter() - t0
    print(f"Docling 예열(모델 로딩 포함): {warm:.1f}s")

    results: dict[int, dict[str, tuple[str, float]]] = {}
    for p in pages:
        one = single_page_pdf(doc, p - 1, tmp / f"p{p:03d}.pdf")
        res: dict[str, tuple[str, float]] = {}
        t = time.perf_counter()
        md = pymupdf4llm.to_markdown(pymupdf.open(one), use_ocr=False)
        res["pymupdf4llm"] = (md, time.perf_counter() - t)
        t = time.perf_counter()
        md = docling.convert(one).document.export_to_markdown()
        res["Docling"] = (md, time.perf_counter() - t)
        t = time.perf_counter()
        md = mid.convert(str(one)).text_content
        res["MarkItDown"] = (md, time.perf_counter() - t)
        results[p] = res
        print(p, {k: (len(v[0]), round(v[1], 2)) for k, v in res.items()})

    # HTML: 쪽마다 구역 하나, JS로 전환.
    sections = []
    for p in pages:
        cols = [f'<div class="col"><h2>원본 {p}쪽</h2><img alt="{p}쪽 원본" src="{page_image_uri(doc, p - 1)}"></div>']
        for name in PARSERS:
            md, sec = results[p][name]
            cols.append(
                f'<div class="col"><h2>{esc(name)}</h2>'
                f'<div class="meta">{sec:.2f}초 · {len(md):,}자</div><pre>{esc(md)}</pre></div>'
            )
        sections.append(
            f'<section class="pg" data-p="{p}" hidden><div class="cols" style="grid-template-columns:repeat(4,minmax(0,1fr))">'
            + "".join(cols) + "</div></section>"
        )
    rows = "".join(
        f"<tr><td>{esc(n)}</td>"
        f"<td>{sum(results[p][n][1] for p in pages) / len(pages):.2f}</td>"
        f"<td>{sum(len(results[p][n][0]) for p in pages) / len(pages):,.0f}</td></tr>"
        for n in PARSERS
    )
    page_list = ",".join(str(p) for p in pages)
    body = (
        "<h1>PDF 파서 비교 (CPU, OCR·VLM 없음)</h1>"
        f"<div class=\"meta\">선택 쪽(seed {SEED}, 38·78쪽 포함): {esc(page_list)}. "
        f"Docling 모델 로딩 예열 {warm:.1f}초는 아래 시간에서 제외.</div>"
        "<table><tr><th>파서</th><th>쪽당 평균 시간(초)</th><th>쪽당 평균 글자 수</th></tr>" + rows + "</table>"
        '<div class="bar"><button id="prev">이전</button>'
        '<input id="num" type="number" min="1" aria-label="쪽 번호">'
        '<button id="go">이동</button><button id="next">다음</button>'
        '<span class="meta" id="hint"></span></div>'
        + "".join(sections)
    )
    script = (
        f"const PAGES=[{page_list}];let i=0;"
        "const secs=[...document.querySelectorAll('.pg')];"
        "function show(k){i=Math.max(0,Math.min(PAGES.length-1,k));"
        "secs.forEach((s,j)=>s.hidden=j!==i);"
        "document.getElementById('num').value=PAGES[i];"
        "document.getElementById('hint').textContent=(i+1)+' / '+PAGES.length+' (선택된 쪽만 이동 가능)';}"
        "document.getElementById('prev').onclick=()=>show(i-1);"
        "document.getElementById('next').onclick=()=>show(i+1);"
        "document.getElementById('go').onclick=()=>{const v=+document.getElementById('num').value;"
        "const k=PAGES.indexOf(v);if(k>=0)show(k);else alert('선택된 쪽: '+PAGES.join(', '));};"
        "document.getElementById('num').onkeydown=e=>{if(e.key==='Enter')document.getElementById('go').click();};"
        "show(0);"
    )
    OUT.write_text(html_page("PDF 파서 비교", body, script), encoding="utf-8")
    print("저장:", OUT, f"{OUT.stat().st_size / 1e6:.2f}MB")


if __name__ == "__main__":
    main()
