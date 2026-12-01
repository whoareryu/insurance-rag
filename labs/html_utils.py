"""생성 HTML 공통 도구: 외부 CDN 없는 단일 파일, 모든 동적 문자열 escape."""
import base64
import html

import pymupdf

BASE_CSS = """
:root{--bg:#fafaf9;--fg:#1c1917;--mut:#78716c;--bd:#d6d3d1;--card:#fff;--acc:#2563eb;--hl:#fef3c7}
@media (prefers-color-scheme:dark){:root{--bg:#1c1917;--fg:#f5f5f4;--mut:#a8a29e;--bd:#44403c;--card:#292524;--acc:#60a5fa;--hl:#422006}}
*{box-sizing:border-box}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,"Apple SD Gothic Neo","Malgun Gothic",sans-serif}
h1{font-size:20px;margin:0 0 8px}h2{font-size:15px;margin:0 0 6px}
table{border-collapse:collapse;margin:8px 0}th,td{border:1px solid var(--bd);padding:4px 10px;text-align:right}
th:first-child,td:first-child{text-align:left}
.bar{display:flex;gap:8px;align-items:center;margin:8px 0;flex-wrap:wrap}
button,input{font:inherit;padding:4px 10px;border:1px solid var(--bd);border-radius:6px;background:var(--card);color:var(--fg)}
button{cursor:pointer}input{width:80px}
.cols{display:grid;gap:12px;align-items:start}
.col{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:10px;min-width:0}
.col img{max-width:100%;height:auto;border:1px solid var(--bd)}
pre{white-space:pre-wrap;word-break:break-all;margin:0;font:12px/1.5 ui-monospace,Menlo,monospace}
.meta{color:var(--mut);font-size:12px}
.chunk{border:1px solid var(--bd);border-radius:6px;padding:6px;margin:6px 0}
.tag{display:inline-block;background:var(--hl);border-radius:4px;padding:0 6px;margin-right:4px;font-size:11px}
@media (max-width:900px){.cols{grid-template-columns:1fr!important}}
"""


def esc(value) -> str:
    """HTML 텍스트·속성에 안전하게 넣기 위한 escape."""
    return html.escape(str(value), quote=True)


def page_image_uri(doc: pymupdf.Document, page_index: int, zoom: float = 1.3) -> str:
    """쪽을 JPEG로 렌더링해 data URI로 돌려준다(외부 파일 없음)."""
    pix = doc[page_index].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
    data = pix.tobytes("jpg", jpg_quality=70)
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def html_page(title: str, body: str, script: str = "") -> str:
    """단일 파일 HTML 문서. title은 escape, body/script는 호출자가 escape 책임."""
    return (
        "<!doctype html><html lang=\"ko\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{esc(title)}</title><style>{BASE_CSS}</style></head>"
        f"<body>{body}<script>{script}</script></body></html>"
    )
