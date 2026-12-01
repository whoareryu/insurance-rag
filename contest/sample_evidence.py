"""자체 평가셋 만들기. 청킹(policyrag.chunk)과 무관하게 PyMuPDF 원문에서 근거를 뽑는다.

1) sample  근거 100개를 seed 42로 뽑아 contest/evidence.json에 쓴다(항·호·목·문단·표 행 단위, 80~300자).
2) 사람이(구현자가) 근거만 보고 contest/questions.json에 질문을 쓴다.
3) build   두 파일을 합쳐 contest/devset.json을 만든다(동일 문구 gold 확장, seed 42로 tune/holdout 배정).
4) check   개수·유형·베끼기 여부를 검사한다.

사용: .venv/bin/python contest/sample_evidence.py [sample|build|check]
대회 템플릿은 쓰지 않는다.
"""
import json
import random
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

from policyrag.scoring import HIT_THRESHOLD, coverage, normalize  # noqa: E402

PDF = ROOT / "data" / "policy.pdf"
EVIDENCE = ROOT / "contest" / "evidence.json"
QUESTIONS = ROOT / "contest" / "questions.json"
DEVSET = ROOT / "contest" / "devset.json"

SEED = 42
MIN_LEN, MAX_LEN = 80, 300
N_TUNE = 70
TYPES = ("일상", "특약", "숫자", "조건", "분류표")

# 구역 종류별 근거 개수. 특약은 본문 길이에 따라 나눈다.
QUOTA = {"main": 31, "rider": 44, "law": 8, "table": 17}
RIDER_MIN = 3
TABLE_MIN = 1

HEADING = 0x13366D
TITLE_GRAY = 0x4C4C4C
WHITE = 0xFFFFFF
MARKER = re.compile(r"^\s*(?:[①-⑳]|\d{1,2}[.)]\s|[가-하][.)]\s|[-※▪◦]\s?|주\)|\(주\))")
SENTENCE_END = re.compile(r"(?:다|음|함|것|경우|때|사람|자|기간|말함)\s*[.)]?\s*$")


@dataclass
class Unit:
    text: str
    page: int
    page_end: int
    section: str
    kind: str     # main | rider | law | table | guide
    unit: str     # para | row
    heading: str


def read_sections(doc) -> list[tuple[str, str, int, int]]:
    """책갈피에서 (이름, 종류, 시작 쪽, 끝 쪽)."""
    heads: list[tuple[str, str, int]] = []
    for lvl, title, page in doc.get_toc():
        if lvl < 2:
            continue
        if re.match(r"제\d+관|\[부표", title):
            name, kind = "주계약", "main"
        elif title.startswith("[별첨1]"):
            name, kind = title, "law"
        elif title.startswith("[별첨"):
            name, kind = title, "table"
        elif "특약" in title:
            name, kind = title, "rider"
        else:
            name, kind = title, "guide"
        if not heads or heads[-1][0] != name:
            heads.append((name, kind, page))
    ends = [h[2] - 1 for h in heads[1:]] + [doc.page_count]
    return [(n, k, s, e) for (n, k, s), e in zip(heads, ends)]


def clean(text: str) -> str:
    return re.sub(r"[\x01 ]+", " ", text) if "\x01" in text else text


def is_toc_page(texts: list[str]) -> bool:
    return any(re.sub(r"\s", "", t) in ("목차", "약관목차") for t in texts) or (
        sum(bool(re.match(r"제\d+(조|관)|\[부표|\d+\. ", t)) for t in texts) >= 0.6 * len(texts)
        and not any(t.strip().endswith("다.") for t in texts))


def page_units(page, section: str, kind: str) -> tuple[list[dict], list[Unit]]:
    """쪽의 본문 줄(dict)과 표 행 Unit. 표 안의 줄은 본문 줄에서 뺀다."""
    lines = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            text = clean("".join(s["text"] for s in ln["spans"]))
            if not text.strip() or ln["bbox"][1] > 800:
                continue
            span = next(s for s in ln["spans"] if s["text"].strip())
            lines.append({"text": text, "bbox": ln["bbox"], "size": round(span["size"]), "color": span["color"],
                          "page": page.number + 1})
    if not lines or is_toc_page([l["text"].strip() for l in lines]):
        return [], []
    rows: list[Unit] = []
    for table in page.find_tables().tables:
        if table.row_count < 2 or table.col_count < 2:
            continue
        x0, y0, x1, y1 = table.bbox

        def inside(l, box):
            cy = (l["bbox"][1] + l["bbox"][3]) / 2
            return box[0] - 2 <= l["bbox"][0] <= box[2] + 2 and box[1] - 1 <= cy <= box[3] + 1

        merged = ""
        for row in table.rows:
            cells = [c for c in row.cells if c]
            got: list[dict] = []
            for c in cells:
                got += sorted((l for l in lines if inside(l, c) and l not in got),
                              key=lambda l: (round(l["bbox"][1]), l["bbox"][0]))
            if not got or all(l["color"] == WHITE for l in got):
                continue
            text = join_lines(got)
            merged = f"{merged} {text}".strip()
            if len(merged) >= MIN_LEN:  # 짧은 행(병명·코드)은 이어진 행을 합쳐 80자를 채운다
                rows.append(Unit(merged, page.number + 1, page.number + 1, section, kind, "row", ""))
                merged = ""
        lines = [l for l in lines if not (x0 <= l["bbox"][0] <= x1 and y0 <= l["bbox"][1] <= y1)]
    lines.sort(key=lambda l: (round(l["bbox"][1] / 4), l["bbox"][0]))
    return lines, rows


def join_lines(lines: list[dict]) -> str:
    """줄 끝 공백이 있으면 어절 경계, 없으면 글자가 이어진다(다른 칸이면 공백)."""
    out = ""
    for i, l in enumerate(lines):
        if i and not out.endswith(" ") and abs(l["bbox"][0] - lines[i - 1]["bbox"][0]) > 60:
            out += " "
        out += l["text"]
    return re.sub(r" {2,}", " ", out).strip()


def read_units(doc) -> list[Unit]:
    """문서 전체의 항·호·목·문단·표 행 단위(길이 제한 없음)."""
    units: list[Unit] = []
    for section, kind, start, end in read_sections(doc):
        lines: list[dict] = []
        for pno in range(start, end + 1):
            page_lines, rows = page_units(doc[pno - 1], section, kind)
            lines += page_lines
            units += rows
        heading, cur = "", []

        def flush():
            nonlocal cur
            if cur:
                units.append(Unit(join_lines(cur), cur[0]["page"], cur[-1]["page"], section, kind, "para", heading))
            cur = []

        for i, l in enumerate(lines):
            if l["color"] in (HEADING, TITLE_GRAY, WHITE):
                flush()
                if l["color"] != WHITE and not l["text"].strip().startswith("<"):
                    heading = re.sub(r"\s+", " ", l["text"]).strip()
                continue
            cut_word = re.match(r"[가-하][.)]", l["text"]) and cur and not cur[-1]["text"].endswith((" ", ".", ")")) \
                and cur[-1]["bbox"][2] > 530
            if cur and (abs(l["size"] - cur[-1]["size"]) > 1 or (MARKER.match(l["text"]) and not cut_word)):
                flush()
            cur.append(l)
        flush()
    return units


def is_candidate(u: Unit) -> bool:
    if not MIN_LEN <= len(u.text) <= MAX_LEN or u.kind == "guide":
        return False
    if u.unit == "row":
        return True
    # 상자·그림에 끊긴 조각은 빼고, 시작이 표지이거나 문장으로 끝나는 것만
    return bool(MARKER.match(u.text) or u.text.endswith("다.")) and bool(SENTENCE_END.search(u.text))


def proportional(pools: dict[str, list[Unit]], total: int, minimum: int) -> dict[str, int]:
    sizes = {r: len(p) for r, p in pools.items()}
    left = total - minimum * len(pools)
    whole = sum(sizes.values())
    quota = {r: minimum + int(left * sizes[r] / whole) for r in pools}
    for r in sorted(pools, key=lambda r: -(left * sizes[r] / whole % 1))[:total - sum(quota.values())]:
        quota[r] += 1
    return {r: min(q, sizes[r]) for r, q in quota.items()}


def sample() -> list[dict]:
    rng = random.Random(SEED)
    units = [u for u in read_units(pymupdf.open(PDF)) if is_candidate(u)]
    print("후보:", dict(Counter(u.kind for u in units)))
    picked: list[Unit] = []

    def take(pool: list[Unit], n: int) -> list[Unit]:
        """표 행과 본문을 섞되 같은 문구는 한 번만."""
        got: list[Unit] = []
        for u in rng.sample(pool, len(pool)):
            if len(got) == n:
                break
            if all(coverage(u.text, p.text) < HIT_THRESHOLD for p in picked + got):
                got.append(u)
        if len(got) < n:
            raise SystemExit(f"근거 부족: {pool[0].section} {len(got)}/{n}")
        return got

    riders: dict[str, list[Unit]] = {}
    for u in units:
        if u.kind == "rider":
            riders.setdefault(u.section, []).append(u)
    # 공통 문구가 적은 특약부터 뽑아 중복 제거로 부족해지지 않게 한다
    for r, n in sorted(proportional(riders, QUOTA["rider"], RIDER_MIN).items(), key=lambda kv: len(riders[kv[0]])):
        picked += take(riders[r], n)
    for kind in ("main", "law"):
        picked += take([u for u in units if u.kind == kind], QUOTA[kind])
    # 분류표는 표마다 최소 1개, 나머지는 크기에 비례
    tables: dict[str, list[Unit]] = {}
    for u in units:
        if u.kind == "table":
            tables.setdefault(u.section, []).append(u)
    for r, n in sorted(proportional(tables, QUOTA["table"], TABLE_MIN).items(), key=lambda kv: len(tables[kv[0]])):
        picked += take(tables[r], n)
    rider_ix = [i for i, u in enumerate(picked) if u.kind == "rider"]
    named = set(rng.sample(rider_ix, len(rider_ix) // 2))
    order = rng.sample(range(len(picked)), len(picked))
    ids = {ix: f"d{n:03d}" for n, ix in enumerate(order, 1)}
    split = split_by_id(sorted(ids.values()))
    out = [{"id": ids[i], **asdict(u), "name_rider": i in named, "split": split[ids[i]]} for i, u in enumerate(picked)]
    return sorted(out, key=lambda e: e["id"])


def split_by_id(ids: list[str]) -> dict[str, str]:
    """id 목록과 seed만으로 정해지는 tune/holdout 배정."""
    tune = set(random.Random(SEED).sample(sorted(ids), N_TUNE))
    return {i: "tune" if i in tune else "holdout" for i in ids}


LEAD_MARKER = re.compile(r"^\s*(?:(?:주\)|\(주\)|[①-⑳㉑-㉟]|\d{1,2}[.)](?!\d)|[가-하][.)]|[-※▪◦•])\s*)+")
CROSS_REF = re.compile(r"제\s*\d+\s*(조(?:의\s*\d+)?|항|호)")


def canonical(text: str) -> str:
    """같은 문구 비교용: 앞 번호 표지를 떼고, 조·항·호 번호와 계약/특약 차이만 무시한다.

    그 밖의 낱말·숫자가 하나라도 다르면 다른 문구다.
    """
    text = CROSS_REF.sub(lambda m: "제#" + m.group(1)[0], LEAD_MARKER.sub("", text))
    return normalize(text.replace("특약", "계약"))


def same_wording(evidence: str, units: list[Unit]) -> list[str]:
    """문서 다른 곳의 같은 문구(canonical이 같은 것)만. 비슷하기만 한 문구는 넣지 않는다."""
    key = canonical(evidence)
    return list(dict.fromkeys(u.text for u in units if u.text != evidence and canonical(u.text) == key))


def build() -> list[dict]:
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    units = read_units(pymupdf.open(PDF))
    out = []
    for e in evidence:
        q = questions[e["id"]]
        gold = [e["text"]] + ([] if e["name_rider"] else same_wording(e["text"], units))
        out.append({"id": e["id"], "question": q["question"], "gold": gold,
                    "rider": e["section"] if e["name_rider"] else None, "type": q["type"],
                    "page": e["page"], "split": e["split"]})
    return out


def short_name(section: str) -> str:
    """질문에 쓸 특약 이름: 괄호와 모델 코드(A10)를 뺀 것."""
    return re.sub(r"\(.*?\)|A\d+", "", section).strip()


def check(devset: list[dict], evidence: list[dict]) -> list[str]:
    errors = []
    ev = {e["id"]: e for e in evidence}
    if [d["id"] for d in devset] != [f"d{i:03d}" for i in range(1, 101)]:
        errors.append("id가 d001~d100이 아님")
    if Counter(d["split"] for d in devset) != {"tune": N_TUNE, "holdout": 100 - N_TUNE}:
        errors.append("split 개수 오류")
    if split_by_id([d["id"] for d in devset]) != {d["id"]: d["split"] for d in devset}:
        errors.append("split이 seed로 재현되지 않음")
    riders = [e for e in evidence if e["kind"] == "rider"]
    if sum(d["rider"] is not None for d in devset) != len(riders) // 2:
        errors.append("특약 이름 명시 질문이 특약 근거의 절반이 아님")
    if len({d["question"] for d in devset}) != len(devset):
        errors.append("같은 질문이 있음")
    for d in devset:
        e, q = ev[d["id"]], d["question"]
        if d["type"] not in TYPES:
            errors.append(f"{d['id']}: 유형 {d['type']}")
        if d["gold"][0] != e["text"] or (d["rider"] and len(d["gold"]) != 1):
            errors.append(f"{d['id']}: gold 오류")
        if any(canonical(g) != canonical(e["text"]) for g in d["gold"]):
            errors.append(f"{d['id']}: 근거와 다른 문구가 gold에 있음")
        key = re.sub(r"[\s·]", "", short_name(e["section"]))
        named = key in re.sub(r"[\s·]", "", q)
        if e["name_rider"] != named and e["kind"] == "rider":
            errors.append(f"{d['id']}: 특약 이름 표기 불일치")
        if re.search(r"[\[\]【】<>]|제\d+조|별첨|부표", q):
            errors.append(f"{d['id']}: 괄호 메타데이터·조항 번호")
        plain = re.sub(re.escape(short_name(e["section"])).replace(r"\ ", r"\s*"), "", q)
        if not 12 <= len(q) <= 120:
            errors.append(f"{d['id']}: 질문 길이 {len(q)}")
        if coverage(e["text"], plain) >= 0.8 or longest_common(normalize(plain), normalize(e["text"])) >= 14:
            errors.append(f"{d['id']}: 근거 문장과 너무 비슷함 "
                          f"(2-gram {coverage(e['text'], plain):.2f}, 연속 {longest_common(normalize(plain), normalize(e['text']))}자)")
    return errors


def longest_common(a: str, b: str) -> int:
    """가장 긴 공통 부분 문자열 길이."""
    best = 0
    for i in range(len(a)):
        while i + best < len(a) and a[i:i + best + 1] in b:
            best += 1
    return best


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main(cmd: str) -> int:
    if cmd == "sample":
        evidence = sample()
        save(EVIDENCE, evidence)
        print(f"근거 {len(evidence)}개:", dict(Counter(e["section"] for e in evidence)))
        return 0
    if cmd == "build":
        devset = build()
        save(DEVSET, devset)
        print(f"devset {len(devset)}문항, gold 여러 개인 문항 {sum(len(d['gold']) > 1 for d in devset)}개")
    devset = json.loads(DEVSET.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    errors = check(devset, evidence)
    ev = {e["id"]: e["text"] for e in evidence}
    over = sorted(coverage(ev[d["id"]], d["question"]) for d in devset)
    print("유형:", dict(Counter(d["type"] for d in devset)), "· split:", dict(Counter(d["split"] for d in devset)),
          "· 특약 지정:", sum(d["rider"] is not None for d in devset))
    print(f"질문 2-gram이 근거에 들어 있는 비율: 중앙값 {over[len(over) // 2]:.2f}, 최대 {over[-1]:.2f}")
    print("검사 통과" if not errors else "\n".join(errors))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "sample"))
