"""검색 실험: 한 번에 하나씩 바꿔 devset tune 점수를 재고 runs.csv에 덧붙인다(낮아진 실험도 남긴다).

사용: .venv/bin/python contest/experiment.py tune      tune 70문항으로 실험 전체(holdout은 읽지 않음)
     .venv/bin/python contest/experiment.py holdout   RetrieverConfig.default()를 holdout에서 딱 한 번 측정

채택 규칙(실험 전에 정함): 질문별 RR 차이의 짝지은 부트스트랩 95% 구간(10,000회, seed 42)이
0보다 클 때만 더 복잡한 구성을 채택한다. 구간에 0이 들어가면 단순한 쪽을 쓴다.
"""
import contextlib
import csv
import io
import json
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from policyrag import index  # noqa: E402
from policyrag.retriever import PolicyRetriever, RetrieverConfig  # noqa: E402
from policyrag.scoring import TOP_K, evaluate  # noqa: E402

DEVSET = ROOT / "contest" / "devset.json"
RUNS = ROOT / "contest" / "runs.csv"
SEED = 42
FIELDS = ["run_id", "time", "split", "n", "change", "base", "mrr5", "hit1", "hit5", "ms_per_q",
          "d_mrr", "ci_lo", "ci_hi", "decision", "config", "ranks",
          # 합성 valid(contest/synth_eval.py). 앞쪽 열은 tune
          "v_n", "v_mrr5", "v_hit1", "v_hit5", "v_d_mrr", "v_ci_lo", "v_ci_hi", "v_ranks"]


def load_split(split: str) -> list[dict]:
    return [q for q in json.loads(DEVSET.read_text(encoding="utf-8")) if q["split"] == split]


def load_dev100() -> list[dict]:
    """tune 70 + holdout 30을 한 세트로(Task 5c 주 평가 세트). 100문항이 아니면 멈춘다."""
    rows = [q for q in json.loads(DEVSET.read_text(encoding="utf-8")) if q["split"] in ("tune", "holdout")]
    if len(rows) != 100:
        raise SystemExit(f"dev100이 100문항이 아닙니다({len(rows)}). 멈춥니다.")
    return rows


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_row(path: Path, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, restval="", lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({**row, "time": datetime.now().isoformat(timespec="seconds")})


def paired_ci(a: list[float], b: list[float], rounds: int = 10_000) -> tuple[float, float, float]:
    """평균(a-b)과 95% 구간. 질문을 짝지어 다시 뽑는다."""
    d = np.asarray(a, float) - np.asarray(b, float)
    pick = np.random.default_rng(SEED).integers(0, len(d), (rounds, len(d)))
    lo, hi = np.percentile(d[pick].mean(axis=1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def adopt(lo: float, hi: float, simpler: bool) -> bool:
    """후보 - 현재 차이의 구간으로 결정. 후보가 더 단순하면 확실히 나쁘지 않은 한 채택."""
    return hi >= 0 if simpler else lo > 0


def measure(search, questions: list[dict]) -> dict:
    """search(질문) -> passage 목록. 모델을 미리 데운 뒤 질문당 시간을 잰다(질문 쪽 캐시 없음)."""
    for warm in ("보험금은 언제 지급되나요?", "계약을 해지하면 어떻게 되나요?", "청약 철회"):
        search(warm)
    found, t0 = {}, time.perf_counter()
    for q in questions:
        found[q["id"]] = search(q["question"])
    ms = (time.perf_counter() - t0) / len(questions) * 1000
    s = evaluate(found, {q["id"]: q["gold"] for q in questions})
    per = [s["per_question"][q["id"]] for q in questions]
    return {"mrr5": s["mrr5"], "hit1": s["hit1"], "hit5": s["hit5"], "ms": ms,
            "rr": [p["rr"] for p in per], "ranks": [p["rank"] or 0 for p in per]}


def config_search(config: RetrieverConfig):
    r = PolicyRetriever(config, use_cache=False)
    return lambda q: [h.chunk.text for h in r.search(q, TOP_K)]


def baseline_search():
    """run01: 공식 Baseline의 DB와 검색 함수를 그대로 쓴다(CPU)."""
    import chromadb
    from sentence_transformers import SentenceTransformer

    from contest import baseline
    db = baseline.OUT_DIR / "chroma_db"
    if not db.exists():
        sys.exit("contest/out/run01/chroma_db가 없습니다. 먼저 contest/baseline.py를 실행하세요.")
    col = chromadb.PersistentClient(str(db)).get_collection("contest")
    model = SentenceTransformer(str(index.local_model(baseline.EMBED_MODEL)), device="cpu", local_files_only=True)

    def search(q):
        with contextlib.redirect_stdout(io.StringIO()):
            return baseline.search_all(col, model, [{"id": "", "question": q}])[0]["contexts"]
    return search


def _row(run_id, split, questions, m, **extra) -> dict:
    return {"run_id": run_id, "split": split, "n": len(questions), "mrr5": f"{m['mrr5']:.4f}",
            "hit1": f"{m['hit1']:.4f}", "hit5": f"{m['hit5']:.4f}", "ms_per_q": f"{m['ms']:.0f}", **extra}


def _cmp(m, base) -> dict:
    return dict(zip(("d_mrr", "ci_lo", "ci_hi"), (f"{v:+.4f}" for v in paired_ci(m["rr"], base["rr"]))))


# ---------- tune ----------
def check_tune_allowed(path: Path) -> None:
    if any(r["split"] == "holdout" for r in read_rows(path)):
        sys.exit("holdout을 이미 측정했습니다. 그 뒤에는 tune 실험을 더하지 않습니다.")


def run_tune(path: Path = RUNS) -> None:
    check_tune_allowed(path)
    qs = load_split("tune")
    seen: dict[str, dict] = {}
    n = 0

    def record(change, search, config="", base="", simpler=False, decided=None):
        nonlocal n
        n += 1
        run_id = f"run{n:02d}"
        m = measure(search, qs)
        seen[run_id] = m
        extra, ok = {}, False
        if base:
            extra = _cmp(m, seen[base])
            _, lo, hi = paired_ci(m["rr"], seen[base]["rr"])
            ok = adopt(lo, hi, simpler)
            sure = lo > 0 or hi < 0
            extra["decision"] = ("채택" if ok else "기각") + ("" if sure else "(구분 안 됨→단순한 쪽)")
        row = _row(run_id, "tune", qs, m, change=change, base=base, config=config,
                   ranks=" ".join(map(str, m["ranks"])), **extra)
        append_row(path, row)
        print(run_id, change, "|", row["mrr5"], row["hit1"], row["hit5"], row["ms_per_q"] + "ms",
              extra.get("d_mrr", ""), extra.get("ci_lo", ""), extra.get("ci_hi", ""), extra.get("decision", ""), flush=True)
        return run_id, ok

    record("공식 Baseline: pymupdf4llm 500/100 + e5-small + Chroma", baseline_search())
    cur = RetrieverConfig(corpus="clause")
    cur_id, _ = record("파싱·조항 청킹(e5-small 벡터)", config_search(cur), cur.to_json(), "run01")

    def trial(change, simpler=False, **fields):
        nonlocal cur, cur_id
        cand = replace(cur, **fields)
        run_id, ok = record(change, config_search(cand), cand.to_json(), cur_id, simpler)
        if ok:
            cur, cur_id = cand, run_id

    trial("청크를 원문 고정 500자(Baseline식 분할)로", simpler=True, corpus="fixed")
    trial("임베딩 bge-m3", embed_model=index.BGE_M3)
    trial("BM25(kiwi)+RRF 하이브리드", hybrid=True)
    trial("리랭커 bge-reranker-v2-m3(후보 20)", rerank=True)
    # 청크 방식은 리랭커와 얽힐 수 있어 같은 변경을 리랭킹 뒤에도 한 번 잰다
    if cur.corpus == "fixed":
        trial("(리랭킹 뒤) 조항 청킹으로", corpus="clause")
    else:
        trial("(리랭킹 뒤) 원문 고정 500자로", simpler=True, corpus="fixed")
    trial("특약 인식(후보 보장+가산)", rider_aware=True)
    trial("거의 같은 passage 중복 제거", dedup=True)
    if cur.rerank:
        trial("리랭킹 후보 50", pool=50)
        trial("리랭킹 후보 100", pool=100)
    trial("청크 길이 400", max_chars=400)
    trial("청크 길이 300", max_chars=300)
    trial("겹침 0", overlap=0)
    trial("겹침 200", overlap=200)
    m = seen[cur_id]
    append_row(path, _row("final", "tune", qs, m, change=f"tune 최종 구성 = {cur_id}", base="run01",
                          config=cur.to_json(), decision="확정", **_cmp(m, seen["run01"])))
    print("final", cur_id, cur.to_json(), _cmp(m, seen["run01"]))


# ---------- holdout ----------
def check_holdout_allowed(path: Path, config: RetrieverConfig) -> None:
    rows = read_rows(path)
    if any(r["split"] == "holdout" for r in rows):
        sys.exit("holdout은 이미 한 번 측정했습니다. 다시 재지 않습니다.")
    final = [r for r in rows if r["run_id"] == "final"]
    if not final:
        sys.exit("tune에서 확정된 구성이 없습니다. 먼저 tune을 실행하세요.")
    if final[-1]["config"] != config.to_json():
        sys.exit("RetrieverConfig.default()가 runs.csv의 확정 구성과 다릅니다.")


def run_holdout() -> None:
    config = RetrieverConfig.default()
    check_holdout_allowed(RUNS, config)
    qs = load_split("holdout")
    m = measure(config_search(config), qs)
    row = _row("holdout", "holdout", qs, m, change="확정 구성 1회 측정", config=config.to_json(), decision="기록만")
    append_row(RUNS, row)  # 화면에 보이기 전에 먼저 기록한다
    print("holdout", row["mrr5"], row["hit1"], row["hit5"], row["ms_per_q"] + "ms")


def main(argv: list[str]) -> int:
    if argv == ["tune"]:
        run_tune()
    elif argv == ["holdout"]:
        run_holdout()
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
