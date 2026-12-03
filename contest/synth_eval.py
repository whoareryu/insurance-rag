"""구성 하나를 합성 valid와 devset tune에서 함께 재고 runs.csv에 한 줄 남긴다(holdout은 다루지 않음).

사용: .venv/bin/python contest/synth_eval.py run16 --base run06 --change "설명" hybrid=true pool=50 ...
     base 행의 구성에서 적은 값만 바꾼다. 차이와 95% 구간은 base 행의 순위와 짝지어 계산한다(10,000회, seed 42).
     --final 을 주면 점수 캐시 없이 다시 재고 run_id 'final'로 기록한다(확정 구성).

채택 규칙(실험 전에 정함): valid 구간 하한 > 0 이고 tune 구간 상한 >= 0(유의하게 나빠지지 않음)일 때만 채택한다.
더 단순해지는 변경(--simpler)은 valid·tune 구간 상한 >= 0이면 채택한다. tune·valid는 선택에 쓰므로 최종 성능 추정값이 아니다.
Task 5c(--dev100): devset 100문항(tune+holdout)을 한 세트로 재고 합성 valid-unseen과 함께 기록한다(split 'dev100').
base도 dev100 행이어야 한다. holdout을 다시 쓰는 것은 사용자 결정이며, 그래서 holdout 가드('확정 후 1회')는 이 모드에서
의미를 잃는다(contest/RUNS.md). 채택: dev100 구간 하한 > 0 이고 valid 구간 상한 >= 0(유의하게 나빠지지 않음).
dev100은 선택에 쓰므로 낙관적 값이다.
주의: 이 규칙을 그대로 적용하면 run41·run42(더 단순)가 통과해 run42가 뽑힌다. 최종 run32는 holdout 측정 전에
사람이 정한 것(수동 덮어쓰기)이며 이 규칙에서 나온 결과가 아니다. 자세한 것은 contest/RUNS.md.
"""
import argparse
import json
import sys
from dataclasses import fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from contest import synth  # noqa: E402
from contest.experiment import (FIELDS, RUNS, append_row, check_tune_allowed, load_dev100, load_split,  # noqa: E402
                                measure, paired_ci, read_rows)
from policyrag.retriever import PolicyRetriever, RetrieverConfig  # noqa: E402
from policyrag.scoring import TOP_K  # noqa: E402


def rr(ranks: str) -> list[float]:
    """'1 0 3' → 역순위(0은 5위 밖)."""
    return [1 / int(r) if int(r) else 0.0 for r in ranks.split()]


def parse_overrides(items: list[str]) -> dict:
    kinds = {f.name for f in fields(RetrieverConfig)}
    out = {}
    for item in items:
        name, _, value = item.partition("=")
        if name not in kinds:
            raise SystemExit(f"모르는 설정: {name}")
        if name == "rerankers":
            out[name] = tuple(value.split(","))
        else:
            try:
                out[name] = json.loads(value)
            except ValueError:
                out[name] = value
    return out


def decide(tune: tuple, valid: tuple, simpler: bool) -> str:
    """(차이, 하한, 상한) 둘로 채택 여부를 정한다."""
    if simpler:
        ok = tune[2] >= 0 and valid[2] >= 0
    else:
        ok = valid[1] > 0 and tune[2] >= 0
    return "채택 조건 충족" if ok else "기각"


def decide_dev100(dev: tuple, valid: tuple) -> str:
    """dev100 구간 하한 > 0 이고 valid 구간 상한 >= 0."""
    return "채택 조건 충족" if dev[1] > 0 and valid[2] >= 0 else "기각"


def migrate(path: Path) -> None:
    """옛 머리글(valid 열 없음)이면 열을 더해 다시 쓴다. 값은 그대로다."""
    import csv
    rows = read_rows(path)
    if not rows or list(rows[0]) == FIELDS:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS, restval="", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(run_id: str, base_id: str | None, change: str, overrides: dict, simpler: bool, final: bool,
        dev100: bool = False) -> dict:
    if not dev100:
        check_tune_allowed(RUNS)
    migrate(RUNS)
    rows = {r["run_id"]: r for r in read_rows(RUNS)}
    if run_id in rows and not final:
        raise SystemExit(f"이미 있는 run_id: {run_id}")
    base = rows[base_id] if base_id else None
    if dev100 and base and base["split"] != "dev100":
        raise SystemExit(f"base {base_id}는 dev100 행이 아니라 짝지을 수 없습니다.")
    config = replace(RetrieverConfig.from_json(base["config"]) if base else RetrieverConfig(), **overrides)
    r = PolicyRetriever(config, use_cache=not final)
    search = lambda q: [h.chunk.text for h in r.search(q, TOP_K)]  # noqa: E731
    tune_q, valid_q = (load_dev100() if dev100 else load_split("tune")), synth.load("valid")
    t, v = measure(search, tune_q), measure(search, valid_q)
    row = {"run_id": run_id, "split": "dev100" if dev100 else "tune", "n": len(tune_q), "change": change, "base": base_id or "",
           "mrr5": f"{t['mrr5']:.4f}", "hit1": f"{t['hit1']:.4f}", "hit5": f"{t['hit5']:.4f}",
           "ms_per_q": f"{(t['ms'] * len(tune_q) + v['ms'] * len(valid_q)) / (len(tune_q) + len(valid_q)):.0f}" if final else "",
           "config": config.to_json(), "ranks": " ".join(map(str, t["ranks"])),
           "v_n": len(valid_q), "v_mrr5": f"{v['mrr5']:.4f}", "v_hit1": f"{v['hit1']:.4f}", "v_hit5": f"{v['hit5']:.4f}",
           "v_ranks": " ".join(map(str, v["ranks"]))}
    if base:
        dt = paired_ci(t["rr"], rr(base["ranks"]))
        row.update(zip(("d_mrr", "ci_lo", "ci_hi"), (f"{x:+.4f}" for x in dt)))
        if base.get("v_ranks"):
            dv = paired_ci(v["rr"], rr(base["v_ranks"]))
            row.update(zip(("v_d_mrr", "v_ci_lo", "v_ci_hi"), (f"{x:+.4f}" for x in dv)))
            row["decision"] = "확정" if final else decide_dev100(dt, dv) if dev100 else decide(dt, dv, simpler)
    append_row(RUNS, row)
    print(run_id, change, "| tune", *(row.get(k, "") for k in ("mrr5", "hit1", "hit5", "d_mrr", "ci_lo", "ci_hi")),
          "| valid", *(row.get(k, "") for k in ("v_mrr5", "v_hit1", "v_hit5", "v_d_mrr", "v_ci_lo", "v_ci_hi")),
          "|", row.get("decision", ""), row["ms_per_q"], flush=True)
    return row


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument("overrides", nargs="*")
    p.add_argument("--base")
    p.add_argument("--change", required=True)
    p.add_argument("--simpler", action="store_true")
    p.add_argument("--final", action="store_true")
    p.add_argument("--dev100", action="store_true", help="tune+holdout 100문항을 한 세트로(Task 5c)")
    a = p.parse_intermixed_args(argv)
    if a.final and not a.run_id.startswith("final"):
        p.error("--final은 'final'로 시작하는 run_id에만 씁니다")
    run(a.run_id, a.base, a.change, parse_overrides(a.overrides), a.simpler, a.final, a.dev100)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
