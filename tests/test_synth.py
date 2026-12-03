"""합성 질문: 분할·검사·비용 상한(모델 호출 없음)."""
import json
from collections import Counter
from pathlib import Path

import pytest

from contest import synth
from contest.sample_evidence import Unit, canonical

ROOT = Path(__file__).resolve().parent.parent
needs_pdf = pytest.mark.skipif(not (ROOT / "data" / "policy.pdf").exists(), reason="data/policy.pdf 없음")
TEXT = "① 회사는 청약을 한 날부터 30일 이내에 계약자가 청약을 철회하면 납입한 보험료를 3영업일 이내에 돌려드립니다."


def unit(text=TEXT, section="주계약", heading="제1조", kind="main"):
    return Unit(text, 1, 1, section, kind, "para", heading)


def q(**kw):
    return {"type": "숫자", "question": "가입 신청을 무르면 낸 돈은 며칠 안에 받을 수 있나요?", "answer": "3영업일 이내", **kw}


def test_good_question_passes():
    assert synth.check_question(q(), unit(), "") is None


@pytest.mark.parametrize("change,named,why", [
    ({"type": "기타"}, "", "유형"),
    ({"type": "특약"}, "", "유형"),
    ({"type": "숫자"}, "가나보장특약", "유형"),
    ({"question": "며칠?"}, "", "길이"),
    ({"question": "제18조에 따르면 돈을 언제 돌려받을 수 있는지 궁금해요"}, "", "조항"),
    ({"type": "특약"}, "가나보장특약", "특약 이름 없음"),
    ({"question": "가나보장특약에서 낸 돈은 며칠 안에 받을 수 있나요?"}, "", "이름 없는"),
    ({"question": "청약을 한 날부터 30일 이내에 계약자가 철회하면 되나요?"}, "", "베낌"),
    ({"answer": "10영업일 이내"}, "", "답이 근거에 없음"),
    ({"answer": ""}, "", "답이 근거에 없음"),
    ({"answer": "청약을 철회하면"}, "", "숫자 답"),
    ({"type": "조건", "question": "무르면 3영업일 이내 입금해 주는 게 맞나요? 정말요?"}, "", "질문에 답"),
])
def test_bad_questions_are_dropped(change, named, why):
    assert why in synth.check_question(q(**change), unit(), named)


def test_named_question_passes_with_spacing_variant():
    ok = q(type="특약", question="가나 보장특약 가입을 무르면 낸 돈은 며칠 안에 받나요?")
    assert synth.check_question(ok, unit(kind="rider"), "가나보장특약") is None


def test_near_identical_clauses_share_a_group():
    us = [unit(), unit(TEXT.replace("회사는", "당사는"), "특약가"), unit("전혀 다른 내용의 글이며 치아 상태를 확인합니다." * 2, heading="제9조")]
    g = synth.clause_groups(us)
    assert g[("주계약", "제1조")] == g[("특약가", "제1조")] != g[("주계약", "제9조")]


@needs_pdf
def test_split_never_shares_clause_or_wording():
    tasks = synth.make_tasks()
    by_clause, by_text = {}, {}
    for t in tasks:
        by_clause.setdefault(synth.clause_of(t.unit), set()).add(t.split)
        by_text.setdefault(canonical(t.unit.text), set()).add(t.split)
    assert all(len(s) == 1 for s in (*by_clause.values(), *by_text.values()))
    n = Counter(t.split for t in tasks)
    assert 0.15 < n["valid"] / sum(n.values()) < 0.35
    assert len({t.key for t in tasks}) == len(tasks)


@needs_pdf
def test_prompt_contains_policy_text_only():
    tasks = synth.make_tasks()[:3]
    body = synth.prompt(tasks)
    assert all(t.unit.text in body for t in tasks)
    for item in json.loads((ROOT / "contest" / "devset.json").read_text(encoding="utf-8")):
        if item["split"] == "tune":
            assert item["question"] not in body and item["question"] not in synth.SYSTEM


@needs_pdf
def test_committed_questions_pass_the_checks():
    rows = synth.read_jsonl(synth.QUESTIONS)
    tasks = {t.key: t for t in synth.make_tasks()}
    assert len(rows) > 500
    for r in rows:
        t = tasks[r["key"]]
        assert r["split"] == t.split and r["gold"][0] == t.unit.text
        assert synth.check_question(r, t.unit, t.named) is None


# ---------- devset 100문항 유출 가드 ----------
def fake_devset(path, last, n=100):
    other = "자동차 사고가 나면 견인 서비스를 무료로 받을 수 있는지 궁금합니다"
    rows = [{"id": f"d{i}", "split": "tune", "question": other, "gold": ["x"]} for i in range(n - 1)]
    path.write_text(json.dumps(rows + [{"id": "d99", "split": "holdout", "question": last, "gold": ["x"]}],
                               ensure_ascii=False), encoding="utf-8")
    return path


@pytest.mark.parametrize("n", [0, 99, 101])
def test_dev_guard_fails_closed_without_all_100_questions(tmp_path, n):
    path = tmp_path / "dev.json"
    if n:
        fake_devset(path, "질문", n)
    with pytest.raises(SystemExit, match="devset"):
        synth.dev_question_grams(path)


@needs_pdf
def test_build_drops_questions_close_to_any_devset_question_including_holdout(tmp_path, monkeypatch, capsys):
    row = synth.read_jsonl(synth.QUESTIONS)[0]
    raw = tmp_path / "raw.jsonl"
    item = {"ref": 1, **{k: row[k] for k in ("key", "type", "question", "answer")}}
    raw.write_text(json.dumps({"keys": [row["key"]], "questions": [item]}, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "q.jsonl"
    monkeypatch.setattr(synth, "RAW", raw)
    monkeypatch.setattr(synth, "RAW_HARD", tmp_path / "none.jsonl")
    monkeypatch.setattr(synth, "QUESTIONS", out)
    monkeypatch.setattr(synth, "DEVSET", fake_devset(tmp_path / "dev.json", row["question"] + "요"))
    synth.build()
    assert synth.read_jsonl(out) == [] and row["question"] not in capsys.readouterr().out
    monkeypatch.setattr(synth, "DEVSET", fake_devset(tmp_path / "dev.json", "전혀 다른 내용의 질문입니다"))
    synth.build()
    assert [r["question"] for r in synth.read_jsonl(out)] == [row["question"].strip()]
