"""재학습: 채굴·표본·손실·섞기·실험 판정(모델 없이)."""
import json

import pytest
import torch

from contest import synth_eval, train
from contest.sample_evidence import Unit
from policyrag import index
from policyrag.chunk import Chunk, _widen, Atom
from policyrag.retriever import RetrieverConfig

GOLD = "회사는 청약을 한 날부터 30일 이내에 계약자가 청약을 철회하면 납입한 보험료를 3영업일 이내에 돌려드립니다."


def make(i, text, rider="주계약"):
    return Chunk(f"k{i}", text, text, 1, 1, rider, "", "")


class NoExclusion:
    def text(self, t): return False
    def chunk(self, c): return False


def test_negatives_exclude_hits_partial_and_near_identical():
    pos = make(0, GOLD + " 다만, 예외가 있습니다.")
    other = make(1, GOLD, "특약가")                       # 다른 구역의 같은 문구: 정답이지 오답이 아니다
    partial = make(2, GOLD[:40])                          # 근거 일부(0.5 이상 담음)
    bad = make(3, "치아 상태를 확인하는 서류를 제출해야 합니다. 병원에서 발급합니다.")
    part2 = make(4, "계약자가 해지하면 해약환급금을 지급합니다.")
    g = train.split_candidates([GOLD], "주계약", [bad, partial, other, part2], [pos, other, partial, bad, part2], NoExclusion())
    assert g["pos"] == ["k0"] and g["neg"] == ["k3", "k4"]
    assert train.split_candidates(["전혀 없는 근거 문장입니다 abcdef"], "주계약", [bad], [bad], NoExclusion()) is None


def test_positive_is_the_chunk_whose_body_holds_the_evidence():
    core = Chunk("a", GOLD + "\n뒤 이웃 문장입니다.", "머리\n" + GOLD, 1, 1, "주계약", "", "")
    side = Chunk("b", GOLD + "\n뒤 이웃 문장입니다.", "머리\n뒤 이웃 문장입니다.", 1, 1, "주계약", "", "")
    far = make(3, "치아 상태를 확인하는 서류를 병원에서 발급합니다.")
    g = train.split_candidates([GOLD], "주계약", [side, far], [core, side, far], NoExclusion())
    assert g == {"pos": ["a"], "neg": ["k3"]}


def test_positive_falls_back_to_other_section():
    other = make(1, GOLD, "특약가")
    far = make(2, "무관한 글입니다")
    assert train.split_candidates([GOLD], "주계약", [far], [other, far], NoExclusion())["pos"] == ["k1"]


# ---------- devset 정답 제외(가짜 자료) ----------
def unit(text, section="주계약", heading="제1조"):
    return Unit(text, 1, 1, section, "main", "para", heading)


FAR = "치아 상태를 확인하는 서류를 병원에서 발급받아 제출해야 하며 발급 비용은 회사가 부담합니다."
NEAR = "보험료 납입이 늦어지면 회사는 납입을 최고하고 기한이 지나면 계약을 해지할 수 있습니다."


def exclusion(golds):
    return train.Exclusion(golds, [unit(GOLD), unit(NEAR), unit(GOLD.replace("회사는", "당사는"), "특약가", "제7조"),
                                   unit(FAR, "주계약", "제9조")])


def test_exclusion_covers_the_whole_clause_and_identical_wording_groups():
    e = exclusion([GOLD])
    assert e.clause(("주계약", "제1조")) and e.clause(("특약가", "제7조"))   # 같은 문구를 나누는 특약 조항까지
    assert not e.clause(("주계약", "제9조")) and e.clause(("모르는 구역", "제1조"))
    assert e.text(GOLD[:40]) and e.text(NEAR) and not e.text(FAR)         # NEAR는 같은 조의 다른 항


def test_excluded_text_is_never_a_question_positive_or_negative():
    e, far, near, other = exclusion([GOLD]), make(1, FAR), make(2, NEAR), make(3, "부담하는 이자는 공시이율로 계산하여 매월 말일에 알려 드립니다.")
    assert train.split_candidates([GOLD], "주계약", [far], [make(0, GOLD), far], e) is None
    g = train.split_candidates([FAR], "주계약", [near, make(0, GOLD), other], [far, near, other, make(0, GOLD)], e)
    assert g == {"pos": ["k1"], "neg": ["k3"]}
    window = Chunk("w", FAR + "\n" + GOLD, "머리\n" + FAR, 1, 1, "주계약", "", "")   # 창에 devset 정답이 들어옴
    assert train.split_candidates([FAR], "주계약", [other], [window, other], e) is None
    assert train.split_candidates([FAR], "주계약", [near], [far, near], e) is None    # 남는 오답이 없음


def devset(tmp_path, rows):
    path = tmp_path / "devset.json"
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.mark.parametrize("rows", [None, "broken", [], [{"gold": [GOLD]}] * 99, [{"gold": []}] * 100, [{"x": 1}] * 100,
                                  [{"gold": [" "]}] * 100])
def test_exclusion_fails_closed(tmp_path, monkeypatch, rows):
    path = tmp_path / "devset.json"
    if rows == "broken":
        path.write_text("{", encoding="utf-8")
    elif rows is not None:
        devset(tmp_path, rows)
    monkeypatch.setattr(train, "DEVSET", path)
    with pytest.raises(SystemExit, match="학습을 멈춥"):
        train.mine()
    groups = tmp_path / "groups.json"
    groups.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(train, "GROUPS", groups)
    with pytest.raises(SystemExit, match="학습을 멈춥"):
        train.load_groups([])


def test_exclusion_fails_closed_when_a_gold_is_not_found_and_hides_content(tmp_path):
    with pytest.raises(SystemExit) as err:
        train.load_exclusion(devset(tmp_path, [{"gold": ["문서에 없는 비밀 정답 문장 xyz"]}] * 100), [unit(FAR)])
    assert "비밀" not in str(err.value)
    e = train.load_exclusion(devset(tmp_path, [{"gold": [GOLD], "split": s} for s in ["tune"] * 70 + ["holdout"] * 30]),
                             [unit(GOLD), unit(FAR, heading="제9조")])
    assert e.clause(("주계약", "제1조")) and GOLD[:10] not in repr(e)


def test_training_stops_when_groups_contain_excluded_text(tmp_path, monkeypatch):
    chunks = [make(1, FAR), make(2, NEAR)]
    groups = tmp_path / "g.json"
    monkeypatch.setattr(train, "GROUPS", groups)
    monkeypatch.setattr(train, "load_exclusion", lambda: exclusion([GOLD]))
    monkeypatch.setattr(train.synth, "load", lambda s: [{"id": "s1", "section": "주계약", "heading": "제9조"}])
    groups.write_text(json.dumps([{"id": "s1", "question": "q", "pos": ["k1"], "neg": ["k2"]}]), encoding="utf-8")
    with pytest.raises(SystemExit, match="제외해야 할"):
        train.load_groups(chunks)
    monkeypatch.setattr(train, "load_exclusion", lambda: exclusion([FAR]))
    with pytest.raises(SystemExit, match="제외해야 할"):       # 질문의 조항이 제외 대상
        train.load_groups(chunks)


def test_epoch_items_are_seeded_and_put_the_positive_first():
    groups = [{"question": f"q{n}", "pos": ["p"], "neg": [f"n{i}" for i in range(4)]} for n in range(6)]
    a, b = train.epoch_items(groups, 0, 5), train.epoch_items(groups, 1, 5)
    assert a == train.epoch_items(groups, 0, 5) and a != b
    assert all(ids[0] == "p" and len(ids) == 6 and "p" not in ids[1:] for _, ids in a)


def test_listwise_loss_prefers_the_first_column():
    good, bad = torch.tensor([[5.0, 0.0, 0.0]]), torch.tensor([[0.0, 5.0, 0.0]])
    assert train.listwise_loss(good) < 0.1 < train.listwise_loss(bad)


def test_schedule_warms_up_then_decays():
    s = [train.schedule(i, 20, 4) for i in range(20)]
    assert s[0] == 0.25 and s[3] == 1.0 and s[4] == 1.0 and s[-1] > 0 and s[10] < s[5]


def test_blend_state_interpolates():
    a, b = {"w": torch.tensor([0.0]), "i": torch.tensor([1])}, {"w": torch.tensor([2.0]), "i": torch.tensor([7])}
    assert train.blend_state(a, b, 0.25)["w"].item() == 0.5 and train.blend_state(a, b, 0.25)["i"].item() == 7
    with pytest.raises(ValueError):
        train.blend_state(a, {"x": torch.tensor([0.0])}, 0.5)


# ---------- 가중치가 없을 때 ----------
def test_missing_local_weights_stop_with_a_message(tmp_path, monkeypatch):
    monkeypatch.setattr(index, "MODELS", tmp_path)
    with pytest.raises(index.ModelMissing, match="학습한 가중치"):
        index.local_model("local/none")


def test_submission_stops_with_a_message_when_weights_are_missing(monkeypatch, capsys):
    from contest import make_submission

    def missing(*a, **k):
        raise index.ModelMissing("학습한 가중치가 없습니다: x")
    monkeypatch.setattr(make_submission, "build", missing)
    monkeypatch.setattr(make_submission, "PolicyRetriever", lambda **k: None)
    monkeypatch.setattr(make_submission, "load_template", lambda: [])
    wrote = []
    monkeypatch.setattr(make_submission, "write", lambda *a: wrote.append(a))
    assert make_submission.main() == 1 and not wrote
    assert "학습한 가중치" in capsys.readouterr().out


# ---------- passage 창 ----------
def test_widen_stays_within_limit_and_is_contiguous():
    atoms = [Atom("가" * 90, 1, 1, "para", "\n", "", "") for _ in range(8)]
    assert _widen(atoms, 3, 4, 300) == (2, 5)
    assert _widen(atoms, 0, 1, 300) == (0, 3) and _widen(atoms, 7, 8, 300) == (5, 8)
    assert _widen(atoms, 3, 4, 100) == (3, 4)


# ---------- 실험 판정 ----------
def test_decide_needs_valid_gain_and_no_tune_harm():
    assert synth_eval.decide((0.0, -0.1, 0.1), (0.02, 0.001, 0.04), False) == "채택 조건 충족"
    assert synth_eval.decide((-0.1, -0.2, -0.01), (0.02, 0.001, 0.04), False) == "기각"
    assert synth_eval.decide((0.1, 0.05, 0.2), (0.0, -0.01, 0.02), False) == "기각"
    assert synth_eval.decide((0.0, -0.1, 0.1), (0.0, -0.01, 0.02), True) == "채택 조건 충족"


def test_overrides_and_config_round_trip():
    got = synth_eval.parse_overrides(["pool=50", "hybrid=true", "rerankers=a,local/b", "embed_model=local/x"])
    assert got == {"pool": 50, "hybrid": True, "rerankers": ("a", "local/b"), "embed_model": "local/x"}
    with pytest.raises(SystemExit):
        synth_eval.parse_overrides(["nope=1"])
    c = RetrieverConfig(**got)
    assert RetrieverConfig.from_json(c.to_json()) == c


def test_migrate_keeps_old_rows(tmp_path):
    path = tmp_path / "runs.csv"
    path.write_text("run_id,split,mrr5\nrun01,tune,0.5\n", encoding="utf-8")
    synth_eval.migrate(path)
    rows = synth_eval.read_rows(path)
    assert rows[0]["run_id"] == "run01" and rows[0]["mrr5"] == "0.5" and rows[0]["v_mrr5"] == ""


def test_eval_refuses_after_holdout(tmp_path, monkeypatch):
    path = tmp_path / "runs.csv"
    synth_eval.append_row(path, {"run_id": "holdout", "split": "holdout"})
    monkeypatch.setattr(synth_eval, "RUNS", path)
    with pytest.raises(SystemExit, match="이미"):
        synth_eval.run("x", None, "c", {}, False, False)


def test_widen_sides():
    atoms = [Atom("가" * 90, 1, 1, "para", "\n", "", "") for _ in range(8)]
    assert _widen(atoms, 3, 4, 300, "a") == (3, 6) and _widen(atoms, 3, 4, 300, "b") == (1, 4)
    assert _widen(atoms, 7, 8, 300, "a") == (5, 8)


def test_skip_contained_moves_covered_chunks_back():
    from policyrag.retriever import skip_contained
    a = Chunk("a", "앞 문장\n가나다", "머리\n앞 문장", 1, 1, "", "", "")
    b = Chunk("b", "가나다\n라마바", "머리\n가나다", 1, 1, "", "", "")
    c = Chunk("c", "다른 글", "머리\n다른 글", 1, 1, "", "", "")
    assert [x.id for x, _ in skip_contained([(a, 1.0), (b, 0.9), (c, 0.1)])] == ["a", "c", "b"]
    assert [x.id for x, _ in skip_contained([(b, 1.0), (a, 0.9)])] == ["b", "a"]


def test_window_side_follows_the_better_neighbour():
    from policyrag.retriever import PolicyRetriever
    chunks = [Chunk(f"k{i}", f"본문{i}", f"머리\n본문{i}", 1, 1, "", "", "", f"뒤{i}", f"앞{i}") for i in range(3)]
    r = PolicyRetriever(RetrieverConfig(corpus="clause", window=500, window_side=True), chunks=chunks, riders=[])
    out = lambda scores: r._fill_sides(list(enumerate(scores)), [(chunks[1], scores[1])])[0][0].text  # noqa: E731
    assert out([0.1, 0.9, 0.3]) == "뒤1" and out([0.3, 0.9, 0.1]) == "앞1" and out([0.2, 0.9, 0.2]) == "본문1"


def test_built_windows_contain_the_body_verbatim():
    from policyrag.chunk import build_chunks
    if not index.PDF.exists():
        pytest.skip("data/policy.pdf 없음")
    plain, wide = build_chunks(index.PDF, 300, 0), build_chunks(index.PDF, 300, 0, 500)
    assert [c.index_text for c in plain] == [c.index_text for c in wide]
    for p, w in zip(plain, wide):
        for text in (w.text, w.text_after, w.text_before):
            assert p.text in text and len(text) <= 500
