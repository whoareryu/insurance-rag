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


def test_negatives_exclude_hits_partial_and_near_identical():
    pos = make(0, GOLD + " 다만, 예외가 있습니다.")
    other = make(1, GOLD, "특약가")                       # 다른 구역의 같은 문구: 정답이지 오답이 아니다
    partial = make(2, GOLD[:40])                          # 근거 일부(0.5 이상 담음)
    bad = make(3, "치아 상태를 확인하는 서류를 제출해야 합니다. 병원에서 발급합니다.")
    part2 = make(4, "계약자가 해지하면 해약환급금을 지급합니다.")
    g = train.split_candidates([GOLD], "주계약", [bad, partial, other, part2], [pos, other, partial, bad, part2])
    assert g["pos"] == ["k0"] and g["neg"] == ["k3", "k4"]
    assert train.split_candidates(["전혀 없는 근거 문장입니다 abcdef"], "주계약", [bad], [bad]) is None


def test_positive_is_the_chunk_whose_body_holds_the_evidence():
    core = Chunk("a", GOLD + "\n뒤 이웃 문장입니다.", "머리\n" + GOLD, 1, 1, "주계약", "", "")
    side = Chunk("b", GOLD + "\n뒤 이웃 문장입니다.", "머리\n뒤 이웃 문장입니다.", 1, 1, "주계약", "", "")
    far = make(3, "치아 상태를 확인하는 서류를 병원에서 발급합니다.")
    g = train.split_candidates([GOLD], "주계약", [side, far], [core, side, far])
    assert g == {"pos": ["a"], "neg": ["k3"]}


def test_positive_falls_back_to_other_section():
    other = make(1, GOLD, "특약가")
    far = make(2, "무관한 글입니다")
    assert train.split_candidates([GOLD], "주계약", [far], [other, far])["pos"] == ["k1"]


# ---------- 학습 데이터 구성(Task 5c: devset 정답 조항 제외 없음) ----------
def test_no_devset_exclusion_remains():
    assert not hasattr(train, "Exclusion") and not hasattr(train, "load_exclusion") and not hasattr(train, "DEVSET")


def test_selection_uses_all_train_and_final_adds_valid(monkeypatch):
    monkeypatch.setattr(train.synth, "load", lambda s: [{"id": f"{s}{i}", "split": s} for i in range(3 if s == "train" else 2)])
    assert [q["id"] for q in train.training_questions(final=False)] == ["train0", "train1", "train2"]
    assert [q["id"] for q in train.training_questions(final=True)] == ["train0", "train1", "train2", "valid0", "valid1"]
    assert train.groups_path(False) != train.groups_path(True)


def test_load_groups_stops_with_a_message(tmp_path):
    with pytest.raises(SystemExit, match="mine"):
        train.load_groups(tmp_path / "none.json")
    (tmp_path / "g.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SystemExit, match="학습 데이터가 없"):
        train.load_groups(tmp_path / "g.json")


def test_final_training_never_early_stops_on_valid():
    with pytest.raises(SystemExit, match="valid"):
        train.train_reranker("x", 1, 1e-5, evaluate_each=True, final=True)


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


# ---------- dev100(tune+holdout) 평가 ----------
def test_load_dev100_joins_tune_and_holdout_and_fails_closed(tmp_path, monkeypatch):
    from contest import experiment
    rows = [{"id": f"d{i:03d}", "split": "tune" if i < 70 else "holdout", "question": "q", "gold": ["g"]} for i in range(100)]
    path = tmp_path / "dev.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(experiment, "DEVSET", path)
    got = experiment.load_dev100()
    assert len(got) == 100 and {q["split"] for q in got} == {"tune", "holdout"}
    path.write_text(json.dumps(rows[:99]), encoding="utf-8")
    with pytest.raises(SystemExit, match="100"):
        experiment.load_dev100()


def test_decide_dev100_needs_dev_gain_and_no_valid_harm():
    assert synth_eval.decide_dev100((0.02, 0.001, 0.04), (-0.01, -0.02, 0.001)) == "채택 조건 충족"
    assert synth_eval.decide_dev100((0.02, 0.0, 0.04), (0.01, 0.001, 0.02)) == "기각"
    assert synth_eval.decide_dev100((0.02, 0.001, 0.04), (-0.02, -0.03, -0.001)) == "기각"


def test_dev100_eval_is_allowed_after_holdout_and_pairs_only_with_dev100_rows(tmp_path, monkeypatch):
    path = tmp_path / "runs.csv"
    synth_eval.append_row(path, {"run_id": "holdout", "split": "holdout"})
    synth_eval.append_row(path, {"run_id": "old", "split": "tune", "config": RetrieverConfig().to_json(), "ranks": "1 1"})
    monkeypatch.setattr(synth_eval, "RUNS", path)
    monkeypatch.setattr(synth_eval, "PolicyRetriever", lambda c, use_cache=True: None)
    monkeypatch.setattr(synth_eval, "load_dev100", lambda: [{"id": "a"}, {"id": "b"}])
    monkeypatch.setattr(synth_eval.synth, "load", lambda s: [{"id": "v"}])
    m = lambda rr: {"mrr5": sum(rr) / len(rr), "hit1": 0.5, "hit5": 1.0, "ms": 1.0, "rr": rr,  # noqa: E731
                    "ranks": [1 if r == 1 else 2 for r in rr]}
    monkeypatch.setattr(synth_eval, "measure", lambda s, qs: m([1.0, 0.5] if len(qs) == 2 else [1.0]))
    row = synth_eval.run("c1", None, "run32", {}, False, False, dev100=True)
    assert row["split"] == "dev100" and row["n"] == 2 and row["ranks"] == "1 2" and row["v_n"] == 1
    row = synth_eval.run("c2", "c1", "x", {}, False, False, dev100=True)
    assert row["d_mrr"] == "+0.0000" and row["decision"] == "기각"
    with pytest.raises(SystemExit, match="dev100"):
        synth_eval.run("c3", "old", "x", {}, False, False, dev100=True)


def test_submission_can_write_a_second_candidate_with_its_own_config(monkeypatch):
    from contest import make_submission
    got = {}
    monkeypatch.setattr(make_submission, "load_template", lambda: [])
    monkeypatch.setattr(make_submission, "PolicyRetriever", lambda config=None, use_cache=True: got.setdefault("cfg", config))
    monkeypatch.setattr(make_submission, "build", lambda t, r: ({"results": []}, [], []))
    monkeypatch.setattr(make_submission, "write", lambda s, src, e, out_dir: got.setdefault("out", out_dir) and "h")
    cfg = RetrieverConfig(pool=7)
    assert make_submission.main(["--out", "final2", "--config", cfg.to_json()]) == 0
    assert got["cfg"] == cfg and got["out"] == make_submission.ROOT / "contest" / "out" / "final2"
    got.clear()
    assert make_submission.main([]) == 0
    assert got["cfg"] == RetrieverConfig.default() and got["out"] == make_submission.OUT_DIR
