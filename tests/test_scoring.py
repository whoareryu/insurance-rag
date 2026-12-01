"""채점기: 대회 규칙(NFKC, 공백·문장부호 제거, 2-gram coverage >= 0.7) 재현 검증."""
import pytest

from policyrag.scoring import coverage, evaluate, is_hit


def test_identical_is_one():
    s = "회사는 보험금을 지급합니다."
    assert coverage(s, s) == 1.0


def test_whitespace_punctuation_fullwidth_ignored():
    gold = "가입금액의 50%를, 「보험금」으로(A10) 지급 합니다."
    passage = "가입\n금액의５０를 보험금 으로Ａ１０지급합니다"
    assert coverage(passage, gold) == 1.0


def test_passage_extra_text_does_not_hurt():
    assert coverage("앞 문장. 회사는 지급합니다. 뒤 문장.", "회사는 지급합니다") == 1.0


def test_multiset_counts_duplicates():
    # gold 2-gram: 가가 ×3 / passage: 가가 ×1
    assert coverage("가가", "가가가가") == pytest.approx(1 / 3)
    assert coverage("가가가가", "가가가가") == 1.0


def test_exactly_070_is_hit_and_below_is_not():
    gold = "가나다라마바사아자차카"  # 2-gram 10개
    assert coverage("가나다라마바사아", gold) == 0.7
    assert is_hit("가나다라마바사아", [gold])
    assert not is_hit("가나다라마바사", [gold])


def test_is_hit_any_gold():
    assert is_hit("보험금을 지급합니다", ["전혀 다른 근거 문장", "보험금을 지급합니다"])
    assert not is_hit("보험금을 지급합니다", [])


def test_degenerate_inputs():
    assert coverage("가나다", "") == 0.0
    assert coverage("", "가나다") == 0.0
    assert coverage("가나다", "!!! ") == 0.0
    assert coverage("가나다", "나") == 1.0  # 2-gram이 없는 한 글자 근거는 포함 여부
    assert coverage("가다", "나") == 0.0


def test_mrr_ranks_and_hits():
    gold = {"a": ["가나다라마바사"], "b": ["가나다라마바사"], "c": ["가나다라마바사"]}
    good, bad = "가나다라마바사", "전혀 다른 문장입니다"
    r = evaluate({"a": [good, bad], "b": [bad, good], "c": [bad]}, gold)
    assert [r["per_question"][k]["rr"] for k in "abc"] == [1.0, 0.5, 0.0]
    assert [r["per_question"][k]["rank"] for k in "abc"] == [1, 2, None]
    assert r["mrr5"] == pytest.approx(0.5)
    assert r["hit1"] == pytest.approx(1 / 3)
    assert r["hit5"] == pytest.approx(2 / 3)


def test_beyond_fifth_ignored_and_missing_counts_zero():
    gold = {"a": ["가나다라마바사"], "b": ["가나다라마바사"]}
    r = evaluate({"a": ["다른 문장"] * 5 + ["가나다라마바사"]}, gold)
    assert r["hit5"] == 0.0 and r["mrr5"] == 0.0
    assert set(r["per_question"]) == {"a", "b"}


def test_passage_truncated_to_500_before_scoring():
    gold = "가나다라마바사"
    assert is_hit("히" * 493 + gold, [gold])
    assert not is_hit("히" * 500 + gold, [gold])
    r = evaluate({"a": ["히" * 500 + gold]}, {"a": [gold]})
    assert r["hit5"] == 0.0


def test_empty_gold_set():
    r = evaluate({}, {})
    assert r["mrr5"] == 0.0 and r["per_question"] == {}
