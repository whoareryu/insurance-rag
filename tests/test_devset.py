"""자체 평가셋 gold 확장: 같은 문구만 늘리고 비슷하지만 뜻이 다른 문구는 넣지 않는다."""
import json
from pathlib import Path

import pytest

from contest.sample_evidence import DEVSET, EVIDENCE, Unit, canonical, check, same_wording


def units(*texts):
    return [Unit(t, 1, 1, "주계약", "main", "para", "") for t in texts]


@pytest.mark.parametrize("evidence, other", [
    ("6) 손가락뼈 일부를 잃었을 때라 함은 다른 네 손가락의 제1지관절부터 절단된 경우를 말한다.",
     "5) 발가락뼈 일부를 잃었을 때라 함은 다른 네 발가락의 제1지관절부터 절단된 경우를 말한다."),
    ("2. 무기명 대리청구인 : 계약자가 보험금을 직접 청구할 수 없는 경우를 대비하여 지정하는 보험금의 대리청구인을 말합니다.",
     "1. 기명 대리청구인 : 계약자가 보험금을 직접 청구할 수 없는 경우를 대비하여 지정하는 보험금의 대리청구인을 말합니다."),
    ("라) 심한 장해란 1년 이상 지속적인 정신건강의학과의 치료를 받았으며 GAF 40점 이하인 상태를 말한다.",
     "다) 심한 장해란 1년 이상 지속적인 정신건강의학과의 치료를 받았으며 GAF 30점 이하인 상태를 말한다."),
    ("보험가입금액의 1%(다만, 1년 미만은 “보험가입금액의 0.5%”를 지급함)",
     "보험가입금액의 0.4%(다만, 1년 미만은 “보험가입금액의 0.2%”를 지급함)"),
    ("⑧ 발치치료보장개시일은 최초계약의 계약일부터 그 날을 포함하여 90일이 지난 날의 다음날로 합니다.",
     "⑥ 크라운치료보장개시일은 최초계약의 계약일부터 그 날을 포함하여 90일이 지난 날의 다음날로 합니다."),
    ("1. 의원급 의료기관: 주로 외래환자를 대상으로 의료행위를 하는 의료기관",
     "3. 병원급 의료기관: 주로 입원환자를 대상으로 의료행위를 하는 의료기관"),
])
def test_lookalikes_are_not_gold(evidence, other):
    assert same_wording(evidence, units(evidence, other)) == []


@pytest.mark.parametrize("evidence, other", [
    ("③ 회사는 계약자에게 알려 드립니다.", "④ 회사는 계약자에게 알려\n드립니다."),
    ("주) 1. 회사는 지급하지 않습니다.", "7. 회사는 지급하지 않습니다"),
    ("① 이 계약의 보험료를 납입합니다.", "② 이 특약의 보험료를 납입합니다."),
    ("제33조(해약환급금) 제1항에 따른 금액을 지급합니다.", "제22조(해약환급금) 제2항에 따른 금액을 지급합니다."),
    ("제2조의4 제1호에서 정한 치료를 말합니다.", "제3조 제2호에서 정한 치료를 말합니다."),
])
def test_same_wording_is_gold(evidence, other):
    assert same_wording(evidence, units(evidence, other)) == [other]


def test_reference_titles_and_plain_numbers_still_matter():
    assert canonical("제3조(보험금의 지급사유)") != canonical("제5조(보험금 등을 지급하지 않는 사유)")
    assert canonical("3영업일 이내") != canonical("10영업일 이내")
    assert canonical("2항목 이상") != canonical("3항목 이상")
    assert canonical("0.5%를 지급") != canonical("0.4%를 지급")
    assert canonical("10.5배 이상") != canonical("20.5배 이상")


def test_committed_devset_golds_all_share_wording():
    devset = json.loads(Path(DEVSET).read_text(encoding="utf-8"))
    evidence = json.loads(Path(EVIDENCE).read_text(encoding="utf-8"))
    assert check(devset, evidence) == []
    for d in devset:
        assert len({canonical(g) for g in d["gold"]}) == 1, d["id"]
