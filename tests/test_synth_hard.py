"""어려운 합성 질문: 대상 고르기·경쟁 조항·프롬프트(모델·API 호출 없음)."""
from contest import synth, synth_hard
from contest.sample_evidence import Unit

GOLD = "회사는 청약을 한 날부터 30일 이내에 계약자가 청약을 철회하면 납입한 보험료를 3영업일 이내에 돌려드립니다."
RIVAL = "전화로 가입한 계약은 계약자가 철회를 신청한 날부터 계산하여 보험료를 반환합니다."


def test_first_hit_rank_and_rivals_above_it():
    passages = ["무관한 글 abc", RIVAL, GOLD + " 다만", "또 다른 글"]
    rank, rivals = synth_hard.rank_and_rivals(passages, [GOLD])
    assert rank == 3 and rivals == ["무관한 글 abc", RIVAL]
    assert synth_hard.rank_and_rivals(["무관한 글 abc"], [GOLD]) == (0, ["무관한 글 abc"])


def test_targets_are_train_keys_ranked_below_first_worst_first():
    ranked = [{"key": "u1", "split": "train", "rank": 1, "rivals": []},
              {"key": "u2", "split": "train", "rank": 3, "rivals": ["a", "b"]},
              {"key": "u3", "split": "train", "rank": 0, "rivals": ["c"]},
              {"key": "u2", "split": "train", "rank": 2, "rivals": ["d"]},
              {"key": "u4", "split": "valid", "rank": 0, "rivals": ["e"]}]
    got = synth_hard.targets(ranked)
    assert [k for k, _ in got] == ["u3", "u2"] and got[1][1] == "a"


def test_prompt_holds_evidence_and_rival_only():
    t = synth.Task("u0001", Unit(GOLD, 1, 1, "주계약", "main", "para", "제1조"), "", "train")
    body = synth_hard.prompt([(t, RIVAL)])
    assert GOLD in body and RIVAL in body and "named: 없음" in body
    assert "경쟁" in synth_hard.SYSTEM
