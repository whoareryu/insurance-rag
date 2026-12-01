"""대회 채점기 재현: NFKC → 공백·문장부호 제거 → 글자 2-gram multiset coverage ≥ 0.7이면 정답."""
import unicodedata
from collections import Counter

HIT_THRESHOLD = 0.7
MAX_PASSAGE = 500
TOP_K = 5


def normalize(text: str) -> str:
    """NFKC 정규화 뒤 공백과 문장부호(유니코드 P*)를 없앤다. 기호(S*)는 남긴다."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(c for c in text if not c.isspace() and not unicodedata.category(c).startswith("P"))


def bigrams(text: str) -> Counter:
    t = normalize(text)
    return Counter(t[i:i + 2] for i in range(len(t) - 1))


def coverage(passage: str, gold: str) -> float:
    """gold의 2-gram(중복 개수 포함) 가운데 passage에 들어 있는 비율."""
    g = bigrams(gold)
    total = sum(g.values())
    if total == 0:  # 2-gram을 만들 수 없는 0~1글자 근거
        n = normalize(gold)
        return 1.0 if n and n in normalize(passage) else 0.0
    return sum((g & bigrams(passage)).values()) / total


def is_hit(passage: str, golds: list[str]) -> bool:
    """500자로 자른 passage가 근거 중 하나라도 70% 이상 담으면 True."""
    passage = passage[:MAX_PASSAGE]
    return any(coverage(passage, g) >= HIT_THRESHOLD for g in golds)


def evaluate(results: dict[str, list[str]], gold: dict[str, list[str]]) -> dict:
    """gold에 있는 질문 전체의 MRR@5, Hit@1, Hit@5. 결과가 없는 질문은 0점."""
    per_question = {}
    for qid, golds in gold.items():
        passages = results.get(qid, [])[:TOP_K]
        rank = next((i for i, p in enumerate(passages, 1) if is_hit(p, golds)), None)
        per_question[qid] = {"rank": rank, "rr": 1.0 / rank if rank else 0.0}
    n = len(per_question) or 1
    rows = per_question.values()
    return {
        "mrr5": sum(r["rr"] for r in rows) / n,
        "hit1": sum(r["rank"] == 1 for r in rows) / n,
        "hit5": sum(r["rank"] is not None for r in rows) / n,
        "per_question": per_question,
    }
