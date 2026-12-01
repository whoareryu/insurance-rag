"""실습 0: 같은 질문에 컨텍스트가 있을 때와 없을 때의 차이를 맛보기.

사용: .venv/bin/python labs/lab0_context_taste.py
키(ANTHROPIC_API_KEY)가 없거나 llm 모듈이 아직 없으면 프롬프트만 출력한다.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUESTION = "별빛도서관에서 책을 며칠 동안 빌릴 수 있나요?"
CONTEXT = (
    "[별빛도서관 이용 안내]\n"
    "- 일반 도서는 1인 5권까지 14일간 대출할 수 있습니다.\n"
    "- 대출 기간은 한 번에 7일 연장할 수 있습니다(예약이 없는 경우).\n"
    "- 신착 도서는 7일간만 대출하며 연장할 수 없습니다.\n"
)
SYSTEM = "당신은 도서관 안내 도우미입니다. 한국어로 짧게 답하세요."


def build_prompts() -> dict[str, tuple[str, str]]:
    """(system, user) 쌍 두 개: 컨텍스트 없음 / 있음."""
    without = (SYSTEM, QUESTION)
    with_ctx = (
        SYSTEM + " 아래 [자료]에 근거해서만 답하고, 자료에 없으면 모른다고 하세요.",
        f"[자료]\n{CONTEXT}\n[질문]\n{QUESTION}",
    )
    return {"컨텍스트 없음": without, "컨텍스트 있음": with_ctx}


def has_key() -> bool:
    """키가 있는지만 확인한다(값은 읽어도 출력하지 않는다)."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())


def main() -> None:
    prompts = build_prompts()
    for name, (system, user) in prompts.items():
        print(f"===== {name} =====")
        print(f"[system]\n{system}\n[user]\n{user}\n")

    if not has_key():
        print("ANTHROPIC_API_KEY가 비어 있어 모델 호출은 건너뜁니다(.env에 키를 넣으면 호출합니다).")
        return
    try:
        from llm.client import ClaudeClient, LLMError  # Task 4에서 추가됨
    except ModuleNotFoundError as exc:
        if exc.name not in ("llm", "llm.client"):
            raise  # llm 안쪽의 의존성 누락은 숨기지 않는다
        print("llm 모듈이 아직 없어 모델 호출은 건너뜁니다(Task 4 이후 사용 가능).")
        return
    try:
        client = ClaudeClient()
    except LLMError as exc:  # 키 형식 오류 등
        print(exc)
        return
    for name, (system, user) in prompts.items():
        try:
            text, usage = client.generate_text(system, user)
            print(f"----- {name} 답변 -----\n{text}\n({usage.latency_ms}ms)\n")
        except LLMError as exc:
            print(f"----- {name}: 호출 실패 -----\n{exc}\n")


if __name__ == "__main__":
    main()
