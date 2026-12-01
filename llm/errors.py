"""LLM 호출 오류. 메시지는 사용자에게 그대로 보여 줄 수 있는 한국어 안내이고 키를 담지 않는다."""


class LLMError(RuntimeError):
    """모든 LLM 오류의 부모. usage는 실패 전까지 과금된 사용량(없으면 None)."""

    def __init__(self, message: str, usage=None):
        super().__init__(message)
        self.usage = usage


class MissingKeyError(LLMError):
    """키가 없거나 비어 있음."""


class AuthError(LLMError):
    """401 또는 형식이 잘못된 키."""


class PermissionDeniedError(LLMError):
    """402·403·크레딧 부족."""


class BadRequestError(LLMError):
    """400·404·413 등 다시 보내도 같은 결과인 요청 오류."""


class RateLimitError(LLMError):
    """429(재시도 소진)."""


class OverloadedError(LLMError):
    """529(재시도 소진)."""


class ServerError(LLMError):
    """5xx(재시도 소진)."""


class NetworkError(LLMError):
    """연결 실패·시간 초과·중간 끊김."""


class InvalidResponseError(LLMError):
    """응답 모양이 예상과 다름."""


class InvalidJSONError(InvalidResponseError):
    """구조화 출력이 스키마와 맞지 않음(재요청 포함)."""


class EmptyResponseError(InvalidResponseError):
    """본문 글자가 없음(재요청 포함)."""


class RefusalError(LLMError):
    """stop_reason=refusal."""


class MaxTokensError(LLMError):
    """출력 한도나 문맥 한도에서 잘림."""


class BudgetExceededError(LLMError):
    """비용 상한에 걸려 보내지 않음."""


class LedgerError(LLMError):
    """비용 장부를 읽거나 쓸 수 없어 보내지 않음."""


# 질문을 바꿔도 해결되지 않으므로 묶음 실행을 멈춰야 하는 오류
FATAL = (MissingKeyError, AuthError, PermissionDeniedError, BudgetExceededError, LedgerError)
