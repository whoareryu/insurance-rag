"""Claude API 래퍼: 구조화 출력·텍스트·도구 루프·스트리밍 + 비용 기록/상한 + 한국어 오류.

- 재시도(408/409/429/5xx/연결)는 SDK의 max_retries=3에 맡긴다. 시도마다 _Attempts가 과금 가능성을 센다.
- temperature·prefill·강제 tool_choice·thinking 설정은 보내지 않는다(현재 모델에서 400).
- 주소는 api.anthropic.com으로 고정한다(환경 변수로 키가 다른 곳에 가지 않도록).
"""
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import anthropic
import httpx2
from anthropic import transform_schema
from anthropic.types import Message
from dotenv import dotenv_values
from pydantic import BaseModel, ValidationError

from llm.errors import (FATAL, AuthError, BadRequestError, BudgetExceededError, EmptyResponseError,  # noqa: F401
                        InvalidJSONError, InvalidResponseError, LedgerError, LLMError, MaxTokensError,
                        MissingKeyError, NetworkError, OverloadedError, PermissionDeniedError, RateLimitError,
                        RefusalError, ServerError)
from llm.ledger import Ledger

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
BASE_URL = "https://api.anthropic.com"
DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_JUDGE_MODEL = "claude-opus-5-5"
MAX_TOKENS = 8000   # 생각(thinking) 토큰 포함
TIMEOUT_S = 120.0
MAX_RETRIES = 3
PROMPT_OVERHEAD_TOKENS = 3000  # 스키마·도구용으로 서버가 덧붙이는 프롬프트 여유분(비용 예약용)
# $/1M 토큰: 입력, 출력, 캐시 읽기(0.05배), 캐시 쓰기 5분(1.25배). 2026-12-01 claude-api 스킬에서 확인.
PRICES = {
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.50),
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.00),
}


# ---------- 설정 ----------
def _setting(name: str) -> str:
    """환경 변수(비어 있지 않으면) → .env 순서."""
    value = (os.environ.get(name) or "").strip()
    return value or (dotenv_values(ENV_PATH).get(name) or "").strip()


def default_model() -> str:
    return _setting("CLAUDE_MODEL") or DEFAULT_MODEL


def judge_model(fallback: str = DEFAULT_JUDGE_MODEL) -> str:
    return _setting("CLAUDE_JUDGE_MODEL") or fallback


# ---------- 사용량 ----------
@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(*(getattr(self, f) + getattr(other, f) for f in self.__dataclass_fields__))


def _price(model: str) -> tuple[float, float, float, float]:
    if model not in PRICES:
        raise BadRequestError(f"단가를 모르는 모델이라 비용 상한을 지킬 수 없어 호출하지 않았습니다: {model}. "
                              f"사용할 수 있는 모델: {', '.join(PRICES)} (.env의 CLAUDE_MODEL·CLAUDE_JUDGE_MODEL을 확인하세요)")
    return PRICES[model]


def cost_of(model: str, input_tokens: int, output_tokens: int, cache_read: int, cache_write: int) -> float:
    p_in, p_out, p_read, p_write = _price(model)
    return (input_tokens * p_in + output_tokens * p_out + cache_read * p_read + cache_write * p_write) / 1e6


def _usage(model: str, message: Message, started: float, worst: float) -> Usage:
    """응답 사용량. 빠졌거나 음수·정수가 아니거나 있을 수 없는 값이면 오류(최악 비용으로 정산된다)."""
    raw = message.usage
    n = [getattr(raw, "input_tokens", None), getattr(raw, "output_tokens", None)]
    n += [0 if v is None else v for v in (getattr(raw, "cache_read_input_tokens", None),
                                          getattr(raw, "cache_creation_input_tokens", None))]
    ok = all(type(v) is int and 0 <= v < 10**9 for v in n)  # 상한: 아주 큰 정수의 실수 변환 오류 방지
    cost = cost_of(model, *n) if ok else 0.0
    if not ok or cost > worst or (message.content and n[1] == 0):
        raise InvalidResponseError("Claude 응답의 사용량 정보가 올바르지 않아 답변을 쓰지 않았습니다. 다시 실행하세요.")
    return Usage(*n, latency_ms=int((time.perf_counter() - started) * 1000), cost_usd=cost)


# ---------- 도구 ----------
@dataclass(frozen=True)
class ToolSpec:
    """도구 하나. params로 입력을 검증한 뒤 handler를 부른다."""
    description: str
    params: type[BaseModel]
    handler: Callable[[Any], Any]


@dataclass(frozen=True)
class ToolCall:
    name: str
    input: dict
    output: str
    is_error: bool = False


@dataclass(frozen=True)
class ToolRun:
    calls: list[ToolCall] = field(default_factory=list)
    final_text: str = ""
    usage: Usage = Usage()


def _run_tool(tools: dict[str, ToolSpec], name: str, raw: Any) -> ToolCall:
    args = raw if isinstance(raw, dict) else {}
    spec = tools.get(name)
    if spec is None:
        return ToolCall(name, args, "없는 도구입니다.", True)
    try:
        parsed = spec.params.model_validate(raw)
    except Exception:  # ValidationError와 사용자 검증기가 낸 다른 예외(TypeError 등)
        return ToolCall(name, args, "도구 입력이 올바르지 않습니다.", True)
    try:
        out = spec.handler(parsed)
        return ToolCall(name, args, out if isinstance(out, str) else json.dumps(out, ensure_ascii=False))
    except FATAL:  # 키·비용 문제는 모델에 넘기지 않고 멈춘다
        raise
    except Exception as exc:  # 도구 오류는 모델에 알리되 내부 내용은 숨긴다
        return ToolCall(name, args, f"도구 실행에 실패했습니다({type(exc).__name__}).", True)


# ---------- 오류 변환 ----------
_STREAM_STATUS = {"overloaded_error": 529, "rate_limit_error": 429, "authentication_error": 401,
                  "permission_error": 403, "billing_error": 402, "invalid_request_error": 400}


def _status_error(exc: anthropic.APIStatusError, key: str) -> LLMError:
    status = exc.status_code
    if status < 400:  # 스트리밍 도중 온 error 이벤트는 HTTP 200으로 잡힌다
        status = _STREAM_STATUS.get(exc.type or "", 500)
    text = exc.api_message or ""
    if status in (402, 403) or "credit balance" in text.lower():
        if status == 402 or "credit balance" in text.lower():
            return PermissionDeniedError("Claude API 크레딧이 부족합니다. console에서 결제·크레딧을 확인하세요.")
        return PermissionDeniedError("이 API 키로는 접근할 수 없습니다(403). 키의 워크스페이스 권한을 확인하세요.")
    if status == 401:
        return AuthError("API 키가 올바르지 않습니다(401). .env의 ANTHROPIC_API_KEY를 확인하세요.")
    if status == 429:
        return RateLimitError("요청이 너무 많습니다(429). 재시도했지만 실패했습니다. 잠시 뒤 다시 실행하세요.")
    if status == 529:
        return OverloadedError("Claude 서버가 혼잡합니다(529). 재시도했지만 실패했습니다. 잠시 뒤 다시 실행하세요.")
    if status >= 500:
        return ServerError(f"Claude 서버 오류({status})입니다. 재시도했지만 실패했습니다. 잠시 뒤 다시 실행하세요.")
    detail = re.sub(r"sk-ant-\S+", "[가림]", text.replace(key, "[가림]"))[:200]
    return BadRequestError(f"요청이 거절됐습니다({status}). 모델 이름과 요청 내용을 확인하세요. {detail}".strip())


def _convert(exc: Exception, key: str) -> LLMError:
    if isinstance(exc, LLMError):
        return exc
    if isinstance(exc, anthropic.APIStatusError):
        return _status_error(exc, key)
    if isinstance(exc, (anthropic.APIConnectionError, httpx2.HTTPError)):
        return NetworkError("네트워크 오류로 Claude에 연결하지 못했거나 응답이 끊겼습니다. 인터넷 연결을 확인하고 다시 실행하세요.")
    return InvalidResponseError(f"Claude 응답을 해석하지 못했습니다({type(exc).__name__}). 다시 실행하세요.")


class _Attempts:
    """SDK 미들웨어: HTTP 시도 하나하나를 보고 과금됐을 수 있는 시도를 센다.

    연결 자체가 안 됐거나 오류 상태를 받은 시도는 무료, 보낸 뒤 응답을 못 받은 시도(시간초과·끊김·게이트웨이 시간초과)는
    모호한 시도다. 모호한 시도 뒤에 다시 보내려면 예약을 worst만큼 늘리고, 상한을 넘으면 보내지 않는다.
    """

    def __init__(self, ledger: Ledger, model: str, worst: float):
        self.ledger, self.model, self.worst = ledger, model, worst
        self.call_id = ledger.reserve(model, worst)
        self.ambiguous = 0
        self.answered = False
        self.started = time.perf_counter()

    def __call__(self, request, call_next):
        if self.ambiguous:
            self.ledger.reserve(self.model, self.worst * (self.ambiguous + 1), self.call_id)
        try:
            response = call_next(request)
        except Exception as exc:
            if not isinstance(exc.__cause__, (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout)):
                self.ambiguous += 1
            raise
        status = response.status_code
        if status < 400:
            self.answered = True
        elif status in (408, 499, 502, 504) or 520 <= status <= 527:  # 게이트웨이가 포기했을 뿐 처리됐을 수 있다
            self.ambiguous += 1
        return response

    def fail(self, err: LLMError) -> None:
        """실패 정산: 모호한 시도와, 200을 받았지만 사용량을 모르는 시도를 최악값으로 센다."""
        charged = self.worst * (self.ambiguous + self.answered)
        self.ledger.settle(self.call_id, charged, model=self.model, error=type(err).__name__,
                           ambiguous_attempts=self.ambiguous)
        if charged:
            err.usage = Usage(cost_usd=charged)

    def succeed(self, usage: Usage, stop: str | None) -> Usage:
        usage = replace(usage, cost_usd=usage.cost_usd + self.worst * self.ambiguous)
        self.ledger.settle(self.call_id, usage.cost_usd, model=self.model, stop_reason=stop,
                           input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                           cache_read_tokens=usage.cache_read_tokens, cache_write_tokens=usage.cache_write_tokens,
                           latency_ms=usage.latency_ms, ambiguous_attempts=self.ambiguous)
        return usage


def _check_stop(message: Message, usage: Usage, allowed: tuple[str, ...]) -> None:
    stop = message.stop_reason
    if stop in allowed:
        return
    if stop == "refusal":
        raise RefusalError("모델이 안전 정책에 따라 답변을 거절했습니다. 질문을 바꿔 보세요.", usage)
    if stop in ("max_tokens", "model_context_window_exceeded"):
        raise MaxTokensError("답변이 길이 한도에서 잘렸습니다. 질문을 나누거나 짧게 해 보세요.", usage)
    raise InvalidResponseError(f"답변이 정상적으로 끝나지 않았습니다(stop_reason={stop}).", usage)


def _text(message: Message) -> str:
    return "".join(b.text for b in message.content if b.type == "text" and b.text).strip()


def _clean(text: str) -> str:
    """짝 없는 surrogate 등 UTF-8로 보낼 수 없는 글자를 바꾼다."""
    return text.encode("utf-8", "replace").decode("utf-8")


DONE = ("end_turn", "stop_sequence")


class ClaudeClient:
    def __init__(self, api_key: str | None = None, model: str | None = None, http_client=None,
                 ledger: Ledger | None = None):
        key = (api_key if api_key is not None else _setting("ANTHROPIC_API_KEY")).strip()
        if not key:
            raise MissingKeyError("ANTHROPIC_API_KEY가 없습니다. 프로젝트 폴더의 .env에 키를 넣고 다시 실행하세요.")
        if not re.fullmatch(r"[!-~]+", key):
            raise AuthError("API 키에 공백이나 사용할 수 없는 글자가 있습니다. .env의 ANTHROPIC_API_KEY를 다시 복사해 넣으세요.")
        self.model = model or default_model()
        self.ledger = ledger or Ledger()
        self._key = key
        self._sdk = anthropic.Anthropic(api_key=key, base_url=BASE_URL, max_retries=MAX_RETRIES,
                                        timeout=TIMEOUT_S, http_client=http_client)

    # ---------- 공통 ----------
    def _params(self, system: str, messages: list, model: str | None, effort: str) -> dict:
        params = {"model": model or self.model, "max_tokens": MAX_TOKENS, "messages": messages,
                  "output_config": {"effort": effort}}
        if system.strip():
            params["system"] = [{"type": "text", "text": _clean(system), "cache_control": {"type": "ephemeral"}}]
        return params

    def _begin(self, params: dict) -> tuple[_Attempts, anthropic.Anthropic]:
        """최악 비용(UTF-8 바이트 수 ≥ 토큰 수, 전부 캐시 쓰기 단가, 출력 한도까지)을 예약한다."""
        size = len(json.dumps(params, ensure_ascii=False, default=lambda o: o.model_dump(mode="json")).encode("utf-8"))
        worst = cost_of(params["model"], 0, params["max_tokens"], 0, size + PROMPT_OVERHEAD_TOKENS)
        attempts = _Attempts(self.ledger, params["model"], worst)
        return attempts, self._sdk.with_options(middleware=[attempts])

    def _send(self, params: dict) -> tuple[Message, Usage]:
        attempts, sdk = self._begin(params)
        error: LLMError | None = None
        try:
            message = sdk.messages.create(**params)
            usage = _usage(params["model"], message, attempts.started, attempts.worst)
            if not isinstance(message.content, list):
                raise InvalidResponseError("Claude 응답에 본문이 없습니다. 다시 실행하세요.")
        except Exception as exc:
            error = _convert(exc, self._key)
        if error is not None:  # except 밖에서 던져 SDK 예외(헤더에 키가 있음)를 연결하지 않는다
            attempts.fail(error)
            raise error
        return message, attempts.succeed(usage, message.stop_reason)

    def _ask(self, params: dict, parse: Callable[[str], Any]) -> tuple[Any, Usage]:
        """보내고 parse한다. 빈 응답·깨진 JSON이면 한 번만 다시 보낸다."""
        total = Usage()
        problem: type[InvalidResponseError] = EmptyResponseError
        for _ in range(2):
            try:
                message, usage = self._send(params)
            except LLMError as exc:
                exc.usage = total + (exc.usage or Usage())
                raise
            total = total + usage
            _check_stop(message, total, DONE)
            text = _text(message)
            if not text:
                problem = EmptyResponseError
                continue
            try:
                return parse(text), total
            except ValidationError:
                problem = InvalidJSONError
        what = "빈 답변" if problem is EmptyResponseError else "형식이 깨진 답변"
        raise problem(f"모델이 {what}을 두 번 돌려줬습니다. 잠시 뒤 다시 실행하세요.", total)

    # ---------- 공개 메서드 ----------
    def generate_json(self, system: str, user: str, schema: type[BaseModel], model: str | None = None,
                      effort: str = "medium") -> tuple[BaseModel, Usage]:
        # messages.parse는 검증 실패 때 usage를 잃으므로 create + 같은 스키마 변환 + 직접 검증을 쓴다.
        params = self._params(system, [{"role": "user", "content": _clean(user)}], model, effort)
        params["output_config"]["format"] = {"type": "json_schema", "schema": transform_schema(schema)}
        return self._ask(params, schema.model_validate_json)

    def generate_text(self, system: str, user: str, model: str | None = None,
                      effort: str = "medium") -> tuple[str, Usage]:
        return self._ask(self._params(system, [{"role": "user", "content": _clean(user)}], model, effort), str)

    def run_tools(self, system: str, user: str, tools: dict[str, ToolSpec], max_calls: int = 4,
                  effort: str = "medium") -> ToolRun:
        messages: list = [{"role": "user", "content": _clean(user)}]
        params = self._params(system, messages, None, effort)
        params["tools"] = [{"name": n, "description": t.description, "strict": True,
                            "input_schema": transform_schema(t.params)} for n, t in tools.items()]
        calls: list[ToolCall] = []
        total = Usage()
        for _ in range(max_calls + 2):  # 호출마다 한 왕복 + 마지막 답변
            params["tool_choice"] = {"type": "auto" if len(calls) < max_calls else "none"}
            try:
                message, usage = self._send(params)
            except LLMError as exc:
                exc.usage = total + (exc.usage or Usage())
                raise
            total = total + usage
            _check_stop(message, total, (*DONE, "tool_use"))
            if message.stop_reason != "tool_use":
                text = _text(message)
                if not text:
                    raise EmptyResponseError("도구 사용 뒤 모델이 빈 답변을 돌려줬습니다. 다시 실행하세요.", total)
                return ToolRun(calls, text, total)
            results = []
            for block in (b for b in message.content if b.type == "tool_use"):
                if len(calls) < max_calls:
                    try:
                        call = _run_tool(tools, block.name, block.input)
                    except LLMError as exc:
                        exc.usage = total + (exc.usage or Usage())
                        raise
                    calls.append(call)
                else:
                    call = ToolCall(block.name, {}, "도구 호출 한도에 도달했습니다. 지금까지의 결과로 답하세요.", True)
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": _clean(call.output),
                                "is_error": call.is_error})
            if not results:
                break
            # 응답 content를 그대로 되돌린다(thinking 블록 포함)
            messages += [{"role": "assistant", "content": message.content}, {"role": "user", "content": results}]
        raise InvalidResponseError("모델이 도구 호출을 끝내지 않았습니다. 다시 실행하세요.", total)

    def stream_text(self, system: str, user: str, model: str | None = None, effort: str = "medium") -> Iterator[str]:
        """글자 조각을 차례로 내보낸다. 끝까지 읽어야 정상 종료를 검사한다."""
        params = self._params(system, [{"role": "user", "content": _clean(user)}], model, effort)
        attempts, sdk = self._begin(params)
        error: LLMError | None = None
        try:  # 소비자가 중간에 그만두면 예약(최악 비용)이 그대로 남는다
            with sdk.messages.stream(**params) as stream:
                yield from stream.text_stream
                message = stream.get_final_message()
            usage = _usage(params["model"], message, attempts.started, attempts.worst)
            if message.stop_reason is None:
                raise NetworkError("답변이 중간에 끊겼습니다. 다시 실행하세요.")
        except Exception as exc:
            error = _convert(exc, self._key)
        if error is not None:
            attempts.fail(error)
            raise error
        usage = attempts.succeed(usage, message.stop_reason)
        _check_stop(message, usage, DONE)
        if not _text(message):
            raise EmptyResponseError("모델이 빈 답변을 돌려줬습니다. 다시 실행하세요.", usage)
