"""Claude 래퍼 테스트. 실제 SDK를 쓰되 전송 계층만 가짜(httpx2.MockTransport)다."""
import json
import time
import traceback
from typing import Literal

import anthropic
import httpx2
import pytest
from pydantic import BaseModel, Field, field_validator

import llm.client as lc
from llm.client import (AuthError, BadRequestError, BudgetExceededError, ClaudeClient, EmptyResponseError,
                        InvalidJSONError, LLMError, MaxTokensError, MissingKeyError, NetworkError, OverloadedError,
                        PermissionDeniedError, RateLimitError, RefusalError, ServerError, ToolSpec, Usage)
from llm.ledger import Ledger, LedgerError

KEY = "sk-ant-TEST-secret-0123456789"


class Out(BaseModel):
    score: Literal[0, 1, 2]
    reason: str


class Transport:
    """대본대로 응답하고 요청을 기록한다."""

    def __init__(self, *script):
        self.script, self.requests, self.bodies = list(script), [], []

    def __call__(self, request):
        self.requests.append(request)
        self.bodies.append(json.loads(request.content))
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(request)
        return item

    def http(self):
        return anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(self))


def msg(text="안녕", stop="end_turn", content=None, usage=None):
    body = {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
            "content": content if content is not None else ([{"type": "text", "text": text}] if text is not None else []),
            "stop_reason": stop, "stop_sequence": None,
            "usage": usage or {"input_tokens": 100, "output_tokens": 50}}
    return lambda _req: httpx2.Response(200, json=body)


def err(status, type_="api_error", message="boom", headers=None):
    return lambda _req: httpx2.Response(
        status, json={"type": "error", "error": {"type": type_, "message": message}}, headers=headers or {})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)


@pytest.fixture
def ledger(tmp_path):
    return Ledger(tmp_path / "l.jsonl")


def client(*script, ledger=None, **kw):
    t = Transport(*script)
    return ClaudeClient(api_key=KEY, http_client=t.http(), ledger=ledger, **kw), t


# ---------- 키 ----------
@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_key_guides_to_env(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", value)
    with pytest.raises(MissingKeyError, match=r"\.env"):
        ClaudeClient()


def test_key_from_env_file_even_if_process_env_blank(tmp_path, monkeypatch):
    p = tmp_path / "x.env"
    p.write_text(f"ANTHROPIC_API_KEY={KEY}\nCLAUDE_MODEL=claude-opus-5-5\n")
    monkeypatch.setattr(lc, "ENV_PATH", p)
    monkeypatch.setenv("ANTHROPIC_API_KEY", " ")
    t = Transport(msg())
    c = ClaudeClient(http_client=t.http())
    c.generate_text("s", "u")
    assert t.requests[0].headers["authorization"] == f"Bearer {KEY}"  # 이 SDK 버전의 키 헤더
    assert t.bodies[0]["model"] == "claude-opus-5-5"


@pytest.mark.parametrize("bad", ["sk-ant-비밀키", "sk-ant-a\nb", "sk ant x"])
def test_malformed_key_is_typed_and_hidden(bad):
    with pytest.raises(AuthError) as e:
        ClaudeClient(api_key=bad)
    assert bad not in "".join(traceback.format_exception(e.value))


def test_base_url_not_taken_from_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://evil.example")
    c, t = client(msg())
    c.generate_text("s", "u")
    assert t.requests[0].url.host == "api.anthropic.com"


# ---------- 요청 모양 ----------
def test_generate_json_request_shape_and_result():
    c, t = client(msg('{"score": 2, "reason": "ok"}'))
    out, usage = c.generate_json("SYS", "USR", Out)
    assert out == Out(score=2, reason="ok") and isinstance(usage, Usage)
    b = t.bodies[0]
    assert b["model"] == "claude-sonnet-5-5"
    assert b["system"] == [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]
    assert b["messages"] == [{"role": "user", "content": "USR"}]
    assert b["output_config"]["effort"] == "medium"
    assert b["output_config"]["format"]["type"] == "json_schema"
    assert b["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert not {"temperature", "top_p", "top_k", "thinking", "tool_choice"} & set(b)
    assert b["messages"][-1]["role"] == "user"  # prefill 없음


def test_model_override_and_env(monkeypatch):
    monkeypatch.setenv("CLAUDE_JUDGE_MODEL", "")
    assert lc.judge_model() == "claude-opus-5-5"
    assert lc.judge_model("claude-sonnet-5-5") == "claude-sonnet-5-5"
    monkeypatch.setenv("CLAUDE_JUDGE_MODEL", "claude-opus-5-5")
    assert lc.judge_model("claude-sonnet-5-5") == "claude-opus-5-5"
    c, t = client(msg('{"score": 0, "reason": ""}'))
    c.generate_json("s", "u", Out, model="claude-opus-5-5", effort="low")
    assert t.bodies[0]["model"] == "claude-opus-5-5" and t.bodies[0]["output_config"]["effort"] == "low"


def test_unpriced_model_rejected_before_sending():
    c, t = client(msg(), model="claude-unknown")
    with pytest.raises(LLMError, match="단가"):
        c.generate_text("s", "u")
    assert not t.requests


# ---------- 비용 ----------
def test_usage_cost_counts_cache_tokens(ledger):
    u = {"input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 4000, "cache_creation_input_tokens": 2000}
    c, _ = client(msg(usage=u), ledger=ledger)
    _, usage = c.generate_text("s", "u")
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens, usage.cache_write_tokens) == (1000, 200, 4000, 2000)
    # 입력 2, 출력 10, 캐시 읽기 0.1(=0.05배), 캐시 쓰기 2.5(=1.25배) $/1M
    assert usage.cost_usd == pytest.approx((1000 * 2 + 200 * 10 + 4000 * .1 + 2000 * 2.5) / 1e6)
    assert usage.latency_ms >= 0
    assert ledger.total() == pytest.approx(usage.cost_usd)


def test_opus_price():
    assert lc.cost_of("claude-opus-5-5", 1_000_000, 1_000_000, 0, 0) == pytest.approx(24)
    assert lc.cost_of("claude-opus-5-5", 0, 0, 1_000_000, 1_000_000) == pytest.approx(5.2)


def test_ledger_persists_and_has_no_prompt_or_key(tmp_path):
    p = tmp_path / "l.jsonl"
    c, _ = client(msg(), ledger=Ledger(p))
    c.generate_text("비밀프롬프트", "질문본문")
    assert Ledger(p).total() > 0
    raw = p.read_text(encoding="utf-8")
    assert KEY not in raw and "비밀프롬프트" not in raw and "질문본문" not in raw
    last = json.loads(raw.splitlines()[-1])
    assert last["input_tokens"] == 100 and last["output_tokens"] == 50 and last["total_usd"] == pytest.approx(last["cost_usd"])


@pytest.mark.parametrize("run_id,amount", [("this", 1.99), ("other", 4.99)])
def test_budget_blocks_before_sending(tmp_path, run_id, amount):
    led = Ledger(tmp_path / "l.jsonl", run_id="this")
    Ledger(tmp_path / "l.jsonl", run_id=run_id, max_run=99).reserve("claude-sonnet-5-5", amount)
    c, t = client(msg(), ledger=led)
    with pytest.raises(BudgetExceededError, match=r"\$"):
        c.generate_text("s", "u")
    assert not t.requests


def test_other_run_does_not_count_against_run_cap(tmp_path):
    Ledger(tmp_path / "l.jsonl", run_id="a").reserve("m", 1.9)
    Ledger(tmp_path / "l.jsonl", run_id="b").reserve("m", 1.9)
    assert Ledger(tmp_path / "l.jsonl").total() == pytest.approx(3.8)


@pytest.mark.parametrize("bad", ['{"oops', '[]\n', '{"event":"settle","id":"x","run_id":"r","cost_usd":-3}\n',
                                 '{"event":"reserve","id":"x","run_id":"r","cost_usd":"NaN"}\n',
                                 '{"event":"reserve","id":"x","run_id":"r","cost_usd":NaN}\n'])
def test_corrupt_ledger_fails_closed(tmp_path, bad):
    p = tmp_path / "l.jsonl"
    p.write_text(bad)
    c, t = client(msg(), ledger=Ledger(p))
    with pytest.raises(LedgerError, match="장부"):
        c.generate_text("s", "u")
    assert issubclass(LedgerError, LLMError) and not t.requests


def test_concurrent_reservations_do_not_exceed_cap(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    led = Ledger(tmp_path / "l.jsonl")

    def go(_):
        try:
            led.reserve("m", 0.5)
            return 1
        except BudgetExceededError:
            return 0
    with ThreadPoolExecutor(8) as ex:
        assert sum(ex.map(go, range(16))) == 4


# ---------- HTTP 오류 ----------
@pytest.mark.parametrize("status,type_,cls", [(429, "rate_limit_error", RateLimitError), (529, "overloaded_error", OverloadedError),
                                              (500, "api_error", ServerError), (503, "api_error", ServerError)])
def test_retryable_exhausts_after_three_retries(status, type_, cls, ledger):
    c, t = client(err(status, type_), ledger=ledger)
    with pytest.raises(cls):
        c.generate_text("s", "u")
    assert len(t.requests) == 4
    assert ledger.total() == 0  # 실패한 요청은 과금 없음


def test_retry_then_success():
    c, t = client(err(529, "overloaded_error"), msg("ok"))
    assert c.generate_text("s", "u")[0] == "ok" and len(t.requests) == 2


@pytest.mark.parametrize("status,type_,cls", [(400, "invalid_request_error", BadRequestError), (401, "authentication_error", AuthError),
                                              (403, "permission_error", PermissionDeniedError), (404, "not_found_error", BadRequestError),
                                              (402, "billing_error", PermissionDeniedError), (413, "request_too_large", BadRequestError)])
def test_non_retryable(status, type_, cls, ledger):
    c, t = client(err(status, type_, f"bad key {KEY}"), ledger=ledger)
    with pytest.raises(cls) as e:
        c.generate_text("s", "u")
    assert len(t.requests) == 1 and ledger.total() == 0
    shown = "".join(traceback.format_exception(e.value)) + repr(e.value) + repr(vars(e.value))
    assert KEY not in shown
    assert e.value.__context__ is None and e.value.__cause__ is None
    assert any("가" <= ch <= "힣" for ch in str(e.value))


def test_credit_error_has_specific_guidance():
    c, _ = client(err(400, "invalid_request_error", "Your credit balance is too low to access the API"))
    with pytest.raises(PermissionDeniedError, match="크레딧"):
        c.generate_text("s", "u")


def test_connect_failure_is_network_error_and_free(ledger):
    c, t = client(httpx2.ConnectError("no route"), ledger=ledger)
    with pytest.raises(NetworkError, match="네트워크"):
        c.generate_text("s", "u")
    assert len(t.requests) == 4 and ledger.total() == 0


def test_read_timeout_keeps_worst_case_charge(ledger):
    c, _ = client(httpx2.ReadTimeout("slow"), ledger=ledger)
    with pytest.raises(NetworkError):
        c.generate_text("s", "u")
    assert ledger.total() > 0  # 서버가 처리했을 수 있으므로 최악값으로 잡는다


@pytest.mark.parametrize("resp", [
    lambda _r: httpx2.Response(200, text="<html>", headers={"content-type": "text/html"}),
    lambda _r: httpx2.Response(200, text="{bad", headers={"content-type": "application/json"}),
    lambda _r: httpx2.Response(200, json={"hello": 1}),
    lambda _r: httpx2.Response(200, json=[]),
])
def test_malformed_200_body_is_typed(resp, ledger):
    c, _ = client(resp, ledger=ledger)
    with pytest.raises(LLMError):
        c.generate_text("s", "u")
    assert ledger.total() > 0


# ---------- 정지 사유·본문 ----------
@pytest.mark.parametrize("stop,cls", [("refusal", RefusalError), ("max_tokens", MaxTokensError),
                                      ("model_context_window_exceeded", MaxTokensError), ("pause_turn", LLMError)])
@pytest.mark.parametrize("method", ["json", "text", "tools"])
def test_bad_stop_reasons(stop, cls, method, ledger):
    c, t = client(msg('{"score": 1, "reason": "x"}', stop=stop), ledger=ledger)
    with pytest.raises(cls) as e:
        {"json": lambda: c.generate_json("s", "u", Out), "text": lambda: c.generate_text("s", "u"),
         "tools": lambda: c.run_tools("s", "u", {"find": FIND})}[method]()
    assert len(t.requests) == 1 and ledger.total() > 0 and e.value.usage.output_tokens == 50


@pytest.mark.parametrize("bad", ["{not json", '{"score": 7, "reason": "x"}', '[]'])
def test_broken_json_one_retry_then_error(bad, ledger):
    c, t = client(msg(bad), ledger=ledger)
    with pytest.raises(InvalidJSONError) as e:
        c.generate_json("s", "u", Out)
    assert len(t.requests) == 2
    assert e.value.usage.input_tokens == 200 and ledger.total() == pytest.approx(e.value.usage.cost_usd)


def test_broken_json_then_ok_sums_usage():
    c, _ = client(msg("{"), msg('{"score": 1, "reason": "x"}'))
    out, usage = c.generate_json("s", "u", Out)
    assert out.score == 1 and usage.output_tokens == 100


@pytest.mark.parametrize("content", [[], [{"type": "text", "text": "  "}], [{"type": "thinking", "thinking": "", "signature": "x"}]])
def test_empty_response_one_retry_then_error(content):
    for call in (lambda c: c.generate_json("s", "u", Out), lambda c: c.generate_text("s", "u")):
        c, t = client(msg(content=content))
        with pytest.raises(EmptyResponseError):
            call(c)
        assert len(t.requests) == 2


def test_thinking_block_before_text_is_ignored():
    c, _ = client(msg(content=[{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "답"}]))
    assert c.generate_text("s", "u")[0] == "답"


# ---------- 도구 ----------
class FindArgs(BaseModel):
    query: str = Field(description="검색어")


FIND = ToolSpec(description="찾기", params=FindArgs, handler=lambda a: f"결과:{a.query}")


def tool_msg(*calls, n=0):
    content = [{"type": "thinking", "thinking": "", "signature": f"sig{n}"}]
    content += [{"type": "tool_use", "id": f"tu_{n}_{i}", "name": name, "input": inp} for i, (name, inp) in enumerate(calls)]
    return msg(content=content, stop="tool_use")


def test_tool_loop_echoes_content_and_sums_usage():
    c, t = client(tool_msg(("find", {"query": "a"}), ("find", {"query": "b"})), msg("끝"))
    r = c.run_tools("s", "u", {"find": FIND})
    assert r.final_text == "끝" and [x.output for x in r.calls] == ["결과:a", "결과:b"]
    assert r.usage.input_tokens == 200
    b0, b1 = t.bodies
    assert b0["tool_choice"] == {"type": "auto"} and b0["tools"][0]["strict"] is True
    assert b0["tools"][0]["input_schema"]["additionalProperties"] is False
    assert b1["messages"][1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig0"}
    results = b1["messages"][2]["content"]
    assert len(b1["messages"]) == 3 and [x["tool_use_id"] for x in results] == ["tu_0_0", "tu_0_1"]


def test_tool_call_limit_stops_tools():
    c, t = client(*[tool_msg(("find", {"query": str(i)}), n=i) for i in range(2)],
                  tool_msg(("find", {"query": "2"}), ("find", {"query": "3"}), n=2), msg("끝"))
    ran = []
    spec = ToolSpec("찾기", FindArgs, lambda a: ran.append(a.query) or "ok")
    r = c.run_tools("s", "u", {"find": spec}, max_calls=3)
    assert ran == ["0", "1", "2"] and r.final_text == "끝" and len(r.calls) == 3
    assert t.bodies[-1]["tool_choice"] == {"type": "none"}
    assert t.bodies[-1]["messages"][-1]["content"][1]["is_error"] is True


def test_tool_loop_is_bounded_even_if_model_keeps_calling():
    c, t = client(tool_msg(("find", {"query": "x"})))
    with pytest.raises(LLMError):
        c.run_tools("s", "u", {"find": FIND}, max_calls=2)
    assert len(t.requests) <= 4


def test_bad_tool_input_unknown_tool_and_handler_error_become_error_results():
    def boom(_a):
        raise RuntimeError(f"secret {KEY}")
    c, t = client(tool_msg(("find", {"q": 1}), ("nope", {}), ("boom", {"query": "x"})), msg("끝"))
    r = c.run_tools("s", "u", {"find": FIND, "boom": ToolSpec("b", FindArgs, boom)})
    res = t.bodies[1]["messages"][2]["content"]
    assert all(x["is_error"] for x in res) and all(x.is_error for x in r.calls)
    assert KEY not in json.dumps(res)


def test_tool_loop_failure_midway_carries_earlier_usage():
    c, _ = client(tool_msg(("find", {"query": "x"})), err(401, "authentication_error"))
    with pytest.raises(AuthError) as e:
        c.run_tools("s", "u", {"find": FIND})
    assert e.value.usage.input_tokens == 100


# ---------- 스트리밍 ----------
def sse(*events):
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return lambda _r: httpx2.Response(200, text=body, headers={"content-type": "text/event-stream"})


def stream_events(texts=("안", "녕"), stop="end_turn", tail=True):
    ev = [{"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
           "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}},
          {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}]
    ev += [{"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}} for t in texts]
    if tail:
        ev += [{"type": "content_block_stop", "index": 0},
               {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 20}},
               {"type": "message_stop"}]
    return ev


def test_stream_text(ledger):
    c, _ = client(sse(*stream_events()), ledger=ledger)
    assert list(c.stream_text("s", "u")) == ["안", "녕"]
    assert ledger.total() == pytest.approx((10 * 2 + 20 * 10) / 1e6)


@pytest.mark.parametrize("stop,cls", [("refusal", RefusalError), ("max_tokens", MaxTokensError)])
def test_stream_stop_reasons(stop, cls):
    c, _ = client(sse(*stream_events(stop=stop)))
    with pytest.raises(cls):
        list(c.stream_text("s", "u"))


def test_stream_empty():
    c, _ = client(sse(*stream_events(texts=())))
    with pytest.raises(EmptyResponseError):
        list(c.stream_text("s", "u"))


def test_stream_truncated_is_error_and_charged(ledger):
    c, _ = client(sse(*stream_events(tail=False)), ledger=ledger)
    with pytest.raises(LLMError):
        list(c.stream_text("s", "u"))
    assert ledger.total() > 0


def test_stream_error_event_and_http_error(ledger):
    c, _ = client(sse(*stream_events(tail=False), {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}), ledger=ledger)
    with pytest.raises(OverloadedError):
        list(c.stream_text("s", "u"))
    assert ledger.total() > 0
    c, _ = client(err(401, "authentication_error"))
    with pytest.raises(AuthError):
        list(c.stream_text("s", "u"))


def test_stream_abandoned_is_charged(ledger):
    c, _ = client(sse(*stream_events()), ledger=ledger)
    it = c.stream_text("s", "u")
    next(it)
    it.close()
    assert ledger.total() > 0


# ---------- lab0 ----------
def test_lab0_bad_key_has_no_traceback(monkeypatch, capsys):
    import lab0_context_taste as lab0
    monkeypatch.setattr(lab0, "has_key", lambda: True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk ant bad")
    lab0.main()
    assert "키" in capsys.readouterr().out


# ---------- Fix round 1 ----------
def worst_of(monkeypatch):
    seen = []
    orig = Ledger.reserve

    def spy(self, model, usd, *rest):
        seen.append(usd)
        return orig(self, model, usd, *rest)
    monkeypatch.setattr(Ledger, "reserve", spy)
    return seen


T = httpx2.ReadTimeout("slow")


@pytest.mark.parametrize("script,cls,n", [
    ((T, T, T, err(429, "rate_limit_error")), RateLimitError, 3),
    ((T, T, T, err(400, "invalid_request_error")), BadRequestError, 3),
    ((T, T, T, httpx2.ConnectError("x")), NetworkError, 3),
    ((T, T, T, T), NetworkError, 4),
    ((T, err(401, "authentication_error")), AuthError, 1),
    ((httpx2.ConnectError("x"), httpx2.RemoteProtocolError("cut"), err(400)), BadRequestError, 1),
    ((err(504), err(529, "overloaded_error"), err(400)), BadRequestError, 1),  # 504는 처리됐을 수 있음
    ((T, httpx2.Response(200, json={"hello": 1})), LLMError, 2),
])
def test_ambiguous_attempts_are_all_charged(script, cls, n, ledger, monkeypatch):
    seen = worst_of(monkeypatch)
    c, t = client(*script, ledger=ledger)
    with pytest.raises(cls) as e:
        c.generate_text("s", "u")
    assert len(t.requests) == len(script)
    assert ledger.total() == pytest.approx(seen[0] * n)
    assert e.value.usage.cost_usd == pytest.approx(seen[0] * n)


@pytest.mark.parametrize("k", [1, 3])
def test_timeout_then_success_charges_both(k, ledger, monkeypatch):
    seen = worst_of(monkeypatch)
    c, t = client(*[T] * k, msg("ok"), ledger=ledger)
    text, usage = c.generate_text("s", "u")
    actual = (100 * 2 + 50 * 10) / 1e6
    assert text == "ok" and len(t.requests) == k + 1
    assert ledger.total() == pytest.approx(seen[0] * k + actual) == usage.cost_usd


def test_cap_respected_with_ambiguous_attempts(tmp_path, monkeypatch):
    seen = worst_of(monkeypatch)
    c, _ = client(msg(), ledger=Ledger(tmp_path / "probe.jsonl"))
    c.generate_text("s", "u")
    led = Ledger(tmp_path / "l.jsonl", max_run=seen[0] * 2.5)
    c, t = client(T, ledger=led)
    with pytest.raises(BudgetExceededError):
        c.generate_text("s", "u")
    assert len(t.requests) == 2 and led.total() == pytest.approx(seen[0] * 2)


def test_stream_timeouts_then_error_and_success(ledger, monkeypatch):
    seen = worst_of(monkeypatch)
    c, _ = client(T, T, err(400), ledger=ledger)
    with pytest.raises(BadRequestError):
        list(c.stream_text("s", "u"))
    assert ledger.total() == pytest.approx(seen[0] * 2)
    c, _ = client(T, sse(*stream_events()), ledger=ledger)
    assert list(c.stream_text("s", "u")) == ["안", "녕"]
    assert ledger.total() == pytest.approx(seen[0] * 3 + (10 * 2 + 20 * 10) / 1e6)


def test_body_read_failure_is_ambiguous(ledger, monkeypatch):
    class Cut(httpx2.SyncByteStream):
        def __iter__(self):
            yield b'{"id":'
            raise httpx2.ReadError("cut")
    seen = worst_of(monkeypatch)
    c, t = client(lambda _r: httpx2.Response(200, stream=Cut(), headers={"content-type": "application/json"}), ledger=ledger)
    with pytest.raises(NetworkError):
        c.generate_text("s", "u")
    assert ledger.total() == pytest.approx(seen[0] * len(t.requests))


BAD_USAGE = [None, {}, {"input_tokens": None, "output_tokens": None}, {"input_tokens": 10}, {"input_tokens": -5, "output_tokens": 1},
             {"input_tokens": 10, "output_tokens": -10**9}, {"input_tokens": "10", "output_tokens": 1}, {"input_tokens": True, "output_tokens": 1},
             {"input_tokens": 1.5, "output_tokens": 1}, {"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": -9},
             {"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": "x"}, "garbage", []]


@pytest.mark.parametrize("usage", BAD_USAGE)
def test_bad_usage_settles_worst_case(usage, ledger, monkeypatch):
    seen = worst_of(monkeypatch)
    body = json.loads(msg()(None).content)
    body["usage"] = usage
    c, _ = client(lambda _r: httpx2.Response(200, json=body), ledger=ledger)
    with pytest.raises(LLMError, match="사용량"):
        c.generate_text("s", "u")
    assert ledger.total() == pytest.approx(seen[0])


def test_null_cache_fields_are_fine(ledger):
    c, _ = client(msg(usage={"input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": None,
                             "cache_creation_input_tokens": None}), ledger=ledger)
    assert c.generate_text("s", "u")[1].cost_usd == pytest.approx(12e-6)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), "1", None, True])
def test_ledger_refuses_bad_costs_without_writing(bad, ledger):
    cid = ledger.reserve("m", 0.5)
    for call in (lambda: ledger.settle(cid, bad), lambda: ledger.reserve("m", bad)):
        with pytest.raises(LedgerError):
            call()
    assert ledger.total() == pytest.approx(0.5)


def test_fatal_errors_from_tool_handlers_are_raised():
    def spend(_a):
        raise BudgetExceededError("상한")
    c, t = client(tool_msg(("find", {"query": "x"})), msg("끝"))
    with pytest.raises(BudgetExceededError) as e:
        c.run_tools("s", "u", {"find": ToolSpec("d", FindArgs, spend)})
    assert len(t.requests) == 1 and e.value.usage.input_tokens == 100


def test_validator_type_error_becomes_tool_error():
    class P(BaseModel):
        query: str

        @field_validator("query")
        @classmethod
        def check(cls, v):
            raise TypeError("내부")
    c, _ = client(tool_msg(("find", {"query": "x"})), msg("끝"))
    r = c.run_tools("s", "u", {"find": ToolSpec("d", P, lambda a: "x")})
    assert r.calls[0].is_error and "내부" not in r.calls[0].output


def test_real_sockets_are_blocked():
    import socket
    with pytest.raises(OSError, match="금지"):
        socket.create_connection(("api.anthropic.com", 443), timeout=1)
    with pytest.raises(OSError, match="금지"):
        socket.create_connection(("93.184.216.34", 80), timeout=1)


# ---------- Fix round 2 ----------
IMPOSSIBLE = [{"input_tokens": 10**7, "output_tokens": 1}, {"input_tokens": 10, "output_tokens": 10**6},
              {"input_tokens": 10**400, "output_tokens": 1}, {"input_tokens": 10, "output_tokens": 0}]


@pytest.mark.parametrize("usage", IMPOSSIBLE)
def test_impossible_usage_settles_worst_case(usage, ledger, monkeypatch):
    seen = worst_of(monkeypatch)
    c, _ = client(msg(usage=usage), ledger=ledger)
    with pytest.raises(LLMError, match="사용량"):
        c.generate_text("s", "u")
    assert ledger.total() == pytest.approx(seen[0])


def test_zero_output_is_allowed_only_for_empty_answer(ledger):
    c, _ = client(msg(content=[], usage={"input_tokens": 5, "output_tokens": 0}), ledger=ledger)
    with pytest.raises(EmptyResponseError):
        c.generate_text("s", "u")


def test_stream_impossible_usage_settles_worst_case(ledger, monkeypatch):
    seen = worst_of(monkeypatch)
    events = stream_events()
    events[-2]["usage"]["output_tokens"] = 10**6
    c, _ = client(sse(*events), ledger=ledger)
    with pytest.raises(LLMError, match="사용량"):
        list(c.stream_text("s", "u"))
    assert ledger.total() == pytest.approx(seen[0])
    events = stream_events()
    events[0]["message"]["usage"]["output_tokens"] = events[-2]["usage"]["output_tokens"] = 0
    c, _ = client(sse(*events), ledger=ledger)
    with pytest.raises(LLMError, match="사용량"):
        list(c.stream_text("s", "u"))


def test_anthropic_is_pinned_to_installed_version():
    import tomllib
    from pathlib import Path
    root = Path(lc.__file__).parent.parent
    deps = tomllib.loads((root / "pyproject.toml").read_text())["project"]["dependencies"]
    locked = next(p["version"] for p in tomllib.loads((root / "uv.lock").read_text())["package"] if p["name"] == "anthropic")
    assert f"anthropic=={locked}" in deps and locked == anthropic.__version__
