"""모든 테스트 공통: 실제 키·비용 장부를 쓰지 않고, 바깥 네트워크 연결을 막는다."""
import socket

import pytest

_connect, _connect_ex, _getaddrinfo = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo
_LOCAL = ("127.0.0.1", "::1", "localhost", None, "")


class NetworkBlocked(OSError):
    """테스트가 바깥 네트워크에 연결하려 함."""


def _guard(original):
    def call(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in _LOCAL:
            raise NetworkBlocked(f"테스트에서 네트워크 연결 금지: {address[0]}")
        return original(sock, address)
    return call


def _guard_dns(host, *args, **kwargs):
    if (host.decode() if isinstance(host, bytes) else host) not in _LOCAL:
        raise NetworkBlocked(f"테스트에서 이름 조회 금지: {host}")
    return _getaddrinfo(host, *args, **kwargs)


@pytest.fixture(autouse=True, scope="session")
def _no_network():
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_OFFLINE", "1")
        mp.setattr(socket.socket, "connect", _guard(_connect))
        mp.setattr(socket.socket, "connect_ex", _guard(_connect_ex))
        mp.setattr(socket, "getaddrinfo", _guard_dns)
        yield


@pytest.fixture(autouse=True)
def _isolated_llm(tmp_path, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_MODEL", "CLAUDE_JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    import llm.client
    import llm.ledger
    monkeypatch.setattr(llm.client, "ENV_PATH", tmp_path / "no.env")
    monkeypatch.setattr(llm.ledger, "DEFAULT_PATH", tmp_path / "ledger.jsonl")
