"""모든 테스트 공통: 실제 키·비용 장부를 쓰지 않고, 네트워크 없이 돈다."""
import pytest


@pytest.fixture(autouse=True)
def _isolated_llm(tmp_path, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_MODEL", "CLAUDE_JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    import llm.client
    import llm.ledger
    monkeypatch.setattr(llm.client, "ENV_PATH", tmp_path / "no.env")
    monkeypatch.setattr(llm.ledger, "DEFAULT_PATH", tmp_path / "ledger.jsonl")
