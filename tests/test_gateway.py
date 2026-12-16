"""Parser, pricing, transport failures and cache tests. No simulated model calls."""

import httpx
import pytest

from src.llm_client import Gateway, parse_ranking, price
from src.remote import RemoteError, cached, request


@pytest.mark.parametrize(
    "raw",
    [
        '{"ranking":["x","x"]}',
        '{"ranking":["y"]}',
        '{"ranking":["z","x"]}',
        '{"ranking":"x"}',
        "[]",
        "null",
        "invalid",
    ],
)
def test_reject_invalid(raw):
    with pytest.raises(ValueError):
        parse_ranking(raw, ["x", "y"])


def test_valid_permutation_and_abstain():
    assert parse_ranking('{"ranking":["y","x"]}', ["x", "y"]) == ["y", "x"]
    assert parse_ranking('{"ranking":[]}', ["x"]) == []


def test_unknown_spend():
    assert price("m", {}, (1, 2)) is None
    assert price(
        "m", {"prompt_tokens": 500, "completion_tokens": 100}, (1, 2)
    ) == pytest.approx(0.0007)


def test_host(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UMN_BASE_URL", "https://example.org")
    with pytest.raises(ValueError):
        Gateway()


def test_local_without_key(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UMN_API_KEY", "")
    monkeypatch.delenv("UMN_BASE_URL", raising=False)
    gw = Gateway()
    assert gw.rerank("", [])[0] == []
    with pytest.raises(RemoteError):
        gw.post("/chat/completions", {})


def test_timeout_is_bounded(monkeypatch):
    monkeypatch.setattr("src.remote.time.sleep", lambda _: None)

    def timeout(_):
        raise httpx.ReadTimeout("private fields must not reach logs")

    with httpx.Client(transport=httpx.MockTransport(timeout)) as client:
        with pytest.raises(RemoteError) as exc:
            request(client, "GET", "https://example.invalid", retries=2)
    assert exc.value.meta["attempts"] == 3
    assert str(exc.value) == "ReadTimeout"


def test_cache(tmp_path):
    def computation():
        return 6 * 7, dict(attempts=1, estimated_usd=None)

    assert cached("a", computation, tmp_path)[0] == 42
    value, meta = cached("a", lambda: pytest.fail("cache miss"), tmp_path)
    assert (
        value == 42
        and meta["cached"]
        and meta["attempts"] == 0
        and meta["estimated_usd"] == 0
    )
    assert not cached("b", computation, tmp_path)[1]["cached"]
