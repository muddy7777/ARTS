import json
from pathlib import Path

from cat_gap.llm import LLMError, OpenAICompatibleJSONClient, load_dotenv
from cat_gap.models import UsageCost


def test_load_dotenv_supports_export_without_overriding_environment(
    tmp_path: Path, monkeypatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("export test_api_key=from-file\n", encoding="utf-8")
    monkeypatch.setenv("test_api_key", "already-set")
    assert load_dotenv(str(env_file)) == env_file.resolve()
    assert __import__("os").environ["test_api_key"] == "already-set"


def test_usage_ledger_records_call_without_prompt_text(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("ledger_test_key", "secret")
    ledger = tmp_path / "usage.jsonl"
    client = OpenAICompatibleJSONClient(
        {
            "api_key_env": "ledger_test_key",
            "model": "mock-model",
            "usage_ledger_path": str(ledger),
            "usage_context": {
                "method": "cars",
                "item_id": "item-1",
            },
        }
    )
    client._append_usage_ledger(
        messages=[
            {"role": "system", "content": "CAT_FALLBACK_VALIDATOR: test"},
            {"role": "user", "content": "private prompt"},
        ],
        content='{"score":8}',
        response_model="mock-model",
        usage=UsageCost(prompt_tokens=10, completion_tokens=2, calls=1),
    )
    row = json.loads(ledger.read_text(encoding="utf-8"))
    assert row["usage"]["total_tokens"] == 12
    assert row["purpose"] == "CAT_FALLBACK_VALIDATOR"
    assert row["status"] == "success"
    assert row["context"] == {
        "item_id": "item-1",
        "method": "cars",
    }
    assert "private prompt" not in ledger.read_text(encoding="utf-8")


def test_json_recovery_reissues_original_request_without_malformed_content(
    monkeypatch,
) -> None:
    monkeypatch.setenv("recovery_test_key", "secret")
    client = OpenAICompatibleJSONClient(
        {
            "api_key_env": "recovery_test_key",
            "model": "mock-model",
            "max_tokens": 10000,
            "max_json_retries": 1,
            "repair_max_tokens": 4000,
        }
    )
    calls: list[tuple[list[dict[str, str]], int | None]] = []

    def fake_complete(messages, *, max_tokens=None):
        calls.append((messages, max_tokens))
        content = '{"partial":' if len(calls) == 1 else '{"ok": true}'
        return content, "mock-model", UsageCost(calls=1)

    monkeypatch.setattr(client, "_complete_content", fake_complete)
    response = client.complete_json([{"role": "user", "content": "full contract"}])

    assert response.payload == {"ok": True}
    assert response.usage.calls == 2
    assert calls[0][1] == 10000
    assert calls[1][1] == 4000
    recovery_prompt = calls[1][0][-1]["content"]
    assert "FORMAT_RECOVERY" in recovery_prompt
    assert '"partial":' not in recovery_prompt


def test_transient_request_retry_is_bounded_and_counted(
    monkeypatch,
) -> None:
    monkeypatch.setenv("retry_test_key", "secret")
    client = OpenAICompatibleJSONClient(
        {
            "api_key_env": "retry_test_key",
            "model": "mock-model",
            "max_request_retries": 1,
            "request_retry_backoff_seconds": 0,
        }
    )
    attempts = 0

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {"message": {"content": '{"ok": true}'}}
                    ],
                    "model": "mock-model",
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 2,
                    },
                }
            ).encode()

    def fake_urlopen(_request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("transient")
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    response = client.complete_json(
        [{"role": "user", "content": "test"}]
    )
    assert response.payload == {"ok": True}
    assert response.usage.calls == 2
    assert response.usage.total_tokens == 5


def test_terminal_connection_failure_is_retried_and_logged(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("failure_test_key", "secret")
    ledger = tmp_path / "failure_usage.jsonl"
    client = OpenAICompatibleJSONClient(
        {
            "api_key_env": "failure_test_key",
            "model": "mock-model",
            "usage_ledger_path": str(ledger),
            "usage_context": {
                "method": "eqpr",
                "item_id": "item-2",
            },
            "max_request_retries": 1,
            "request_retry_backoff_seconds": 0,
        }
    )
    attempts = 0

    def fail_connection(_request, timeout):
        nonlocal attempts
        attempts += 1
        raise ConnectionResetError("reset")

    monkeypatch.setattr("urllib.request.urlopen", fail_connection)

    try:
        client.complete_json([{"role": "user", "content": "test"}])
    except LLMError as error:
        assert "Provider request failed" in str(error)
    else:
        raise AssertionError("Expected terminal connection failure")

    row = json.loads(ledger.read_text(encoding="utf-8"))
    assert attempts == 2
    assert row["status"] == "failed"
    assert row["error_type"] == "ConnectionResetError"
    assert row["usage"]["calls"] == 2
    assert row["context"]["method"] == "eqpr"
