from __future__ import annotations

import json
import hashlib
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from .models import UsageCost


class LLMError(RuntimeError):
    pass


_LEDGER_LOCK = threading.Lock()


@dataclass(frozen=True)
class LLMResponse:
    payload: dict[str, Any]
    model: str
    usage: UsageCost


class JSONClient(Protocol):
    model: str

    def complete_json(self, messages: list[dict[str, str]]) -> LLMResponse:
        ...


class OpenAICompatibleJSONClient:
    """Small provider-neutral client for JSON chat completions.

    API keys are read only from the configured environment variable.
    """

    def __init__(self, config: dict[str, Any]):
        load_dotenv(config.get("env_file"))
        api_key_env = str(config.get("api_key_env", "DEEPSEEK_API_KEY"))
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise LLMError(f"Missing API key environment variable: {api_key_env}")
        self.api_key = api_key
        self.base_url = str(config.get("base_url", "https://api.deepseek.com")).rstrip("/")
        self.model = str(config["model"])
        self.temperature = float(config.get("temperature", 0.2))
        self.max_tokens = int(config.get("max_tokens", 2000))
        # A normal generation is allowed its full configured budget.  These
        # values apply only after the provider has already returned malformed
        # JSON (usually an output that ran to the completion limit).
        self.max_json_retries = int(config.get("max_json_retries", 2))
        self.repair_max_tokens = int(
            config.get("repair_max_tokens", min(self.max_tokens, 4000))
        )
        if self.max_json_retries < 0:
            raise LLMError("max_json_retries must be non-negative")
        if self.repair_max_tokens <= 0:
            raise LLMError("repair_max_tokens must be positive")
        self.timeout_seconds = int(config.get("timeout_seconds", 120))
        self.max_request_retries = int(
            config.get("max_request_retries", 0)
        )
        self.request_retry_backoff_seconds = float(
            config.get("request_retry_backoff_seconds", 1.0)
        )
        if self.max_request_retries < 0:
            raise LLMError("max_request_retries must be non-negative")
        self.extra_body = dict(config.get("extra_body", {}))
        self.usage_context = {
            str(key): str(value)
            for key, value in dict(config.get("usage_context", {})).items()
        }
        ledger_path = config.get("usage_ledger_path")
        self.usage_ledger_path = (
            Path(str(ledger_path)).expanduser() if ledger_path else None
        )

    def complete_json(self, messages: list[dict[str, str]]) -> LLMResponse:
        total_usage = UsageCost()
        last_parse_error: LLMError | None = None
        for attempt in range(self.max_json_retries + 1):
            request_messages = (
                messages if attempt == 0 else _json_recovery_messages(messages)
            )
            max_tokens = self.max_tokens if attempt == 0 else self.repair_max_tokens
            content, response_model, usage = self._complete_content(
                request_messages, max_tokens=max_tokens
            )
            total_usage.add(usage)
            try:
                payload = _parse_json_object(content)
            except LLMError as exc:
                last_parse_error = exc
                continue
            return LLMResponse(
                payload=payload,
                model=response_model,
                usage=total_usage,
            )
        error = last_parse_error or LLMError("Failed to obtain valid JSON")
        error.usage = total_usage
        raise error

    def _complete_content(
        self, messages: list[dict[str, str]], *, max_tokens: int | None = None
    ) -> tuple[str, str, UsageCost]:
        request_body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
            "response_format": {"type": "json_object"},
            **self.extra_body,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(request_body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        started = time.monotonic()
        attempts = 0
        while True:
            attempts += 1
            try:
                with urllib.request.urlopen(
                    request, timeout=self.timeout_seconds
                ) as response:
                    body = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                retryable = exc.code in {429, 500, 502, 503, 504}
                if retryable and attempts <= self.max_request_retries:
                    time.sleep(
                        self.request_retry_backoff_seconds
                        * 2 ** (attempts - 1)
                    )
                    continue
                detail = exc.read().decode("utf-8", errors="replace")
                self._append_failed_usage_ledger(
                    messages=messages,
                    attempts=attempts,
                    latency_ms=round(
                        (time.monotonic() - started) * 1000
                    ),
                    error_type=f"HTTP{exc.code}",
                )
                raise LLMError(
                    f"Provider returned HTTP {exc.code}: {detail[:1000]}"
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                if attempts <= self.max_request_retries:
                    time.sleep(
                        self.request_retry_backoff_seconds
                        * 2 ** (attempts - 1)
                    )
                    continue
                self._append_failed_usage_ledger(
                    messages=messages,
                    attempts=attempts,
                    latency_ms=round(
                        (time.monotonic() - started) * 1000
                    ),
                    error_type=type(exc).__name__,
                )
                raise LLMError(f"Provider request failed: {exc}") from exc
        latency_ms = round((time.monotonic() - started) * 1000)
        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("Unexpected provider response shape") from exc
        usage = dict(body.get("usage", {}))
        response_model = str(body.get("model", self.model))
        usage_cost = UsageCost(
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            calls=attempts,
            latency_ms=latency_ms,
        )
        self._append_usage_ledger(
            messages=messages,
            content=str(content),
            response_model=response_model,
            usage=usage_cost,
        )
        return str(content), response_model, usage_cost

    def _append_usage_ledger(
        self,
        *,
        messages: list[dict[str, str]],
        content: str,
        response_model: str,
        usage: UsageCost,
    ) -> None:
        if self.usage_ledger_path is None:
            return
        canonical_prompt = json.dumps(
            messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        first_system = next(
            (
                message.get("content", "")
                for message in messages
                if message.get("role") == "system"
            ),
            "",
        )
        row = {
            "call_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "configured_model": self.model,
            "response_model": response_model,
            "purpose": str(first_system).split(":", 1)[0][:80],
            "prompt_sha256": hashlib.sha256(
                canonical_prompt.encode("utf-8")
            ).hexdigest(),
            "prompt_chars": len(canonical_prompt),
            "response_chars": len(content),
            "status": "success",
            "context": self.usage_context,
            "usage": usage.to_dict(),
        }
        self._write_usage_row(row)

    def _append_failed_usage_ledger(
        self,
        *,
        messages: list[dict[str, str]],
        attempts: int,
        latency_ms: int,
        error_type: str,
    ) -> None:
        if self.usage_ledger_path is None:
            return
        canonical_prompt = json.dumps(
            messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        first_system = next(
            (
                message.get("content", "")
                for message in messages
                if message.get("role") == "system"
            ),
            "",
        )
        row = {
            "call_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "configured_model": self.model,
            "response_model": "",
            "purpose": str(first_system).split(":", 1)[0][:80],
            "prompt_sha256": hashlib.sha256(
                canonical_prompt.encode("utf-8")
            ).hexdigest(),
            "prompt_chars": len(canonical_prompt),
            "response_chars": 0,
            "status": "failed",
            "error_type": error_type,
            "context": self.usage_context,
            "usage": UsageCost(
                calls=attempts,
                latency_ms=latency_ms,
            ).to_dict(),
        }
        self._write_usage_row(row)

    def _write_usage_row(self, row: dict[str, Any]) -> None:
        if self.usage_ledger_path is None:
            return
        with _LEDGER_LOCK:
            self.usage_ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.usage_ledger_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
                handle.write("\n")


def load_dotenv(env_file: str | None = None) -> Path | None:
    path = _find_env_file(env_file)
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)
    return path


def _find_env_file(env_file: str | None) -> Path | None:
    if env_file:
        requested = Path(env_file).expanduser()
        candidates = [requested] if requested.is_absolute() else [Path.cwd() / requested]
    else:
        candidates = [parent / ".env" for parent in [Path.cwd(), *Path.cwd().parents]]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


class SequenceJSONClient:
    """Deterministic client for tests and pipeline smoke runs."""

    model = "sequence-mock"

    def __init__(self, payloads: list[dict[str, Any]]):
        self._payloads = list(payloads)
        self._index = 0

    def complete_json(self, messages: list[dict[str, str]]) -> LLMResponse:
        if self._index >= len(self._payloads):
            raise LLMError("SequenceJSONClient has no response left")
        payload = self._payloads[self._index]
        self._index += 1
        prompt_chars = sum(len(message.get("content", "")) for message in messages)
        completion_chars = len(json.dumps(payload, ensure_ascii=False))
        return LLMResponse(
            payload=payload,
            model=self.model,
            usage=UsageCost(
                prompt_tokens=max(1, prompt_chars // 4),
                completion_tokens=max(1, completion_chars // 4),
                calls=1,
                latency_ms=0,
            ),
        )


def _parse_json_object(content: str) -> dict[str, Any]:
    stripped = str(content).strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines)
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model output is not valid JSON: {stripped[:500]}") from exc
    if not isinstance(value, dict):
        raise LLMError("Model output must be a JSON object")
    return value


def _json_recovery_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Request a compact schema-preserving re-emission after malformed JSON.

    Deliberately do not paste the malformed response back into the prompt: it
    can be very long, incomplete, and tends to make a second completion repeat
    the same runaway pattern.  The original messages still contain the full
    contract and schema, so no task semantics are removed.
    """
    return [
        *messages,
        {
            "role": "user",
            "content": (
                "FORMAT_RECOVERY：上一条输出无法解析为完整 JSON。请基于以上完整"
                "合同和 schema 从头重新生成，不要引用或续写上一条。必须保留所有"
                "要求的字段与数学/教育语义，只输出一个完整 JSON object，不要 Markdown。"
                "为避免再次截断，请让题干、各选项、解析和 metadata.thought 简洁；"
                "不得用省略号替代必要内容。"
            ),
        },
    ]
