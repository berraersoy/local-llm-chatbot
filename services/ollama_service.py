"""HTTP client for interacting with a local Ollama runtime via Python requests."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

import requests

from config import (
    OLLAMA_BASE_URL,
    OLLAMA_CHAT_READ_TIMEOUT,
    OLLAMA_CONNECT_TIMEOUT,
    OLLAMA_HEALTH_TIMEOUT,
    PREFERRED_MODEL_PREFIXES,
)


class OllamaError(Exception):
    """Base exception for all local Ollama communication issues."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server is unreachable or not running."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when the requested model is not installed in Ollama."""


class OllamaTimeoutError(OllamaError):
    """Raised when Ollama does not respond within the configured timeout."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an unexpected status or malformed payload."""


@dataclass(frozen=True)
class LocalModelInfo:
    """Metadata describing a model installed locally in Ollama."""

    name: str
    size_bytes: int
    modified_at: str
    family: str
    parameter_size: str
    quantization_level: str
    digest: str = ""

    @property
    def size_gb(self) -> float:
        """Model file size on disk in gigabytes (decimal GB = 1e9 or binary GiB = 1024**3)."""
        return self.size_bytes / (1024**3)


@dataclass(frozen=True)
class OllamaHealth:
    """Runtime status snapshot for local Ollama installation and server."""

    cli_installed: bool
    cli_path: Optional[str]
    server_running: bool
    version: Optional[str]
    base_url: str
    error_message: Optional[str] = None


@dataclass(frozen=True)
class GenerationResult:
    """Full response and timing metadata from a non-streaming /api/chat call."""

    content: str
    model: str
    wall_time_seconds: float
    eval_count: Optional[int] = None
    eval_duration_ns: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    prompt_eval_duration_ns: Optional[int] = None
    load_duration_ns: Optional[int] = None
    total_duration_ns: Optional[int] = None


def detect_ollama_cli() -> tuple[bool, Optional[str]]:
    """Detect whether the `ollama` binary is installed on this computer."""
    found = shutil.which("ollama")
    if found:
        return True, found

    common_paths = [
        Path("/opt/homebrew/bin/ollama"),
        Path("/usr/local/bin/ollama"),
        Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        Path("/usr/bin/ollama"),
    ]
    for candidate in common_paths:
        if candidate.is_file():
            return True, str(candidate)

    return False, None


def _sort_models(models: list[LocalModelInfo]) -> list[LocalModelInfo]:
    """Order preferred open-source model families first, then alphabetically."""

    def rank(item: LocalModelInfo) -> tuple[int, str]:
        lowered = item.name.lower()
        for idx, prefix in enumerate(PREFERRED_MODEL_PREFIXES):
            if lowered.startswith(prefix):
                return (idx, lowered)
        return (len(PREFERRED_MODEL_PREFIXES), lowered)

    return sorted(models, key=rank)


class OllamaService:
    """Communicates exclusively with the local Ollama REST API using `requests`."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._session = session or requests.Session()

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def check_health(self) -> OllamaHealth:
        """Check whether Ollama is installed locally and whether its server responds."""
        cli_installed, cli_path = detect_ollama_cli()

        try:
            resp = self._session.get(
                self._url("/api/version"),
                timeout=(OLLAMA_HEALTH_TIMEOUT, OLLAMA_HEALTH_TIMEOUT),
            )
            if resp.status_code == 200:
                version = None
                try:
                    version = resp.json().get("version")
                except ValueError:
                    version = None
                return OllamaHealth(
                    cli_installed=cli_installed,
                    cli_path=cli_path,
                    server_running=True,
                    version=version,
                    base_url=self.base_url,
                    error_message=None,
                )

            # Fallback probe for older Ollama builds without /api/version
            tags_resp = self._session.get(
                self._url("/api/tags"),
                timeout=(OLLAMA_HEALTH_TIMEOUT, OLLAMA_HEALTH_TIMEOUT),
            )
            if tags_resp.status_code == 200:
                return OllamaHealth(
                    cli_installed=cli_installed,
                    cli_path=cli_path,
                    server_running=True,
                    version=None,
                    base_url=self.base_url,
                    error_message=None,
                )

            return OllamaHealth(
                cli_installed=cli_installed,
                cli_path=cli_path,
                server_running=False,
                version=None,
                base_url=self.base_url,
                error_message=f"Ollama returned unexpected HTTP status {resp.status_code}.",
            )
        except requests.ConnectionError:
            hint = (
                "Ollama is installed, but the local Ollama server is not running. "
                "Start it with `ollama serve` or launch the Ollama app."
                if cli_installed
                else "Ollama was not detected on this machine and no server responded at "
                f"{self.base_url}."
            )
            return OllamaHealth(
                cli_installed=cli_installed,
                cli_path=cli_path,
                server_running=False,
                version=None,
                base_url=self.base_url,
                error_message=hint,
            )
        except requests.Timeout:
            return OllamaHealth(
                cli_installed=cli_installed,
                cli_path=cli_path,
                server_running=False,
                version=None,
                base_url=self.base_url,
                error_message=f"Timed out connecting to local Ollama server at {self.base_url}.",
            )
        except requests.RequestException as exc:
            return OllamaHealth(
                cli_installed=cli_installed,
                cli_path=cli_path,
                server_running=False,
                version=None,
                base_url=self.base_url,
                error_message=f"Failed to check local Ollama status: {exc}",
            )

    def list_models(self) -> list[LocalModelInfo]:
        """Retrieve the list of locally installed models from Ollama (`GET /api/tags`)."""
        try:
            response = self._session.get(
                self._url("/api/tags"),
                timeout=(OLLAMA_CONNECT_TIMEOUT, OLLAMA_HEALTH_TIMEOUT * 3),
            )
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Cannot connect to local Ollama server at {self.base_url}. "
                "Make sure Ollama is running (`ollama serve`)."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError(
                "Timed out while retrieving the list of local models from Ollama."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaResponseError(
                f"Error communicating with local Ollama server: {exc}"
            ) from exc

        if response.status_code != 200:
            raise OllamaResponseError(
                f"Ollama returned HTTP {response.status_code} while listing models."
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaResponseError(
                "Received invalid JSON from Ollama `/api/tags`."
            ) from exc

        raw_models = payload.get("models", [])
        if not isinstance(raw_models, list):
            raise OllamaResponseError("Unexpected `/api/tags` payload structure from Ollama.")

        parsed: list[LocalModelInfo] = []
        for entry in raw_models:
            if not isinstance(entry, dict) or not entry.get("name"):
                continue
            details = entry.get("details") or {}
            parsed.append(
                LocalModelInfo(
                    name=str(entry["name"]),
                    size_bytes=int(entry.get("size") or 0),
                    modified_at=str(entry.get("modified_at") or ""),
                    family=str(details.get("family") or "unknown"),
                    parameter_size=str(details.get("parameter_size") or "—"),
                    quantization_level=str(details.get("quantization_level") or "—"),
                    digest=str(entry.get("digest") or ""),
                )
            )

        return _sort_models(parsed)

    @staticmethod
    def _build_chat_payload(
        model: str,
        messages: list[dict[str, str]],
        stream: bool,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> dict[str, Any]:
        assembled: list[dict[str, str]] = []
        if system_prompt and system_prompt.strip():
            assembled.append({"role": "system", "content": system_prompt.strip()})
        assembled.extend(messages)

        payload: dict[str, Any] = {
            "model": model,
            "messages": assembled,
            "stream": stream,
        }
        if temperature is not None:
            payload["options"] = {"temperature": temperature}
        return payload

    @staticmethod
    def _raise_for_api_error(status_code: int, body_text: str, model: str) -> None:
        detail = body_text.strip()
        try:
            parsed = json.loads(body_text)
            if isinstance(parsed, dict) and parsed.get("error"):
                detail = str(parsed["error"])
        except ValueError:
            pass

        lowered = detail.lower()
        if status_code == 404 or "not found" in lowered:
            raise OllamaModelNotFoundError(
                f"Model '{model}' is not installed locally in Ollama. "
                f"Download it first with: `ollama pull {model}`."
            )
        raise OllamaResponseError(
            f"Ollama returned HTTP {status_code}: {detail or 'Unknown error'}"
        )

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        read_timeout: float = OLLAMA_CHAT_READ_TIMEOUT,
    ) -> Iterator[str]:
        """Stream assistant tokens from local Ollama (`POST /api/chat` with `stream=True`)."""
        if not model or not model.strip():
            raise OllamaModelNotFoundError("No local model is selected.")

        payload = self._build_chat_payload(
            model=model,
            messages=messages,
            stream=True,
            system_prompt=system_prompt,
            temperature=temperature,
        )

        try:
            response = self._session.post(
                self._url("/api/chat"),
                json=payload,
                stream=True,
                timeout=(OLLAMA_CONNECT_TIMEOUT, read_timeout),
            )
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Lost connection to local Ollama server at {self.base_url}. "
                "Please ensure Ollama is running."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError(
                f"Timed out waiting for '{model}' to start responding ({int(read_timeout)}s limit)."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaResponseError(
                f"Failed to send chat request to local Ollama: {exc}"
            ) from exc

        with response:
            if response.status_code != 200:
                self._raise_for_api_error(response.status_code, response.text, model)

            try:
                for raw_line in response.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    try:
                        chunk = json.loads(raw_line)
                    except ValueError as exc:
                        raise OllamaResponseError(
                            "Received malformed streaming JSON from Ollama."
                        ) from exc

                    if isinstance(chunk, dict) and chunk.get("error"):
                        err_msg = str(chunk["error"])
                        if "not found" in err_msg.lower():
                            raise OllamaModelNotFoundError(
                                f"Model '{model}' was not found locally. Run `ollama pull {model}`."
                            )
                        raise OllamaResponseError(f"Ollama streaming error: {err_msg}")

                    message_obj = chunk.get("message") if isinstance(chunk, dict) else None
                    if isinstance(message_obj, dict):
                        token = message_obj.get("content", "")
                        if token:
                            yield str(token)

                    if isinstance(chunk, dict) and chunk.get("done") is True:
                        break
            except requests.Timeout as exc:
                raise OllamaTimeoutError(
                    f"Generation with '{model}' timed out mid-response."
                ) from exc
            except requests.ConnectionError as exc:
                raise OllamaConnectionError(
                    "Connection to local Ollama dropped while streaming the response."
                ) from exc

    def generate_chat_once(
        self,
        model: str,
        messages: list[dict[str, str]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        read_timeout: float = OLLAMA_CHAT_READ_TIMEOUT,
    ) -> GenerationResult:
        """Generate a complete response in one call and record exact wall-clock + Ollama metrics."""
        if not model or not model.strip():
            raise OllamaModelNotFoundError("No local model is selected.")

        payload = self._build_chat_payload(
            model=model,
            messages=messages,
            stream=False,
            system_prompt=system_prompt,
            temperature=temperature,
        )

        start_time = time.perf_counter()
        try:
            response = self._session.post(
                self._url("/api/chat"),
                json=payload,
                timeout=(OLLAMA_CONNECT_TIMEOUT, read_timeout),
            )
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                f"Cannot connect to local Ollama server at {self.base_url}. "
                "Please ensure Ollama is running."
            ) from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError(
                f"Model '{model}' timed out after {int(read_timeout)} seconds."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaResponseError(
                f"Error communicating with local Ollama: {exc}"
            ) from exc

        wall_time = time.perf_counter() - start_time

        if response.status_code != 200:
            self._raise_for_api_error(response.status_code, response.text, model)

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaResponseError(
                "Received invalid JSON response from Ollama `/api/chat`."
            ) from exc

        if isinstance(data, dict) and data.get("error"):
            err_msg = str(data["error"])
            if "not found" in err_msg.lower():
                raise OllamaModelNotFoundError(
                    f"Model '{model}' is not installed locally. Run `ollama pull {model}`."
                )
            raise OllamaResponseError(f"Ollama error: {err_msg}")

        message_obj = data.get("message") or {}
        content = str(message_obj.get("content") or "")

        return GenerationResult(
            content=content,
            model=str(data.get("model") or model),
            wall_time_seconds=wall_time,
            eval_count=_optional_int(data.get("eval_count")),
            eval_duration_ns=_optional_int(data.get("eval_duration")),
            prompt_eval_count=_optional_int(data.get("prompt_eval_count")),
            prompt_eval_duration_ns=_optional_int(data.get("prompt_eval_duration")),
            load_duration_ns=_optional_int(data.get("load_duration")),
            total_duration_ns=_optional_int(data.get("total_duration")),
        )


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
