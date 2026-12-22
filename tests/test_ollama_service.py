"""Isolated unit tests for OllamaService error handling, model listing, and streaming."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
import requests

from services.ollama_service import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaService,
    OllamaTimeoutError,
)


def _mock_response(status_code: int = 200, json_data=None, lines=None, text: str = ""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text or (json.dumps(json_data) if json_data is not None else "")
    resp.json.return_value = json_data
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = None
    if lines is not None:
        resp.iter_lines.return_value = iter(lines)
    return resp


def test_health_offline_when_connection_refused():
    session = MagicMock()
    session.get.side_effect = requests.ConnectionError("Connection refused")

    service = OllamaService(base_url="http://localhost:11434", session=session)
    health = service.check_health()

    assert health.server_running is False
    assert health.error_message is not None


def test_list_models_parses_and_orders_preferred_families():
    session = MagicMock()
    session.get.return_value = _mock_response(
        200,
        json_data={
            "models": [
                {
                    "name": "mistral:latest",
                    "size": 4 * (1024**3),
                    "modified_at": "2026-01-01T00:00:00Z",
                    "details": {
                        "family": "llama",
                        "parameter_size": "7B",
                        "quantization_level": "Q4_0",
                    },
                },
                {
                    "name": "llama3.2:1b",
                    "size": int(1.3 * (1024**3)),
                    "modified_at": "2026-01-02T00:00:00Z",
                    "details": {
                        "family": "llama",
                        "parameter_size": "1.2B",
                        "quantization_level": "Q8_0",
                    },
                },
            ]
        },
    )

    service = OllamaService(base_url="http://localhost:11434", session=session)
    models = service.list_models()

    assert [m.name for m in models] == ["llama3.2:1b", "mistral:latest"]
    assert models[0].parameter_size == "1.2B"
    assert models[0].quantization_level == "Q8_0"


def test_list_models_raises_connection_error_when_offline():
    session = MagicMock()
    session.get.side_effect = requests.ConnectionError("Offline")

    service = OllamaService(session=session)
    with pytest.raises(OllamaConnectionError):
        service.list_models()


def test_stream_chat_yields_tokens_and_sends_conversation_context():
    session = MagicMock()
    ndjson_lines = [
        json.dumps({"message": {"role": "assistant", "content": "Hello "}, "done": False}),
        json.dumps({"message": {"role": "assistant", "content": "local world!"}, "done": False}),
        json.dumps({"message": {"role": "assistant", "content": ""}, "done": True}),
    ]
    session.post.return_value = _mock_response(200, lines=ndjson_lines)

    service = OllamaService(session=session)
    history = [
        {"role": "user", "content": "My name is Ada."},
        {"role": "assistant", "content": "Nice to meet you, Ada!"},
        {"role": "user", "content": "What is my name?"},
    ]
    tokens = list(
        service.stream_chat(
            model="llama3.2:1b",
            messages=history,
            system_prompt="Be concise.",
        )
    )

    assert "".join(tokens) == "Hello local world!"
    sent_payload = session.post.call_args.kwargs["json"]
    assert sent_payload["model"] == "llama3.2:1b"
    assert sent_payload["stream"] is True
    assert sent_payload["messages"][0] == {"role": "system", "content": "Be concise."}
    assert sent_payload["messages"][1:] == history


def test_stream_chat_handles_missing_model_404():
    session = MagicMock()
    session.post.return_value = _mock_response(
        404,
        json_data={"error": "model 'unknown:99b' not found"},
    )

    service = OllamaService(session=session)
    with pytest.raises(OllamaModelNotFoundError):
        list(service.stream_chat("unknown:99b", [{"role": "user", "content": "Hi"}]))


def test_generate_chat_once_handles_timeout():
    session = MagicMock()
    session.post.side_effect = requests.Timeout("Read timed out")

    service = OllamaService(session=session)
    with pytest.raises(OllamaTimeoutError):
        service.generate_chat_once("llama3.2:1b", [{"role": "user", "content": "Hi"}])


def test_generate_chat_once_handles_malformed_json():
    session = MagicMock()
    resp = _mock_response(200, text="not-json")
    resp.json.side_effect = ValueError("Invalid JSON")
    session.post.return_value = resp

    service = OllamaService(session=session)
    with pytest.raises(OllamaResponseError):
        service.generate_chat_once("llama3.2:1b", [{"role": "user", "content": "Hi"}])
