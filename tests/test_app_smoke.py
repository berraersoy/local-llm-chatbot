"""Streamlit application smoke test and optional live local Ollama integration tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from database.db import ChatDatabase
from services.chat_service import ChatService
from services.comparison_service import ComparisonService
from services.ollama_service import OllamaService

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


def test_streamlit_app_starts_without_exception():
    """Verify app.py boots cleanly in Streamlit AppTest regardless of Ollama state."""
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    assert not at.exception


@pytest.mark.skipif(
    os.environ.get("RUN_OLLAMA_INTEGRATION") != "1",
    reason="Set RUN_OLLAMA_INTEGRATION=1 to run live tests against local Ollama.",
)
def test_live_ollama_end_to_end(tmp_path):
    """Verify real local Ollama connectivity, model listing, context memory, and comparison."""
    ollama = OllamaService()
    health = ollama.check_health()
    assert health.server_running is True, f"Ollama must be running: {health.error_message}"

    models = ollama.list_models()
    assert len(models) >= 1, "At least one local model must be installed in Ollama."

    model_a = models[0].name
    db = ChatDatabase(tmp_path / "integration.db")
    chat = ChatService(db=db, ollama=ollama)

    # 1. Create conversation + test real multi-turn context retention
    conv = chat.create_conversation(model=model_a)
    chat.prepare_user_message(
        conv.id,
        "In a short story we are writing, the robot is named Cobalt and lives in Lisbon. Reply with just: OK.",
        model=model_a,
    )
    reply1 = "".join(chat.stream_assistant_reply(conv.id, model=model_a))
    assert reply1.strip() != ""

    chat.prepare_user_message(
        conv.id,
        "In that story, what is the robot's name and which city does it live in?",
        model=model_a,
    )
    reply2 = "".join(chat.stream_assistant_reply(conv.id, model=model_a))
    assert "COBALT" in reply2.upper() and "LISBON" in reply2.upper()

    # 2. Verify SQLite persistence
    reopened_db = ChatDatabase(tmp_path / "integration.db")
    stored = reopened_db.get_messages(conv.id)
    assert len(stored) == 4

    # 3. Verify Model Comparison (Quick single-run + Multi-run Experimental Evaluation + CSV)
    model_b = models[1].name if len(models) >= 2 else model_a
    comparison = ComparisonService(ollama=ollama, db=db)
    cmp_result = comparison.compare_models(
        model_a,
        model_b,
        "In one sentence, what does SQLite do?",
    )
    assert cmp_result.entry_a.succeeded is True
    assert cmp_result.entry_b.succeeded is True
    assert cmp_result.entry_a.wall_time_seconds > 0
    assert cmp_result.entry_b.wall_time_seconds > 0
    assert len(cmp_result.entry_a.response_text.strip()) > 0
    assert len(cmp_result.entry_b.response_text.strip()) > 0

    exp_result = comparison.run_experiment(
        model_a=model_a,
        model_b=model_b,
        prompt="In one short sentence, what is a local LLM?",
        runs_per_model=2,
    )
    assert exp_result.summary_a.succeeded_runs == 2
    assert exp_result.summary_b.succeeded_runs == 2
    assert exp_result.summary_a.avg_wall_time_seconds is not None
    assert exp_result.summary_a.min_wall_time_seconds <= exp_result.summary_a.max_wall_time_seconds
    assert len(exp_result.summary_a.consistency_observations) >= 1

    # Verify persisted experiment reloads cleanly from SQLite and exports to CSV
    reloaded_comparison = ComparisonService(ollama=ollama, db=reopened_db)
    reloaded_exp = reloaded_comparison.load_experiment(exp_result.experiment.id)
    assert reloaded_exp is not None
    assert len(reloaded_exp.runs_a) == 2
    assert len(reloaded_exp.runs_b) == 2
    csv_export = reloaded_comparison.export_experiment_csv(reloaded_exp)
    assert "wall_time_seconds" in csv_export
    assert model_a in csv_export
