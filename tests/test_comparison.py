"""Unit tests for ComparisonService single-run and multi-run experimental evaluation."""

from __future__ import annotations

import csv
import io
from unittest.mock import MagicMock

import pytest

from database.db import ChatDatabase
from services.comparison_service import CSV_COLUMNS, ComparisonService
from services.ollama_service import GenerationResult, OllamaConnectionError


def test_compare_models_computes_real_metrics_and_winner():
    ollama = MagicMock()
    ollama.generate_chat_once.side_effect = [
        GenerationResult(
            content="Short fast local answer.",
            model="llama3.2:1b",
            wall_time_seconds=1.20,
            eval_count=24,
            eval_duration_ns=600_000_000,  # 0.6s -> 40.0 tok/s
            prompt_eval_count=12,
            prompt_eval_duration_ns=100_000_000,
            load_duration_ns=500_000_000,
        ),
        GenerationResult(
            content="Slightly longer second model answer with more words.",
            model="qwen2.5:1.5b",
            wall_time_seconds=2.00,
            eval_count=40,
            eval_duration_ns=1_000_000_000,  # 1.0s -> 40.0 tok/s
            prompt_eval_count=12,
            prompt_eval_duration_ns=150_000_000,
            load_duration_ns=850_000_000,
        ),
    ]

    service = ComparisonService(ollama=ollama)
    result = service.compare_models("llama3.2:1b", "qwen2.5:1.5b", "Explain local LLMs.")

    assert result.entry_a.succeeded is True
    assert result.entry_b.succeeded is True
    assert result.faster_model == "llama3.2:1b"
    assert result.wall_time_delta_seconds == pytest.approx(0.80)
    assert result.entry_a.tokens_per_second == pytest.approx(40.0)
    assert result.entry_a.word_count == 4
    assert result.entry_a.approx_words_per_second == pytest.approx(4 / 1.20)


def test_compare_models_handles_partial_failure_without_crashing():
    ollama = MagicMock()
    ollama.generate_chat_once.side_effect = [
        GenerationResult(
            content="Model A succeeded.",
            model="llama3.2:1b",
            wall_time_seconds=0.95,
        ),
        OllamaConnectionError("Ollama stopped mid-comparison"),
    ]

    service = ComparisonService(ollama=ollama)
    result = service.compare_models("llama3.2:1b", "qwen2.5:1.5b", "Hello")

    assert result.entry_a.succeeded is True
    assert result.entry_b.succeeded is False
    assert "Ollama stopped" in (result.entry_b.error or "")
    assert result.faster_model is None


def test_compare_models_rejects_empty_prompt():
    service = ComparisonService(ollama=MagicMock())
    with pytest.raises(ValueError):
        service.compare_models("llama3.2:1b", "qwen2.5:1.5b", "   ")


def test_run_experiment_multi_run_stats_persistence_and_csv(tmp_path):
    """Verify 3-run stats (avg/min/max wall time, avg tok/s, length, cold start, SQLite, CSV)."""
    db = ChatDatabase(tmp_path / "exp.db")
    ollama = MagicMock()
    ollama.generate_chat_once.side_effect = [
        # Model A (3 runs — deterministic wording, cold start on Run 1)
        GenerationResult(
            content="SQLite is an embedded relational database.",
            model="llama3.2:1b",
            wall_time_seconds=3.00,
            eval_count=30,
            eval_duration_ns=500_000_000,  # 60.0 tok/s
            prompt_eval_duration_ns=100_000_000,
            load_duration_ns=1_800_000_000,
        ),
        GenerationResult(
            content="SQLite is an embedded relational database.",
            model="llama3.2:1b",
            wall_time_seconds=1.20,
            eval_count=30,
            eval_duration_ns=600_000_000,  # 50.0 tok/s
            prompt_eval_duration_ns=80_000_000,
            load_duration_ns=20_000_000,
        ),
        GenerationResult(
            content="SQLite is an embedded relational database.",
            model="llama3.2:1b",
            wall_time_seconds=1.50,
            eval_count=30,
            eval_duration_ns=750_000_000,  # 40.0 tok/s
            prompt_eval_duration_ns=80_000_000,
            load_duration_ns=20_000_000,
        ),
        # Model B (3 runs — varying wording & lengths)
        GenerationResult(
            content="SQLite stores structured tables inside one local file.",
            model="qwen2.5:1.5b",
            wall_time_seconds=2.20,
            eval_count=40,
            eval_duration_ns=1_000_000_000,  # 40.0 tok/s
            prompt_eval_duration_ns=120_000_000,
            load_duration_ns=500_000_000,
        ),
        GenerationResult(
            content="SQLite is a lightweight file-based SQL engine used locally.",
            model="qwen2.5:1.5b",
            wall_time_seconds=2.00,
            eval_count=50,
            eval_duration_ns=1_000_000_000,  # 50.0 tok/s
            prompt_eval_duration_ns=110_000_000,
            load_duration_ns=25_000_000,
        ),
        GenerationResult(
            content="SQLite provides serverless SQL storage directly on disk without configuration.",
            model="qwen2.5:1.5b",
            wall_time_seconds=2.40,
            eval_count=60,
            eval_duration_ns=1_000_000_000,  # 60.0 tok/s
            prompt_eval_duration_ns=115_000_000,
            load_duration_ns=25_000_000,
        ),
    ]

    progress_events: list[tuple[int, int, str]] = []
    service = ComparisonService(ollama=ollama, db=db)
    result = service.run_experiment(
        model_a="llama3.2:1b",
        model_b="qwen2.5:1.5b",
        prompt="What is SQLite?",
        runs_per_model=3,
        progress_callback=lambda done, total, msg: progress_events.append((done, total, msg)),
    )

    assert len(progress_events) == 7  # 6 run starts + final completion
    assert result.experiment.completed_runs == 6

    # Model A summary stats
    sa = result.summary_a
    assert sa.succeeded_runs == 3
    assert sa.avg_wall_time_seconds == pytest.approx((3.00 + 1.20 + 1.50) / 3)
    assert sa.min_wall_time_seconds == pytest.approx(1.20)
    assert sa.max_wall_time_seconds == pytest.approx(3.00)
    assert sa.avg_tokens_per_second == pytest.approx(50.0)
    assert sa.avg_word_count == pytest.approx(6.0)
    assert sa.unique_response_count == 1
    assert any("Identical" in note for note in sa.consistency_observations)
    assert any("Cold-start" in note for note in sa.consistency_observations)

    # Model B summary stats
    sb = result.summary_b
    assert sb.succeeded_runs == 3
    assert sb.avg_wall_time_seconds == pytest.approx(2.20)
    assert sb.min_wall_time_seconds == pytest.approx(2.00)
    assert sb.max_wall_time_seconds == pytest.approx(2.40)
    assert sb.avg_tokens_per_second == pytest.approx(50.0)
    assert sb.unique_response_count == 3
    assert sb.min_word_count == 8
    assert sb.max_word_count == 10
    assert any("distinct phrasing" in note for note in sb.consistency_observations)

    # Reload from SQLite and verify exact match
    reloaded = service.load_experiment(result.experiment.id)
    assert reloaded is not None
    assert len(reloaded.runs_a) == 3
    assert len(reloaded.runs_b) == 3
    assert reloaded.summary_a.avg_wall_time_seconds == pytest.approx(sa.avg_wall_time_seconds)

    # Verify CSV export format and content
    csv_text = service.export_experiment_csv(reloaded)
    reader = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(reader) == 6
    assert tuple(reader[0].keys()) == CSV_COLUMNS
    assert reader[0]["model_name"] == "llama3.2:1b"
    assert reader[0]["prompt"] == "What is SQLite?"
    assert float(reader[0]["wall_time_seconds"]) == pytest.approx(3.00)
    assert int(reader[0]["eval_count"]) == 30
    assert float(reader[0]["tokens_per_second"]) == pytest.approx(60.0)

    all_csv_text = service.export_all_experiments_csv()
    assert len(list(csv.DictReader(io.StringIO(all_csv_text)))) == 6


def test_run_experiment_handles_partial_run_failure_and_validation(tmp_path):
    db = ChatDatabase(tmp_path / "exp_fail.db")
    ollama = MagicMock()
    ollama.generate_chat_once.side_effect = [
        GenerationResult(
            content="Good response.",
            model="llama3.2:1b",
            wall_time_seconds=1.10,
            eval_count=10,
            eval_duration_ns=200_000_000,
        ),
        OllamaConnectionError("Connection dropped"),
        GenerationResult(
            content="Model B run 1.",
            model="qwen2.5:1.5b",
            wall_time_seconds=1.40,
        ),
        GenerationResult(
            content="Model B run 2.",
            model="qwen2.5:1.5b",
            wall_time_seconds=1.60,
        ),
    ]

    service = ComparisonService(ollama=ollama, db=db)

    with pytest.raises(ValueError):
        service.run_experiment("llama3.2:1b", "qwen2.5:1.5b", "   ", runs_per_model=3)
    with pytest.raises(ValueError):
        service.run_experiment("llama3.2:1b", "qwen2.5:1.5b", "Hi", runs_per_model=0)

    result = service.run_experiment(
        model_a="llama3.2:1b",
        model_b="qwen2.5:1.5b",
        prompt="Short test",
        runs_per_model=2,
    )
    assert result.summary_a.succeeded_runs == 1
    assert result.summary_a.failed_runs == 1
    assert result.summary_a.avg_wall_time_seconds == pytest.approx(1.10)
    assert result.summary_b.succeeded_runs == 2
    assert result.summary_b.avg_tokens_per_second is None  # Never fabricated when Ollama omits eval stats
