"""Unit and persistence tests for the SQLite database layer."""

from __future__ import annotations

import pytest

from database.db import ChatDatabase


def test_database_persistence_across_restarts(tmp_path):
    """Conversations and messages must survive closing and reopening the SQLite file."""
    db_file = tmp_path / "chatbot.db"

    db1 = ChatDatabase(db_file)
    conv = db1.create_conversation(title="Lecture Notes", model="llama3.2:1b")
    m1 = db1.add_message(conv.id, "user", "What is a transformer?", model="llama3.2:1b")
    m2 = db1.add_message(
        conv.id,
        "assistant",
        "A transformer is a neural network architecture based on self-attention.",
        model="llama3.2:1b",
    )

    assert m1.created_at
    assert m2.created_at

    # Simulate application restart by opening a fresh ChatDatabase instance on the same file
    db2 = ChatDatabase(db_file)
    loaded_conv = db2.get_conversation(conv.id)
    assert loaded_conv is not None
    assert loaded_conv.title == "Lecture Notes"
    assert loaded_conv.model == "llama3.2:1b"
    assert loaded_conv.message_count == 2

    loaded_messages = db2.get_messages(conv.id)
    assert len(loaded_messages) == 2
    assert loaded_messages[0].role == "user"
    assert loaded_messages[0].content == "What is a transformer?"
    assert loaded_messages[1].role == "assistant"
    assert loaded_messages[1].model == "llama3.2:1b"


def test_rename_clear_and_delete_conversation(tmp_path):
    """Verify rename, clear messages, and cascade delete behavior."""
    db = ChatDatabase(tmp_path / "chatbot.db")
    conv = db.create_conversation(title="New Chat", model="qwen2.5:1.5b")
    db.add_message(conv.id, "user", "Hello local model", model="qwen2.5:1.5b")
    db.add_message(conv.id, "assistant", "Hello! How can I help?", model="qwen2.5:1.5b")

    # Rename
    assert db.rename_conversation(conv.id, "Renamed Session") is True
    assert db.get_conversation(conv.id).title == "Renamed Session"

    with pytest.raises(ValueError):
        db.rename_conversation(conv.id, "   ")

    # Clear messages keeps the conversation row
    cleared_count = db.clear_conversation_messages(conv.id)
    assert cleared_count == 2
    assert db.get_conversation(conv.id) is not None
    assert db.get_messages(conv.id) == []

    # Re-add message and delete conversation (cascade)
    db.add_message(conv.id, "user", "After clear", model="qwen2.5:1.5b")
    assert db.delete_conversation(conv.id) is True
    assert db.get_conversation(conv.id) is None
    assert db.get_messages(conv.id) == []
    assert db.get_stats() == {"conversation_count": 0, "message_count": 0}


def test_reject_invalid_role(tmp_path):
    """Database wrapper rejects unsupported roles cleanly."""
    db = ChatDatabase(tmp_path / "chatbot.db")
    conv = db.create_conversation(title="Validation Test")
    with pytest.raises(ValueError):
        db.add_message(conv.id, "system", "Not allowed directly")


def test_experiment_persistence_and_cascade_delete(tmp_path):
    """Experiments and per-run measurements persist across SQLite restarts and cascade-delete."""
    db_file = tmp_path / "chatbot.db"

    db1 = ChatDatabase(db_file)
    exp = db1.create_experiment(
        prompt="Explain quantization in one sentence.",
        model_a="llama3.2:1b",
        model_b="qwen2.5:1.5b",
        runs_per_model=3,
        system_prompt="Be concise.",
    )
    run1 = db1.add_experiment_run(
        experiment_id=exp.id,
        model_slot="A",
        model_name="llama3.2:1b",
        run_index=1,
        response_text="Quantization reduces weight precision to save memory.",
        wall_time_seconds=2.45,
        load_duration_seconds=1.10,
        prompt_eval_duration_seconds=0.15,
        eval_duration_seconds=0.80,
        eval_count=40,
        tokens_per_second=50.0,
        word_count=7,
        char_count=52,
        succeeded=True,
        error=None,
    )
    assert run1.created_at

    # Reopen SQLite file to verify persistence across restarts
    db2 = ChatDatabase(db_file)
    loaded_exp = db2.get_experiment(exp.id)
    assert loaded_exp is not None
    assert loaded_exp.model_a == "llama3.2:1b"
    assert loaded_exp.model_b == "qwen2.5:1.5b"
    assert loaded_exp.runs_per_model == 3
    assert loaded_exp.completed_runs == 1

    loaded_runs = db2.get_experiment_runs(exp.id)
    assert len(loaded_runs) == 1
    assert loaded_runs[0].wall_time_seconds == pytest.approx(2.45)
    assert loaded_runs[0].eval_count == 40
    assert loaded_runs[0].tokens_per_second == pytest.approx(50.0)
    assert loaded_runs[0].succeeded is True
    assert db2.get_experiment_count() == 1

    # Cascade delete removes runs as well
    assert db2.delete_experiment(exp.id) is True
    assert db2.get_experiment(exp.id) is None
    assert db2.get_experiment_runs(exp.id) == []
    assert db2.get_experiment_count() == 0
