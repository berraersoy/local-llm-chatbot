"""SQLite database layer for persisting conversations and chat messages."""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from config import DB_PATH, DEFAULT_CONVERSATION_TITLE


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ConversationRecord:
    """Represents a stored conversation session."""

    id: str
    title: str
    model: str
    created_at: str
    updated_at: str
    message_count: int = 0


@dataclass(frozen=True)
class MessageRecord:
    """Represents a single user or assistant chat message."""

    id: int
    conversation_id: str
    role: str
    content: str
    model: str
    created_at: str


@dataclass(frozen=True)
class ExperimentRecord:
    """Represents a multi-run local model comparison experiment."""

    id: str
    prompt: str
    system_prompt: str
    model_a: str
    model_b: str
    runs_per_model: int
    created_at: str
    completed_runs: int = 0


@dataclass(frozen=True)
class ExperimentRunRecord:
    """Represents a single measured execution inside a multi-run experiment."""

    id: int
    experiment_id: str
    model_slot: str
    model_name: str
    run_index: int
    response_text: str
    wall_time_seconds: float
    load_duration_seconds: Optional[float]
    prompt_eval_duration_seconds: Optional[float]
    eval_duration_seconds: Optional[float]
    eval_count: Optional[int]
    tokens_per_second: Optional[float]
    word_count: int
    char_count: int
    succeeded: bool
    error: Optional[str]
    created_at: str


class ChatDatabase:
    """Thread-safe SQLite wrapper storing all chat data inside the project directory."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _initialize_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation_id
                    ON messages(conversation_id, id);

                CREATE INDEX IF NOT EXISTS idx_conversations_updated_at
                    ON conversations(updated_at DESC);

                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    system_prompt TEXT NOT NULL DEFAULT '',
                    model_a TEXT NOT NULL,
                    model_b TEXT NOT NULL,
                    runs_per_model INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS experiment_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT NOT NULL,
                    model_slot TEXT NOT NULL CHECK(model_slot IN ('A', 'B')),
                    model_name TEXT NOT NULL,
                    run_index INTEGER NOT NULL,
                    response_text TEXT NOT NULL DEFAULT '',
                    wall_time_seconds REAL NOT NULL DEFAULT 0.0,
                    load_duration_seconds REAL,
                    prompt_eval_duration_seconds REAL,
                    eval_duration_seconds REAL,
                    eval_count INTEGER,
                    tokens_per_second REAL,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    char_count INTEGER NOT NULL DEFAULT 0,
                    succeeded INTEGER NOT NULL CHECK(succeeded IN (0, 1)),
                    error TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id)
                        REFERENCES experiments(id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_experiments_created_at
                    ON experiments(created_at DESC);

                CREATE INDEX IF NOT EXISTS idx_experiment_runs_lookup
                    ON experiment_runs(experiment_id, model_slot, run_index);
                """
            )

    def create_conversation(
        self,
        title: str = DEFAULT_CONVERSATION_TITLE,
        model: str = "",
    ) -> ConversationRecord:
        """Create and persist a new conversation session."""
        clean_title = (title or "").strip() or DEFAULT_CONVERSATION_TITLE
        conv_id = str(uuid.uuid4())
        now = utc_now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, title, model, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conv_id, clean_title, model, now, now),
            )

        return ConversationRecord(
            id=conv_id,
            title=clean_title,
            model=model,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def list_conversations(self) -> list[ConversationRecord]:
        """Return all conversations ordered from most recently updated to oldest."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.model,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.created_at DESC
                """
            ).fetchall()

        return [
            ConversationRecord(
                id=row["id"],
                title=row["title"],
                model=row["model"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                message_count=int(row["message_count"]),
            )
            for row in rows
        ]

    def get_conversation(self, conversation_id: str) -> Optional[ConversationRecord]:
        """Fetch a single conversation by ID."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.model,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.id = ?
                GROUP BY c.id
                """,
                (conversation_id,),
            ).fetchone()

        if row is None:
            return None

        return ConversationRecord(
            id=row["id"],
            title=row["title"],
            model=row["model"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=int(row["message_count"]),
        )

    def rename_conversation(self, conversation_id: str, new_title: str) -> bool:
        """Rename an existing conversation. Raises ValueError if title is empty."""
        clean_title = (new_title or "").strip()
        if not clean_title:
            raise ValueError("Conversation title cannot be empty.")

        now = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_title, now, conversation_id),
            )
            return cursor.rowcount > 0

    def update_conversation_model(self, conversation_id: str, model: str) -> bool:
        """Update the selected model associated with a conversation."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET model = ?
                WHERE id = ?
                """,
                (model, conversation_id),
            )
            return cursor.rowcount > 0

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation and cascade-delete all of its messages."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            )
            return cursor.rowcount > 0

    def clear_conversation_messages(self, conversation_id: str) -> int:
        """Remove all messages inside a conversation without deleting the conversation itself."""
        now = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            return cursor.rowcount

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        model: str = "",
    ) -> MessageRecord:
        """Insert a message into a conversation and refresh its updated timestamp."""
        if role not in ("user", "assistant"):
            raise ValueError(f"Unsupported message role: {role!r}")

        now = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, model, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, role, content, model, now),
            )
            message_id = int(cursor.lastrowid)

            if model:
                conn.execute(
                    """
                    UPDATE conversations
                    SET updated_at = ?, model = ?
                    WHERE id = ?
                    """,
                    (now, model, conversation_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE conversations
                    SET updated_at = ?
                    WHERE id = ?
                    """,
                    (now, conversation_id),
                )

        return MessageRecord(
            id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            model=model,
            created_at=now,
        )

    def get_messages(self, conversation_id: str) -> list[MessageRecord]:
        """Fetch all messages in a conversation in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, content, model, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

        return [
            MessageRecord(
                id=int(row["id"]),
                conversation_id=row["conversation_id"],
                role=row["role"],
                content=row["content"],
                model=row["model"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def get_stats(self) -> dict[str, int]:
        """Return aggregate storage statistics for the System Status view."""
        with self._connect() as conn:
            conv_count = int(
                conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            )
            msg_count = int(
                conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            )
        return {
            "conversation_count": conv_count,
            "message_count": msg_count,
        }

    # --- Experimental Evaluation Persistence ---

    def create_experiment(
        self,
        prompt: str,
        model_a: str,
        model_b: str,
        runs_per_model: int,
        system_prompt: str = "",
    ) -> ExperimentRecord:
        """Create and persist a new multi-run model comparison experiment."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Experiment prompt cannot be empty.")
        if runs_per_model < 1:
            raise ValueError("runs_per_model must be at least 1.")

        exp_id = str(uuid.uuid4())
        now = utc_now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    id, prompt, system_prompt, model_a, model_b, runs_per_model, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (exp_id, clean_prompt, system_prompt or "", model_a, model_b, int(runs_per_model), now),
            )

        return ExperimentRecord(
            id=exp_id,
            prompt=clean_prompt,
            system_prompt=system_prompt or "",
            model_a=model_a,
            model_b=model_b,
            runs_per_model=int(runs_per_model),
            created_at=now,
            completed_runs=0,
        )

    def add_experiment_run(
        self,
        experiment_id: str,
        model_slot: str,
        model_name: str,
        run_index: int,
        response_text: str,
        wall_time_seconds: float,
        load_duration_seconds: Optional[float],
        prompt_eval_duration_seconds: Optional[float],
        eval_duration_seconds: Optional[float],
        eval_count: Optional[int],
        tokens_per_second: Optional[float],
        word_count: int,
        char_count: int,
        succeeded: bool,
        error: Optional[str] = None,
    ) -> ExperimentRunRecord:
        """Persist a single measured run belonging to an experiment."""
        if model_slot not in ("A", "B"):
            raise ValueError(f"Unsupported model slot: {model_slot!r}")

        now = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO experiment_runs (
                    experiment_id,
                    model_slot,
                    model_name,
                    run_index,
                    response_text,
                    wall_time_seconds,
                    load_duration_seconds,
                    prompt_eval_duration_seconds,
                    eval_duration_seconds,
                    eval_count,
                    tokens_per_second,
                    word_count,
                    char_count,
                    succeeded,
                    error,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    model_slot,
                    model_name,
                    int(run_index),
                    response_text,
                    float(wall_time_seconds),
                    load_duration_seconds,
                    prompt_eval_duration_seconds,
                    eval_duration_seconds,
                    eval_count,
                    tokens_per_second,
                    int(word_count),
                    int(char_count),
                    1 if succeeded else 0,
                    error,
                    now,
                ),
            )
            run_id = int(cursor.lastrowid)

        return ExperimentRunRecord(
            id=run_id,
            experiment_id=experiment_id,
            model_slot=model_slot,
            model_name=model_name,
            run_index=int(run_index),
            response_text=response_text,
            wall_time_seconds=float(wall_time_seconds),
            load_duration_seconds=load_duration_seconds,
            prompt_eval_duration_seconds=prompt_eval_duration_seconds,
            eval_duration_seconds=eval_duration_seconds,
            eval_count=eval_count,
            tokens_per_second=tokens_per_second,
            word_count=int(word_count),
            char_count=int(char_count),
            succeeded=bool(succeeded),
            error=error,
            created_at=now,
        )

    def list_experiments(self, limit: int = 50) -> list[ExperimentRecord]:
        """List stored multi-run experiments ordered from newest to oldest."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    e.id,
                    e.prompt,
                    e.system_prompt,
                    e.model_a,
                    e.model_b,
                    e.runs_per_model,
                    e.created_at,
                    COUNT(r.id) AS completed_runs
                FROM experiments e
                LEFT JOIN experiment_runs r ON r.experiment_id = e.id
                GROUP BY e.id
                ORDER BY e.created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        return [
            ExperimentRecord(
                id=row["id"],
                prompt=row["prompt"],
                system_prompt=row["system_prompt"],
                model_a=row["model_a"],
                model_b=row["model_b"],
                runs_per_model=int(row["runs_per_model"]),
                created_at=row["created_at"],
                completed_runs=int(row["completed_runs"]),
            )
            for row in rows
        ]

    def get_experiment(self, experiment_id: str) -> Optional[ExperimentRecord]:
        """Fetch metadata for one stored experiment."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    e.id,
                    e.prompt,
                    e.system_prompt,
                    e.model_a,
                    e.model_b,
                    e.runs_per_model,
                    e.created_at,
                    COUNT(r.id) AS completed_runs
                FROM experiments e
                LEFT JOIN experiment_runs r ON r.experiment_id = e.id
                WHERE e.id = ?
                GROUP BY e.id
                """,
                (experiment_id,),
            ).fetchone()

        if row is None:
            return None

        return ExperimentRecord(
            id=row["id"],
            prompt=row["prompt"],
            system_prompt=row["system_prompt"],
            model_a=row["model_a"],
            model_b=row["model_b"],
            runs_per_model=int(row["runs_per_model"]),
            created_at=row["created_at"],
            completed_runs=int(row["completed_runs"]),
        )

    def get_experiment_runs(self, experiment_id: str) -> list[ExperimentRunRecord]:
        """Fetch all runs for a stored experiment ordered by model slot and run index."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    id,
                    experiment_id,
                    model_slot,
                    model_name,
                    run_index,
                    response_text,
                    wall_time_seconds,
                    load_duration_seconds,
                    prompt_eval_duration_seconds,
                    eval_duration_seconds,
                    eval_count,
                    tokens_per_second,
                    word_count,
                    char_count,
                    succeeded,
                    error,
                    created_at
                FROM experiment_runs
                WHERE experiment_id = ?
                ORDER BY model_slot ASC, run_index ASC, id ASC
                """,
                (experiment_id,),
            ).fetchall()

        return [
            ExperimentRunRecord(
                id=int(row["id"]),
                experiment_id=row["experiment_id"],
                model_slot=row["model_slot"],
                model_name=row["model_name"],
                run_index=int(row["run_index"]),
                response_text=row["response_text"],
                wall_time_seconds=float(row["wall_time_seconds"]),
                load_duration_seconds=row["load_duration_seconds"],
                prompt_eval_duration_seconds=row["prompt_eval_duration_seconds"],
                eval_duration_seconds=row["eval_duration_seconds"],
                eval_count=row["eval_count"],
                tokens_per_second=row["tokens_per_second"],
                word_count=int(row["word_count"]),
                char_count=int(row["char_count"]),
                succeeded=bool(row["succeeded"]),
                error=row["error"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete an experiment and cascade-delete all of its measured runs."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM experiments WHERE id = ?",
                (experiment_id,),
            )
            return cursor.rowcount > 0

    def get_experiment_count(self) -> int:
        """Return total number of stored experimental evaluations."""
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0])
