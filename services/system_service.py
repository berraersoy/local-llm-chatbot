"""System information service reporting Ollama status, local models, and memory metrics."""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from typing import Optional

import psutil

from config import APP_VERSION, DB_PATH
from database.db import ChatDatabase
from services.ollama_service import LocalModelInfo, OllamaError, OllamaHealth, OllamaService


@dataclass(frozen=True)
class MemoryMetrics:
    """System memory readings clearly distinguishing measured values from estimates."""

    total_ram_gb: float          # Measured via psutil.virtual_memory()
    available_ram_gb: float      # Measured via psutil.virtual_memory()
    used_ram_gb: float           # Measured via psutil.virtual_memory()
    used_percent: float          # Measured via psutil.virtual_memory()
    process_rss_mb: float        # Measured via psutil.Process().memory_info().rss


@dataclass(frozen=True)
class SystemStatusSnapshot:
    """Complete system diagnostics snapshot rendered in the System Status view."""

    ollama_health: OllamaHealth
    models: list[LocalModelInfo]
    models_error: Optional[str]
    selected_model: str
    memory: Optional[MemoryMetrics]
    os_info: str
    architecture: str
    python_version: str
    app_version: str
    db_path: str
    conversation_count: int
    message_count: int


def get_measured_memory() -> Optional[MemoryMetrics]:
    """Read live physical memory and current Python process RSS using psutil."""
    try:
        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        rss_mb = proc.memory_info().rss / (1024**2)
        return MemoryMetrics(
            total_ram_gb=vm.total / (1024**3),
            available_ram_gb=vm.available / (1024**3),
            used_ram_gb=(vm.total - vm.available) / (1024**3),
            used_percent=float(vm.percent),
            process_rss_mb=rss_mb,
        )
    except Exception:
        return None


def estimate_model_runtime_ram_gb(size_bytes: int) -> float:
    """
    Estimate approximate runtime RAM needed to load a quantized local model.

    This is an ESTIMATE (not a live measurement): quantized weights on disk typically
    require ~1.2x their file size in RAM plus ~0.3 GiB for context/KV cache buffers.
    """
    if size_bytes <= 0:
        return 0.0
    disk_gib = size_bytes / (1024**3)
    return round(disk_gib * 1.2 + 0.3, 2)


def collect_system_status(
    ollama: OllamaService,
    db: ChatDatabase,
    selected_model: str,
) -> SystemStatusSnapshot:
    """Gather all local runtime, model inventory, database, and memory diagnostics."""
    health = ollama.check_health()
    models: list[LocalModelInfo] = []
    models_error: Optional[str] = None

    if health.server_running:
        try:
            models = ollama.list_models()
        except OllamaError as exc:
            models_error = str(exc)

    stats = db.get_stats()

    return SystemStatusSnapshot(
        ollama_health=health,
        models=models,
        models_error=models_error,
        selected_model=selected_model,
        memory=get_measured_memory(),
        os_info=f"{platform.system()} {platform.release()}",
        architecture=platform.machine() or "unknown",
        python_version=sys.version.split()[0],
        app_version=APP_VERSION,
        db_path=str(DB_PATH),
        conversation_count=stats["conversation_count"],
        message_count=stats["message_count"],
    )
