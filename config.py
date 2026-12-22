"""Central configuration for the Local LLM Chatbot application."""

from __future__ import annotations

import os
from pathlib import Path

# Project paths (all runtime data stays inside the project directory)
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
DB_PATH: Path = DATA_DIR / "chatbot.db"
ASSETS_DIR: Path = BASE_DIR / "assets"
STYLES_PATH: Path = ASSETS_DIR / "styles.css"

# Application metadata
APP_NAME: str = "LocalMind"
APP_SUBTITLE: str = "Open-Source Local LLM Chatbot"
APP_COURSE_TOPIC: str = "Create Simple Chatbot with Open Source LLMs (LLM will be on your computer)"
APP_VERSION: str = "1.0.0"

# Ollama local runtime configuration (never falls back to cloud APIs)
OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
OLLAMA_HEALTH_TIMEOUT: float = 3.0
OLLAMA_CONNECT_TIMEOUT: float = 5.0
OLLAMA_CHAT_READ_TIMEOUT: float = 180.0
OLLAMA_COMPARISON_READ_TIMEOUT: float = 180.0

# Experimental evaluation defaults
DEFAULT_EXPERIMENT_RUNS: int = 3
MIN_EXPERIMENT_RUNS: int = 2
MAX_EXPERIMENT_RUNS: int = 10

# Conversation settings
DEFAULT_CONVERSATION_TITLE: str = "New Chat"
MAX_TITLE_LENGTH: int = 48
MAX_CONTEXT_MESSAGES: int = 30  # Limit context window history to keep local inference responsive
DEFAULT_SYSTEM_PROMPT: str = (
    "You are a helpful, clear, and concise AI assistant running locally on the user's computer "
    "via Ollama. Answer accurately and honestly; if you are unsure about something, say so."
)

# Preferred ordering when picking a default installed model
PREFERRED_MODEL_PREFIXES: tuple[str, ...] = (
    "llama3.2",
    "qwen2.5",
    "gemma3",
    "gemma2",
    "gemma",
    "llama3.1",
    "llama3",
    "mistral",
    "phi3",
)

# Recommended local open-source models with practical hardware guidance
RECOMMENDED_MODELS: list[dict[str, str]] = [
    {
        "name": "llama3.2:1b",
        "family": "Meta Llama 3.2 (1B)",
        "command": "ollama pull llama3.2:1b",
        "size": "~1.3 GB",
        "ram": "8 GB RAM friendly",
        "notes": "Very fast responses; ideal for laptops and live demonstrations.",
    },
    {
        "name": "qwen2.5:1.5b",
        "family": "Alibaba Qwen 2.5 (1.5B)",
        "command": "ollama pull qwen2.5:1.5b",
        "size": "~1.0 GB",
        "ram": "8 GB RAM friendly",
        "notes": "Strong reasoning and coding quality for its compact footprint.",
    },
    {
        "name": "gemma2:2b",
        "family": "Google Gemma 2 (2B)",
        "command": "ollama pull gemma2:2b",
        "size": "~1.6 GB",
        "ram": "8 GB RAM friendly",
        "notes": "Clean, articulate explanations with a compact 2B parameter size.",
    },
    {
        "name": "llama3.2:3b",
        "family": "Meta Llama 3.2 (3B)",
        "command": "ollama pull llama3.2:3b",
        "size": "~2.0 GB",
        "ram": "8–16 GB RAM",
        "notes": "Higher quality general chat while still running comfortably locally.",
    },
]

# Empty-state starter prompts for the chat welcome screen
EXAMPLE_PROMPTS: list[dict[str, str]] = [
    {
        "title": "Explain Local LLMs",
        "subtitle": "How open-source models run on personal hardware",
        "prompt": (
            "Explain in simple terms how an open-source Large Language Model runs locally on "
            "a personal computer and how that differs from a cloud AI API."
        ),
    },
    {
        "title": "Compare Model Quantization",
        "subtitle": "Why Q4 / GGUF formats save RAM",
        "prompt": (
            "What is model quantization (such as 4-bit GGUF) and why does it make running "
            "LLMs locally on a laptop possible?"
        ),
    },
    {
        "title": "Python Code Helper",
        "subtitle": "Generate a clean SQLite helper function",
        "prompt": (
            "Write a clean Python function using sqlite3 that inserts a chat message and "
            "fetches the last 10 messages for a conversation."
        ),
    },
    {
        "title": "Study Quiz Generator",
        "subtitle": "3 quick Generative AI review questions",
        "prompt": (
            "Create 3 short multiple-choice review questions about Transformer architecture "
            "and attention mechanisms, with brief explanations for the answers."
        ),
    },
]

# Quick prompt presets for the Model Comparison dashboard
COMPARISON_PROMPT_PRESETS: list[dict[str, str]] = [
    {
        "label": "Conceptual Explanation",
        "prompt": (
            "Explain the difference between open-source local LLMs and cloud-hosted LLM APIs "
            "in 4 concise bullet points."
        ),
    },
    {
        "label": "Reasoning & Logic",
        "prompt": (
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
            "How much does the ball cost? Explain step by step."
        ),
    },
    {
        "label": "Code Generation",
        "prompt": (
            "Write a Python function `is_palindrome(text: str) -> bool` that ignores spaces, "
            "punctuation, and capitalization, and include 2 test examples."
        ),
    },
    {
        "label": "Structured Summarization",
        "prompt": (
            "Summarize the key trade-offs of running LLMs locally (privacy, latency, hardware "
            "requirements, and model size) in a short markdown table."
        ),
    },
]
