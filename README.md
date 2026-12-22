# LocalMind — Local Open-Source LLM Chatbot

**Course Topic:** *Create Simple Chatbot with Open Source LLMs (LLM will be on your computer)*  
**Project Type:** University Generative AI Course — Group Project  
**Stack:** Python · Streamlit · Ollama · SQLite · `requests`
**Privacy Note:** Keep local conversation databases and personal chat history out of version control.
---

## 1. Project Overview

**LocalMind** is a modular, full-stack chatbot application that runs **open-source Large Language Models (LLMs) directly on your personal computer** through [Ollama](https://ollama.com). Unlike cloud-based chatbots that send every prompt to a remote commercial API and require API keys or subscription billing, LocalMind communicates strictly with the local Ollama server (`http://localhost:11434`) and stores conversation history inside a local SQLite database (`data/chatbot.db`).

There is **no cloud AI fallback** anywhere in the codebase. If Ollama is stopped or no local models are installed, the application transparently reports the issue and guides you through starting Ollama or downloading a model.

---

## 2. Project Objectives 

1. **Demonstrate real local LLM execution** using open-source models (such as Llama 3.2, Qwen 2.5, and Gemma) running on consumer hardware.
2. **Build a practical, polished conversational interface** supporting multi-turn conversation memory, real-time token streaming, timestamps, response copying, and multiple saved sessions.
3. **Persist conversations locally** using SQLite so chat history remains available across restarts.
4. **Compare local models objectively** through a dedicated **Model Comparison** module that sends the same prompt to two locally installed models and reports actual measured latency and throughput.
5. **Expose transparent system diagnostics** showing Ollama runtime health, local model inventory, and clearly distinguished *measured* vs. *estimated* memory figures .

---

## 3. Conceptual Background

### What is a Large Language Model (LLM)?
A **Large Language Model (LLM)** is a deep neural network—typically based on the **Transformer** architecture—trained on vast text corpora to predict the next token in a sequence. Through large-scale pre-training and instruction fine-tuning, LLMs acquire capabilities in question answering, summarization, reasoning, translation, and code generation.

### What are Open-Source (Open-Weight) LLMs?
Open-source / open-weight LLMs (such as Meta's **Llama 3.2**, Alibaba's **Qwen 2.5**, Google's **Gemma**, and Mistral models) publish their trained model weights publicly. Instead of being locked behind a vendor's cloud endpoint, these weights can be quantized (for example, into 4-bit GGUF format) so they fit inside the RAM of an everyday laptop and execute locally without per-token API fees.

### Why is Ollama Used ?
Running raw neural-network weights manually requires managing model formats, C++/GPU acceleration backends (Apple Metal, CUDA, CPU AVX), quantization, prompt chat templates, and HTTP serving. **Ollama** packages all of this into a lightweight local runtime built on `llama.cpp`:
- One-command model downloads (`ollama pull llama3.2:1b`).
- Automatic hardware acceleration (Apple Silicon Metal, NVIDIA CUDA, or CPU).
- Clean local REST API (`http://localhost:11434/api/chat` and `/api/tags`) supporting token streaming and multi-turn message history.

---

## 4. System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                          User's Local Computer                          │
│                                                                         │
│  ┌───────────────────────────────────────┐                              │
│  │  Streamlit Frontend (app.py)          │                              │
│  │  • components/sidebar.py              │                              │
│  │  • components/chat_interface.py       │                              │
│  │  • components/model_comparison.py     │                              │
│  │  • components/system_status.py        │                              │
│  └──────────────────┬────────────────────┘                              │
│                     │                                                   │
│  ┌──────────────────▼────────────────────┐                              │
│  │  Python Service Layer (services/)     │                              │
│  │  • chat_service.py (context, sessions)│                              │
│  │  • comparison_service.py (benchmarks) │                              │
│  │  • system_service.py (psutil metrics) │                              │
│  │  • ollama_service.py (requests HTTP)  │                              │
│  └────────┬─────────────────────┬────────┘                              │
│           │                     │ HTTP JSON / NDJSON Stream             │
│           │ sqlite3             │ (http://localhost:11434)              │
│  ┌────────▼────────┐   ┌────────▼────────────────────────────────────┐  │
│  │ SQLite Database │   │ Local Ollama Runtime (ollama serve)         │  │
│  │ data/chatbot.db │   │ • /api/version & /api/tags (model discovery)│  │
│  │ • conversations │   │ • /api/chat (local LLM inference)           │  │
│  │ • messages      │   │ • Local GGUF weights (Llama / Qwen / Gemma) │  │
│  └─────────────────┘   └─────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Project Directory Structure

```text
chatbot/
├── app.py                        # Main Streamlit entry point and page router
├── config.py                     # Central configuration, timeouts, presets, model hints
├── requirements.txt              # Python package dependencies
├── README.md                     # Academic & technical documentation
├── .streamlit/
│   └── config.toml               # Light minimalist theme + telemetry disabled
├── assets/
│   └── styles.css                # Custom CSS (local system fonts, subtle purple accents)
├── data/
│   └── chatbot.db                # Local SQLite database (created automatically at runtime)
├── database/
│   ├── __init__.py
│   └── db.py                     # SQLite schema and CRUD operations
├── services/
│   ├── __init__.py
│   ├── ollama_service.py         # Ollama REST API client using Python requests
│   ├── chat_service.py           # Conversation orchestration, context window, validation
│   ├── comparison_service.py     # Sequential two-model benchmarking with real timings
│   └── system_service.py         # Ollama diagnostics & psutil memory reporting
├── components/
│   ├── __init__.py
│   ├── ui_helpers.py             # CSS loader, timestamps, client-side Copy button, setup guide
│   ├── sidebar.py                # Navigation, New Chat, model picker, conversation history
│   ├── chat_interface.py         # Welcome screen, chat bubbles, streaming, rename/clear/delete
│   ├── model_comparison.py       # Side-by-side Model Comparison dashboard
│   └── system_status.py          # System Information & memory dashboard
└── tests/
    ├── test_database.py          # SQLite persistence & cascade tests
    ├── test_ollama_service.py    # Offline, timeout, 404, streaming, and listing unit tests
    ├── test_chat_service.py      # Input validation, context assembly, auto-titling tests
    ├── test_comparison.py        # Comparison metrics & error handling unit tests
    └── test_app_smoke.py         # Streamlit AppTest startup & live Ollama integration tests
```

---

## 5. Technologies and Their Purposes

| Technology | Purpose in Project |
| :--- | :--- |
| **Python 3.10+** | Core backend language powering services, database access, timing measurements, and tests. |
| **Streamlit** | Interactive web UI framework rendering the chat workspace, sidebar, model comparison dashboard, and system status view. |
| **Ollama** | Local LLM runtime that loads quantized open-source weights and exposes a local REST API at `http://localhost:11434`. |
| **Python `requests`** | HTTP client communicating with Ollama's `/api/version`, `/api/tags`, and streaming `/api/chat` endpoints. |
| **SQLite (`sqlite3`)** | Embedded relational database persisting conversations, titles, selected models, messages, and timestamps in `data/chatbot.db`. |
| **`psutil`** | Reads live *measured* host physical memory and process RSS for the System Information view. |
| **`pytest`** | Runs unit tests and live local integration checks. |

---

## 6. Installation & Setup Instructions

### Step 1: Install and Start Ollama

**macOS (Homebrew):**
```bash
brew install ollama
ollama serve
```
*(Alternatively, download the official installer for macOS, Windows, or Linux from [ollama.com/download](https://ollama.com/download).)*

### Step 2: Download Open-Source Models

Open a second terminal window while `ollama serve` is running and pull one or more models:

```bash
# Recommended lightweight models for 8 GB RAM laptops:
ollama pull llama3.2:1b
ollama pull qwen2.5:1.5b

# Optional additional models:
ollama pull gemma2:2b
ollama pull llama3.2:3b
```

Verify installed models at any time with:
```bash
ollama list
```

### Step 3: Set Up the Python Environment

From the project root directory:
```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
streamlit run app.py
```

Streamlit will open the interface in your browser (typically at `http://localhost:8501`).

---

## 7. How to Use Each Feature

### Conversational Chat
- **New Chat:** Click **＋ New Chat** in the sidebar to create a fresh conversation stored in SQLite.
- **Model Selection:** Choose any locally installed Ollama model from the **Local Model** dropdown in the sidebar.
- **Starter Prompts:** On an empty chat, click any of the four welcome prompt cards to send an immediate example query.
- **Multi-Turn Memory:** Previous messages in the active session are sent to `/api/chat` so the local LLM remembers context across turns.
- **Real-Time Streaming:** Responses appear token-by-token with a loading indicator while the model starts generating.
- **Copy Response:** Click **Copy** under any assistant message to copy the Markdown text directly to your clipboard.
- **Session Management:** Use the header buttons (**Rename**, **Clear**, **Delete**) or the `⋯` menu next to any chat in the sidebar.

### Model Comparison & Experimental Evaluation
Select **Model Comparison** in the sidebar navigation to access two tabs:

1. **Quick Comparison (Single Run):**
   - Pick **Model A** and **Model B**, enter a prompt (or click a preset), and click **Run Local Comparison**.
   - Displays side-by-side responses, measured wall-clock time (`time.perf_counter()`), Ollama-reported generation speed (`tok/s`), approximate `words/sec`, and a timing breakdown table.
2. **Experimental Evaluation (Multi-Run):**
   - Configure **Model A**, **Model B**, and **Runs per Model** (default: **3 runs per model**; runs sequentially to avoid local RAM/GPU contention).
   - Automatically persists every experiment and individual run (`experiments` and `experiment_runs` tables) in `data/chatbot.db`.
   - Computes and charts **Average / Minimum / Maximum Wall-Clock Response Time**, **Average Token Generation Speed (Ollama `tok/s`)**, **Per-Run Latency Progression** (making cold-start vs. warm runs visible), **Average Output Length**, and objective **Response Consistency Observations**.
   - Clearly distinguishes **Total Wall-Clock Response Time** (end-to-end latency including model loading and prompt evaluation) from **Token Generation Speed** (decode-only `eval_count / eval_duration`).
   - Supports browsing previously saved experiments from SQLite and exporting results to **CSV** (single experiment or all stored experiments).

### System Information
- Select **System Status** in the sidebar to inspect:
  - Live Ollama connection status, version, endpoint, and CLI path.
  - Complete inventory of installed local models with family, parameter size, quantization, measured disk size, and **estimated** runtime RAM footprint.
  - Live **measured** host physical memory (`psutil`) and SQLite conversation/message counts.

---

## 8. Running the Test Suite

Run all unit tests (safe even when Ollama is offline):
```bash
.venv/bin/pytest -v
```

Run live end-to-end integration tests against your running local Ollama server:
```bash
RUN_OLLAMA_INTEGRATION=1 .venv/bin/pytest -v tests/test_app_smoke.py
```

---

## 9. Privacy & Network Architecture Notes

- **Inference and storage are local:** Chat prompts are sent to `http://localhost:11434` (your local Ollama process), and chat history is written to `data/chatbot.db` inside the project directory. No third-party AI API keys or cloud endpoints are used.
- **No external CSS/font CDNs:** `assets/styles.css` uses native system fonts and `.streamlit/config.toml` sets `gatherUsageStats = false`.
- **When internet access is used:** Downloading Python packages (`pip install`) and downloading model weights (`ollama pull <model>`) require internet access during setup. Once models are downloaded, inference works offline.

---

## 10. Known Limitations

1. **Hardware-Dependent Speed & Capacity:** Local inference speed depends heavily on RAM, unified memory bandwidth, and GPU/Neural Engine availability. On an 8 GB RAM machine, 1B–2B quantized models run smoothly, whereas 7B+ models may swap to disk and become slow.
2. **Cold-Start Load Latency in Model Comparison:** The first request to a model that is not yet cached in Ollama's memory includes model load time (`load_duration`), which increases total wall-clock latency compared to a warm model. Both `Wall Time` and `Model Load Time` are displayed separately so this effect is visible.
3. **Tokenizer Differences Across Models:** Tokens-per-second (`tok/s`) cannot be compared purely as text-length throughput across different model families (e.g., Llama vs. Qwen vs. Gemma) because each family uses a different vocabulary and tokenizer.
4. **Estimated vs. Measured Model RAM:** Host RAM (`psutil`) and on-disk model sizes are *measured*, while per-model runtime RAM requirements shown in System Status are *estimates* (`1.2 × disk size + 0.3 GiB`) because actual allocation varies with context length and KV cache settings.
5. **Context Window Cap:** To keep local generation responsive on consumer hardware, the app sends up to the most recent 30 messages (`MAX_CONTEXT_MESSAGES` in `config.py`) per request.

---

## 11. Project Team & Task Distribution

This project was developed collaboratively as a **university Generative AI course group project**. Responsibilities were divided across system architecture, local LLM integration, frontend UI/UX, database & diagnostics, and experimental evaluation & testing:

| Team Member | Role | Core Responsibilities & Modules |
| :--- | :--- | :--- |
| **Berra Ersoy** | Project Lead, System Architecture & Local LLM Backend | Overall project architecture and entry routing (`app.py`, `config.py`), local Ollama REST API integration and token streaming (`services/ollama_service.py`), chat session & multi-turn context orchestration (`services/chat_service.py`), repository setup and integration coordination. |
| **Simge Durak** | Frontend Development & UI/UX Design | Minimalist visual theme and custom styling (`assets/styles.css`, `.streamlit/config.toml`), conversational chat interface with starter prompts, timestamps, and copy action (`components/chat_interface.py`), sidebar navigation & session management (`components/sidebar.py`), shared UI helpers (`components/ui_helpers.py`). |
| **Aslı Sıla Çaralan** | Database Engineering & System Diagnostics | SQLite relational schema and persistence layer for conversations, messages, and experiment records (`database/db.py`), System Information & measured vs. estimated RAM diagnostics (`services/system_service.py`, `components/system_status.py`), offline/error-handling verification. |
| **Duygu Dağ** | Model Comparison, Experimental Evaluation & QA | Quick Comparison and multi-run Experimental Evaluation engine, latency/throughput statistics, consistency analysis, Altair comparison charts, and CSV export (`services/comparison_service.py`, `components/model_comparison.py`), automated unit & integration test suite (`tests/`), documentation and experimental limitations analysis (`README.md`). |
