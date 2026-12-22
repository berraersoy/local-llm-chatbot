"""Reusable UI helpers: CSS loader, timestamp formatting, copy button, and setup guide."""

from __future__ import annotations

import html
import json
from datetime import datetime
from typing import Optional

import streamlit as st

from config import RECOMMENDED_MODELS, STYLES_PATH
from services.ollama_service import OllamaHealth


def load_custom_css() -> None:
    """Inject local stylesheet from assets/styles.css."""
    if STYLES_PATH.is_file():
        css_text = STYLES_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def format_timestamp(iso_str: str) -> str:
    """Convert an ISO-8601 UTC timestamp to a clean local time string."""
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str)
        local_dt = dt.astimezone()
        now_local = datetime.now().astimezone()
        if local_dt.date() == now_local.date():
            return local_dt.strftime("%H:%M")
        return local_dt.strftime("%b %d, %H:%M")
    except ValueError:
        return iso_str


def escape_html(text: str) -> str:
    """Escape text for safe HTML interpolation."""
    return html.escape(text or "", quote=True)


def render_copy_button(text: str, button_id: str, label: str = "Copy response") -> None:
    """
    Render a lightweight client-side Copy-to-Clipboard button.

    Runs entirely in the browser without triggering a Streamlit page rerun.
    """
    safe_json = json.dumps(text).replace("</", "<\\/")
    safe_id = html.escape(button_id, quote=True)
    safe_label = html.escape(label, quote=True)

    snippet = f"""
    <div style="display:flex; align-items:center; margin:0; padding:0;">
      <button id="btn-{safe_id}" type="button" style="
        display:inline-flex;
        align-items:center;
        gap:5px;
        padding:4px 10px;
        font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
        font-size:12px;
        font-weight:500;
        color:#4B5563;
        background:#F9FAFB;
        border:1px solid #E5E7EB;
        border-radius:7px;
        cursor:pointer;
        transition:all 0.15s ease;
      "
      onmouseover="this.style.borderColor='#DDD6FE';this.style.background='#F3F0FF';this.style.color='#6D28D9';"
      onmouseout="if(!this.dataset.copied){{this.style.borderColor='#E5E7EB';this.style.background='#F9FAFB';this.style.color='#4B5563';}}"
      >
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
        </svg>
        <span id="lbl-{safe_id}">{safe_label}</span>
      </button>
    </div>
    <script>
      (function() {{
        const btn = document.getElementById("btn-{safe_id}");
        const lbl = document.getElementById("lbl-{safe_id}");
        const content = {safe_json};
        btn.addEventListener("click", async function() {{
          let ok = false;
          try {{
            if (navigator.clipboard && navigator.clipboard.writeText) {{
              await navigator.clipboard.writeText(content);
              ok = true;
            }}
          }} catch (e) {{
            ok = false;
          }}
          if (!ok) {{
            try {{
              const ta = document.createElement("textarea");
              ta.value = content;
              ta.style.position = "fixed";
              ta.style.opacity = "0";
              document.body.appendChild(ta);
              ta.focus();
              ta.select();
              ok = document.execCommand("copy");
              document.body.removeChild(ta);
            }} catch (e) {{
              ok = false;
            }}
          }}
          if (ok) {{
            btn.dataset.copied = "1";
            lbl.textContent = "Copied";
            btn.style.background = "#ECFDF5";
            btn.style.borderColor = "#A7F3D0";
            btn.style.color = "#047857";
            setTimeout(function() {{
              delete btn.dataset.copied;
              lbl.textContent = "{safe_label}";
              btn.style.background = "#F9FAFB";
              btn.style.borderColor = "#E5E7EB";
              btn.style.color = "#4B5563";
            }}, 1800);
          }} else {{
            lbl.textContent = "Copy failed";
            setTimeout(function() {{ lbl.textContent = "{safe_label}"; }}, 1800);
          }}
        }});
      }})();
    </script>
    """
    if hasattr(st, "iframe"):
        st.iframe(snippet, height=34)
    else:
        import streamlit.components.v1 as components

        components.html(snippet, height=34)


def render_ollama_setup_banner(
    health: OllamaHealth,
    has_models: bool,
    retry_key: str = "retry_ollama",
) -> None:
    """Display clear, actionable instructions when Ollama is offline or no models exist."""
    if not health.server_running:
        title = (
            "Ollama is installed, but the local server is not running"
            if health.cli_installed
            else "Local Ollama runtime is not running or not installed"
        )
        st.error(
            f"**{title}**\n\n"
            f"{health.error_message or 'Unable to connect to local Ollama.'}\n\n"
            "This application runs exclusively against your local Ollama runtime and "
            "does not fall back to cloud AI APIs."
        )
    elif not has_models:
        st.warning(
            "**Ollama is running, but no local models are installed yet.**\n\n"
            "Download at least one open-source model in your terminal, then click "
            "**Refresh Models**."
        )
    else:
        return

    with st.expander("Installation & Model Download Instructions", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**1. Install & Start Ollama**")
            st.code(
                "# macOS (Homebrew)\n"
                "brew install ollama\n\n"
                "# Start local Ollama server\n"
                "ollama serve",
                language="bash",
            )
            st.caption(
                "You can also download the desktop installer for macOS, Windows, or Linux "
                "from https://ollama.com/download."
            )
        with col2:
            st.markdown("**2. Download Open-Source Models**")
            st.code(
                "# Lightweight models (great for 8 GB RAM laptops)\n"
                "ollama pull llama3.2:1b\n"
                "ollama pull qwen2.5:1.5b\n"
                "ollama pull gemma2:2b",
                language="bash",
            )
            st.caption("Download two models to unlock side-by-side Model Comparison.")

        if st.button("Retry Connection / Refresh Models", key=retry_key, type="primary"):
            st.rerun()


def render_recommended_models_table() -> None:
    """Render a clean reference list of recommended open-source local models."""
    rows = []
    for item in RECOMMENDED_MODELS:
        rows.append(
            {
                "Model": item["name"],
                "Family": item["family"],
                "Approx. Download": item["size"],
                "Hardware Target": item["ram"],
                "Install Command": item["command"],
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True)
