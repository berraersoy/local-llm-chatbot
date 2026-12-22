"""System Information & Ollama Diagnostics view."""

from __future__ import annotations

import streamlit as st

from components.ui_helpers import (
    escape_html,
    render_ollama_setup_banner,
    render_recommended_models_table,
)
from database.db import ChatDatabase
from services.ollama_service import OllamaService
from services.system_service import (
    collect_system_status,
    estimate_model_runtime_ram_gb,
)


def render_system_status(
    ollama: OllamaService,
    db: ChatDatabase,
    selected_model: str,
) -> None:
    """Render live Ollama connectivity, installed models, memory diagnostics, and setup guide."""
    snapshot = collect_system_status(
        ollama=ollama,
        db=db,
        selected_model=selected_model,
    )
    health = snapshot.ollama_health

    header_col, btn_col = st.columns([5, 1.2], vertical_alignment="center")
    with header_col:
        st.markdown(
            """
            <div class="lm-page-header" style="margin-bottom:0;">
                <div>
                    <h2 class="lm-page-title">System Information</h2>
                    <p class="lm-page-subtitle">
                        Live status of the local Ollama runtime, installed open-source models, SQLite storage, and host memory.
                    </p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with btn_col:
        if st.button("Refresh Status", key="sys_refresh_btn", width="stretch"):
            st.rerun()

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    if not health.server_running or not snapshot.models:
        render_ollama_setup_banner(
            health=health,
            has_models=bool(snapshot.models),
            retry_key="sys_retry_ollama",
        )

    # Top KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        status_text = "Online" if health.server_running else "Offline"
        status_color = "#047857" if health.server_running else "#B91C1C"
        version_hint = (
            f"Ollama v{health.version}"
            if health.version
            else ("CLI detected" if health.cli_installed else "CLI not detected")
        )
        st.markdown(
            f"""
            <div class="lm-metric-tile">
                <div class="lm-metric-label">Ollama Runtime</div>
                <div class="lm-metric-value" style="color:{status_color};">{status_text}</div>
                <div class="lm-metric-hint">{escape_html(version_hint)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="lm-metric-tile">
                <div class="lm-metric-label">Local Models</div>
                <div class="lm-metric-value">{len(snapshot.models)}</div>
                <div class="lm-metric-hint">Detected via /api/tags</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        active_label = snapshot.selected_model or "None"
        st.markdown(
            f"""
            <div class="lm-metric-tile">
                <div class="lm-metric-label">Selected Model</div>
                <div class="lm-metric-value" style="font-size:16px; color:#6D28D9;">{escape_html(active_label)}</div>
                <div class="lm-metric-hint">Active chat inference target</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        app_state = "Ready" if (health.server_running and snapshot.models) else "Setup Required"
        st.markdown(
            f"""
            <div class="lm-metric-tile">
                <div class="lm-metric-label">Application Status</div>
                <div class="lm-metric-value" style="font-size:18px;">{app_state}</div>
                <div class="lm-metric-hint">{snapshot.conversation_count} chats · {snapshot.message_count} messages</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

    # System Memory section (clearly separating Measured vs Estimated)
    st.markdown(
        '#### System Memory <span class="lm-tag-measured">Measured via psutil</span>',
        unsafe_allow_html=True,
    )
    if snapshot.memory is not None:
        mem = snapshot.memory
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Physical RAM (Measured)", f"{mem.total_ram_gb:.2f} GiB")
        m2.metric("Available RAM (Measured)", f"{mem.available_ram_gb:.2f} GiB")
        m3.metric("System Memory Used (Measured)", f"{mem.used_percent:.1f}%")
        m4.metric("App Process RSS (Measured)", f"{mem.process_rss_mb:.1f} MiB")
        st.progress(min(max(mem.used_percent / 100.0, 0.0), 1.0))
        st.caption(
            "Host memory figures above are live measurements read from the operating system via `psutil`. "
            "Note: Ollama runs in its own separate process, so model weights loaded during inference are "
            "reflected in system-wide Used RAM rather than the Streamlit App Process RSS."
        )
    else:
        st.info("System memory readings are unavailable in this environment.")

    st.divider()

    # Available local models with measured disk size vs estimated runtime RAM
    st.markdown(
        '#### Locally Installed Models '
        '<span class="lm-tag-measured">Disk Size: Measured</span> '
        '<span class="lm-tag-estimated">Runtime RAM: Estimated</span>',
        unsafe_allow_html=True,
    )
    if snapshot.models_error:
        st.error(snapshot.models_error)
    elif snapshot.models:
        model_rows = []
        for model in snapshot.models:
            est_ram = estimate_model_runtime_ram_gb(model.size_bytes)
            model_rows.append(
                {
                    "Model Name": model.name,
                    "Family": model.family,
                    "Parameters": model.parameter_size,
                    "Quantization": model.quantization_level,
                    "Disk Size (Measured)": f"{model.size_gb:.2f} GiB",
                    "Est. Runtime RAM (Estimated)": f"~{est_ram:.2f} GiB",
                    "Selected": "Active" if model.name == snapshot.selected_model else "",
                }
            )
        st.dataframe(model_rows, width="stretch", hide_index=True)
        st.caption(
            "**Estimated Runtime RAM** is calculated heuristically as `1.2 × on-disk model size + 0.3 GiB` "
            "to account for quantized weight loading and context/KV cache buffers. Actual memory usage depends "
            "on context length, batch size, and Ollama runtime settings."
        )
    else:
        st.info("No local models found in Ollama yet.")

    st.divider()

    # Runtime & Architecture Details
    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("#### Runtime & Storage Configuration")
        with st.container(border=True):
            st.markdown(
                f"""
                - **Ollama Endpoint:** `{escape_html(health.base_url)}`
                - **Ollama CLI Path:** `{escape_html(health.cli_path or "Not found in PATH")}`
                - **Operating System:** `{escape_html(snapshot.os_info)}` (`{escape_html(snapshot.architecture)}`)
                - **Python / Streamlit:** `Python {escape_html(snapshot.python_version)}` · `Streamlit {escape_html(st.__version__)}`
                - **SQLite Database:** `{escape_html(snapshot.db_path)}`
                - **Cloud AI Fallback:** `Disabled (strictly local Ollama integration)`
                """
            )
    with right_col:
        st.markdown("#### Recommended Open-Source Models")
        render_recommended_models_table()
        st.caption(
            "Run any `ollama pull <model>` command in a terminal, then click **Refresh Status**."
        )
