"""Model Comparison & Experimental Evaluation dashboard for local Ollama models."""

from __future__ import annotations

from typing import Any

import streamlit as st

from components.ui_helpers import (
    escape_html,
    format_timestamp,
    render_copy_button,
    render_ollama_setup_banner,
)
from config import (
    COMPARISON_PROMPT_PRESETS,
    DEFAULT_EXPERIMENT_RUNS,
    DEFAULT_SYSTEM_PROMPT,
    MAX_EXPERIMENT_RUNS,
    MIN_EXPERIMENT_RUNS,
)
from database.db import ExperimentRunRecord, utc_now_iso
from services.comparison_service import (
    ComparisonResult,
    ComparisonService,
    ExperimentEvaluationResult,
    ModelComparisonEntry,
    ModelExperimentSummary,
)
from services.ollama_service import LocalModelInfo, OllamaHealth

# Minimalist palette consistent with LocalMind (purple accent + neutral slate)
COLOR_MODEL_A = "#6D28D9"
COLOR_MODEL_B = "#64748B"


def _format_seconds(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.2f} s"


def _format_rate(value: float | None, unit: str) -> str:
    if value is None:
        return "N/A"
    return f"{value:.1f} {unit}"


def _format_float(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def _slot_label(slot: str, model_name: str, same_model: bool) -> str:
    """Ensure distinct chart labels even if the user selects the same model in both slots."""
    if same_model:
        return f"Model {slot}: {model_name}"
    return f"{model_name} ({slot})"


# =============================================================================
# Tab 1: Existing Quick Single-Run Comparison (preserved intact)
# =============================================================================


def _render_model_result_card(entry: ModelComparisonEntry, card_key: str) -> None:
    """Render one side of the side-by-side comparison response layout."""
    with st.container(border=True):
        speed_label = (
            f"{entry.tokens_per_second:.1f} tok/s"
            if entry.tokens_per_second is not None
            else (
                f"~{entry.approx_words_per_second:.1f} words/s"
                if entry.approx_words_per_second is not None
                else "N/A"
            )
        )
        time_label = f"{entry.wall_time_seconds:.2f} s" if entry.succeeded else "Failed"

        st.markdown(
            f"""
            <div class="lm-compare-header">
                <span class="lm-compare-model">{escape_html(entry.model_name)}</span>
                <div style="display:flex; gap:6px; flex-wrap:wrap;">
                    <span class="lm-compare-stat">Time: {escape_html(time_label)}</span>
                    <span class="lm-compare-stat">Speed: {escape_html(speed_label)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not entry.succeeded:
            st.error(entry.error or "Model generation failed.")
            return

        if entry.response_text.strip():
            st.markdown(entry.response_text)
            render_copy_button(
                entry.response_text,
                button_id=f"cmp_{card_key}",
                label="Copy response",
            )
        else:
            st.warning("Model returned an empty response.")


def _render_comparison_results(result: ComparisonResult) -> None:
    """Render summary KPI strip, side-by-side responses, timing breakdown, and methodology note."""
    st.markdown(
        f"#### Comparison Results "
        f"<span style='font-size:12px; font-weight:400; color:#6B7280;'>"
        f"· {escape_html(format_timestamp(result.created_at))}</span>",
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        faster_text = result.faster_model or "N/A"
        delta_hint = (
            f"Faster by {result.wall_time_delta_seconds:.2f} s (wall time)"
            if result.wall_time_delta_seconds is not None and result.faster_model != "Tie"
            else "Measured end-to-end wall clock"
        )
        st.markdown(
            f"""
            <div class="lm-metric-tile">
                <div class="lm-metric-label">Faster (Wall Time)</div>
                <div class="lm-metric-value" style="font-size:16px; color:#6D28D9;">{escape_html(faster_text)}</div>
                <div class="lm-metric-hint">{escape_html(delta_hint)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k2:
        val_a = f"{result.entry_a.wall_time_seconds:.2f} s" if result.entry_a.succeeded else "Error"
        hint_a = (
            f"{result.entry_a.tokens_per_second:.1f} tok/s (Ollama eval)"
            if result.entry_a.tokens_per_second is not None
            else "Generation throughput N/A"
        )
        st.markdown(
            f"""
            <div class="lm-metric-tile">
                <div class="lm-metric-label">Model A · {escape_html(result.entry_a.model_name)}</div>
                <div class="lm-metric-value">{escape_html(val_a)}</div>
                <div class="lm-metric-hint">{escape_html(hint_a)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k3:
        val_b = f"{result.entry_b.wall_time_seconds:.2f} s" if result.entry_b.succeeded else "Error"
        hint_b = (
            f"{result.entry_b.tokens_per_second:.1f} tok/s (Ollama eval)"
            if result.entry_b.tokens_per_second is not None
            else "Generation throughput N/A"
        )
        st.markdown(
            f"""
            <div class="lm-metric-tile">
                <div class="lm-metric-label">Model B · {escape_html(result.entry_b.model_name)}</div>
                <div class="lm-metric-value">{escape_html(val_b)}</div>
                <div class="lm-metric-hint">{escape_html(hint_b)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k4:
        words_summary = f"{result.entry_a.word_count} vs {result.entry_b.word_count}"
        st.markdown(
            f"""
            <div class="lm-metric-tile">
                <div class="lm-metric-label">Output Length (Words)</div>
                <div class="lm-metric-value">{escape_html(words_summary)}</div>
                <div class="lm-metric-hint">Model A vs Model B</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        _render_model_result_card(result.entry_a, card_key="model_a")
    with col_b:
        _render_model_result_card(result.entry_b, card_key="model_b")

    st.markdown("##### Measured Timing & Throughput Breakdown")
    breakdown_rows = []
    for label, entry in [("Model A", result.entry_a), ("Model B", result.entry_b)]:
        breakdown_rows.append(
            {
                "Slot": label,
                "Model": entry.model_name,
                "Status": "Success" if entry.succeeded else "Failed",
                "Wall Time (Total)": _format_seconds(
                    entry.wall_time_seconds if entry.succeeded else None
                ),
                "Model Load Time": _format_seconds(entry.load_duration_seconds),
                "Prompt Eval Time": _format_seconds(entry.prompt_eval_duration_seconds),
                "Generation Time": _format_seconds(entry.eval_duration_seconds),
                "Output Tokens (Ollama)": entry.eval_count if entry.eval_count is not None else "N/A",
                "Gen Speed (Ollama tok/s)": _format_rate(entry.tokens_per_second, "tok/s"),
                "Approx. Speed (words/s)": _format_rate(entry.approx_words_per_second, "words/s"),
                "Output Words": entry.word_count,
            }
        )
    st.dataframe(breakdown_rows, width="stretch", hide_index=True)

    with st.expander("Measurement Methodology & Limitations", expanded=False):
        st.markdown(
            """
            - **Sequential Execution:** Both models are run one after the other on the same machine so they do not compete for unified RAM, CPU, or GPU bandwidth simultaneously.
            - **Wall-Clock Time (`Wall Time`):** Measured locally using Python's `time.perf_counter()` around each HTTP request to Ollama. It includes model loading into RAM (if cold), prompt evaluation, and token generation.
            - **Cold-Start Model Loading (`Model Load Time`):** If a model is not already loaded in Ollama's memory cache, the first run includes disk-to-RAM load latency, which can make a cold model appear slower than a warm model.
            - **Generation Speed (`tok/s`):** Calculated strictly from Ollama's returned `eval_count / (eval_duration / 1e9)` when provided. Because different open-source families (e.g., Llama, Qwen, Gemma) use different tokenizers, 100 tokens does not equal the exact same number of words across models.
            - **Approximate Words/sec:** Computed as `word_count / wall_time_seconds` to give an intuitive human-readable throughput approximation; this includes prompt processing and model load overhead.
            """
        )


def _render_quick_comparison_tab(
    comparison_service: ComparisonService,
    model_names: list[str],
) -> None:
    """Render the original single-run Quick Comparison workflow."""
    with st.container(border=True):
        sel_col1, sel_col2 = st.columns(2)
        with sel_col1:
            model_a = st.selectbox(
                "Model A",
                options=model_names,
                index=0,
                key="compare_model_a",
            )
        with sel_col2:
            default_b_index = 1 if len(model_names) > 1 else 0
            model_b = st.selectbox(
                "Model B",
                options=model_names,
                index=default_b_index,
                key="compare_model_b",
            )

        if model_a == model_b and len(model_names) > 1:
            st.caption("Tip: Select two different models to compare architecture quality and speed.")

        st.markdown(
            '<div style="font-size:12px; font-weight:600; color:#6B7280; margin:6px 0;">Quick comparison prompts</div>',
            unsafe_allow_html=True,
        )
        preset_cols = st.columns(len(COMPARISON_PROMPT_PRESETS))
        for idx, preset in enumerate(COMPARISON_PROMPT_PRESETS):
            with preset_cols[idx]:
                if st.button(
                    preset["label"],
                    key=f"cmp_preset_{idx}",
                    width="stretch",
                ):
                    st.session_state.compare_prompt_text = preset["prompt"]
                    st.rerun()

        prompt_text = st.text_area(
            "Shared Prompt",
            key="compare_prompt_text",
            height=110,
            placeholder="Enter a prompt to test both locally installed models...",
        )

        with st.expander("Optional System Prompt", expanded=False):
            custom_system_prompt = st.text_area(
                "System Prompt",
                value=DEFAULT_SYSTEM_PROMPT,
                height=75,
                key="compare_system_prompt",
                label_visibility="collapsed",
            )

        run_clicked = st.button(
            "Run Local Comparison",
            key="run_comparison_btn",
            type="primary",
        )

    if run_clicked:
        if not (prompt_text or "").strip():
            st.warning("Please enter a prompt before running a comparison.")
        else:
            status_box = st.empty()
            progress_bar = st.progress(0)

            status_box.info(f"Step 1/2: Running `{model_a}` locally on your computer…")
            entry_a = comparison_service.run_single_model(
                model_name=model_a,
                prompt=prompt_text,
                system_prompt=custom_system_prompt,
            )
            progress_bar.progress(50)

            status_box.info(f"Step 2/2: Running `{model_b}` locally on your computer…")
            entry_b = comparison_service.run_single_model(
                model_name=model_b,
                prompt=prompt_text,
                system_prompt=custom_system_prompt,
            )
            progress_bar.progress(100)
            status_box.empty()
            progress_bar.empty()

            faster_model = None
            delta = None
            if entry_a.succeeded and entry_b.succeeded:
                delta = abs(entry_a.wall_time_seconds - entry_b.wall_time_seconds)
                if entry_a.wall_time_seconds < entry_b.wall_time_seconds:
                    faster_model = entry_a.model_name
                elif entry_b.wall_time_seconds < entry_a.wall_time_seconds:
                    faster_model = entry_b.model_name
                else:
                    faster_model = "Tie"

            st.session_state.last_comparison_result = ComparisonResult(
                prompt=prompt_text.strip(),
                created_at=utc_now_iso(),
                entry_a=entry_a,
                entry_b=entry_b,
                faster_model=faster_model,
                wall_time_delta_seconds=delta,
            )

    last_result: ComparisonResult | None = st.session_state.get("last_comparison_result")
    if last_result is not None:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        _render_comparison_results(last_result)


# =============================================================================
# Tab 2: Professional Multi-Run Experimental Evaluation
# =============================================================================


def _build_avg_wall_time_chart(
    summary_a: ModelExperimentSummary,
    summary_b: ModelExperimentSummary,
    same_model: bool,
) -> Any:
    """Build minimalist Altair bar chart for average wall-clock time with min–max range."""
    import altair as alt
    import pandas as pd

    rows = []
    for summary, color in [(summary_a, COLOR_MODEL_A), (summary_b, COLOR_MODEL_B)]:
        if summary.avg_wall_time_seconds is not None:
            rows.append(
                {
                    "Model": _slot_label(summary.model_slot, summary.model_name, same_model),
                    "Avg (s)": round(summary.avg_wall_time_seconds, 3),
                    "Min (s)": round(summary.min_wall_time_seconds or 0.0, 3),
                    "Max (s)": round(summary.max_wall_time_seconds or 0.0, 3),
                    "Label": f"{summary.avg_wall_time_seconds:.2f} s",
                    "Color": color,
                }
            )

    if not rows:
        return None

    df = pd.DataFrame(rows)
    domain = df["Model"].tolist()
    range_colors = df["Color"].tolist()
    y_max = max(df["Max (s)"].max(), df["Avg (s)"].max()) * 1.22

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=56)
        .encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=180)),
            y=alt.Y(
                "Avg (s):Q",
                title="Total Wall-Clock Time (seconds)",
                scale=alt.Scale(domain=[0, max(y_max, 0.5)]),
            ),
            color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Avg (s):Q", format=".2f", title="Average (s)"),
                alt.Tooltip("Min (s):Q", format=".2f", title="Min (s)"),
                alt.Tooltip("Max (s):Q", format=".2f", title="Max (s)"),
            ],
        )
    )

    error_rule = (
        alt.Chart(df)
        .mark_rule(color="#111827", strokeWidth=1.8)
        .encode(
            x=alt.X("Model:N"),
            y=alt.Y("Min (s):Q"),
            y2=alt.Y2("Max (s):Q"),
        )
    )

    labels = (
        alt.Chart(df)
        .mark_text(dy=-10, fontSize=12, fontWeight=600, color="#111827")
        .encode(
            x=alt.X("Model:N"),
            y=alt.Y("Max (s):Q"),
            text="Label:N",
        )
    )

    return (
        (bars + error_rule + labels)
        .properties(height=265)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#ECEEF2", domainColor="#D1D5DB", labelColor="#374151", titleColor="#4B5563")
    )


def _build_avg_tps_chart(
    summary_a: ModelExperimentSummary,
    summary_b: ModelExperimentSummary,
    same_model: bool,
) -> Any:
    """Build minimalist Altair bar chart for average Ollama token generation speed (tok/s)."""
    import altair as alt
    import pandas as pd

    rows = []
    for summary, color in [(summary_a, COLOR_MODEL_A), (summary_b, COLOR_MODEL_B)]:
        if summary.avg_tokens_per_second is not None:
            rows.append(
                {
                    "Model": _slot_label(summary.model_slot, summary.model_name, same_model),
                    "Avg (tok/s)": round(summary.avg_tokens_per_second, 2),
                    "Min (tok/s)": round(summary.min_tokens_per_second or 0.0, 2),
                    "Max (tok/s)": round(summary.max_tokens_per_second or 0.0, 2),
                    "Label": f"{summary.avg_tokens_per_second:.1f} tok/s",
                    "Color": color,
                }
            )

    if not rows:
        return None

    df = pd.DataFrame(rows)
    domain = df["Model"].tolist()
    range_colors = df["Color"].tolist()
    y_max = df["Avg (tok/s)"].max() * 1.22

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=56)
        .encode(
            x=alt.X("Model:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=180)),
            y=alt.Y(
                "Avg (tok/s):Q",
                title="Generation Speed (Ollama tok/s)",
                scale=alt.Scale(domain=[0, max(y_max, 1.0)]),
            ),
            color=alt.Color("Model:N", scale=alt.Scale(domain=domain, range=range_colors), legend=None),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Avg (tok/s):Q", format=".1f", title="Average (tok/s)"),
                alt.Tooltip("Min (tok/s):Q", format=".1f", title="Min (tok/s)"),
                alt.Tooltip("Max (tok/s):Q", format=".1f", title="Max (tok/s)"),
            ],
        )
    )

    labels = (
        alt.Chart(df)
        .mark_text(dy=-10, fontSize=12, fontWeight=600, color="#111827")
        .encode(
            x=alt.X("Model:N"),
            y=alt.Y("Avg (tok/s):Q"),
            text="Label:N",
        )
    )

    return (
        (bars + labels)
        .properties(height=265)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#ECEEF2", domainColor="#D1D5DB", labelColor="#374151", titleColor="#4B5563")
    )


def _build_per_run_latency_chart(
    runs_a: list[ExperimentRunRecord],
    runs_b: list[ExperimentRunRecord],
    same_model: bool,
) -> Any:
    """Build per-run wall-clock latency chart highlighting cold-start vs warm runs."""
    import altair as alt
    import pandas as pd

    rows = []
    for run in [*runs_a, *runs_b]:
        if not run.succeeded:
            continue
        rows.append(
            {
                "Run": f"Run {run.run_index}",
                "RunOrder": run.run_index,
                "Model": _slot_label(run.model_slot, run.model_name, same_model),
                "Slot": run.model_slot,
                "Wall Time (s)": round(run.wall_time_seconds, 3),
                "Load Time (s)": (
                    round(run.load_duration_seconds, 3)
                    if run.load_duration_seconds is not None
                    else None
                ),
                "Gen Speed (tok/s)": (
                    round(run.tokens_per_second, 1)
                    if run.tokens_per_second is not None
                    else None
                ),
            }
        )

    if not rows:
        return None

    df = pd.DataFrame(rows)
    models_order = list(dict.fromkeys(df["Model"].tolist()))
    palette = [COLOR_MODEL_A, COLOR_MODEL_B][: len(models_order)]

    chart = (
        alt.Chart(df)
        .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2.5)
        .encode(
            x=alt.X("Run:N", sort=alt.EncodingSortField(field="RunOrder", order="ascending"), title="Sequential Run"),
            y=alt.Y("Wall Time (s):Q", title="Wall-Clock Time (seconds)"),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(domain=models_order, range=palette),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Model:N"),
                alt.Tooltip("Run:N"),
                alt.Tooltip("Wall Time (s):Q", format=".2f"),
                alt.Tooltip("Load Time (s):Q", format=".2f"),
                alt.Tooltip("Gen Speed (tok/s):Q", format=".1f"),
            ],
        )
        .properties(height=225)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#ECEEF2", domainColor="#D1D5DB", labelColor="#374151", titleColor="#4B5563")
    )
    return chart


def _render_consistency_card(summary: ModelExperimentSummary) -> None:
    """Render factual, measured consistency observations for one model."""
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="lm-compare-header">
                <span class="lm-compare-model">Model {escape_html(summary.model_slot)} · {escape_html(summary.model_name)}</span>
                <span class="lm-compare-stat">{summary.succeeded_runs}/{summary.total_runs} succeeded</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for note in summary.consistency_observations:
            st.markdown(f"- {note}")


def _render_experiment_results(
    result: ExperimentEvaluationResult,
    comparison_service: ComparisonService,
) -> None:
    """Render complete statistical summary, charts, consistency notes, run records, and limitations."""
    exp = result.experiment
    sum_a = result.summary_a
    sum_b = result.summary_b
    same_model = exp.model_a == exp.model_b

    st.markdown(
        f"#### Evaluation Results "
        f"<span style='font-size:12px; font-weight:400; color:#6B7280;'>"
        f"· {escape_html(format_timestamp(exp.created_at))} · "
        f"{exp.runs_per_model} runs per model · Saved in SQLite</span>",
        unsafe_allow_html=True,
    )
    st.caption(f"**Prompt evaluated:** {exp.prompt}")

    # Explicit distinction between Total Wall-Clock Response Time vs Token Generation Speed
    st.markdown(
        """
        <div class="lm-callout">
            <strong>Wall-Clock Response Time vs. Token Generation Speed:</strong>
            <strong>Total Wall-Clock Response Time (s)</strong> is measured end-to-end with
            <code>time.perf_counter()</code> and includes cold-start model weight loading into RAM,
            prompt evaluation, and output generation.
            <strong>Token Generation Speed (tok/s)</strong> measures decode-only throughput reported
            by Ollama (<code>eval_count / eval_duration</code>), excluding model load and prompt
            processing overhead. A model can have high decode speed yet higher wall-clock time if
            it generates longer answers or incurs a cold-start load penalty.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Objective Summary Statistics Table
    st.markdown("##### Aggregate Statistics Across Runs")
    summary_rows = []
    for summary in (sum_a, sum_b):
        avg_len_str = (
            f"{summary.avg_word_count:.1f} words ({summary.avg_char_count:.0f} chars)"
            if summary.avg_word_count is not None and summary.avg_char_count is not None
            else "N/A"
        )
        summary_rows.append(
            {
                "Slot": f"Model {summary.model_slot}",
                "Model": summary.model_name,
                "Succeeded": f"{summary.succeeded_runs}/{summary.total_runs}",
                "Avg Wall Time": _format_seconds(summary.avg_wall_time_seconds),
                "Min Wall Time": _format_seconds(summary.min_wall_time_seconds),
                "Max Wall Time": _format_seconds(summary.max_wall_time_seconds),
                "Avg Gen Speed (Ollama)": _format_rate(summary.avg_tokens_per_second, "tok/s"),
                "Avg Output Length": avg_len_str,
                "Avg Output Tokens": _format_float(summary.avg_eval_tokens, 1),
            }
        )
    st.dataframe(summary_rows, width="stretch", hide_index=True)

    # Comparison Charts: Average Wall-Clock Response Time & Average Token Generation Speed
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        with st.container(border=True):
            st.markdown("**Average Total Wall-Clock Response Time**")
            st.caption("End-to-end latency in seconds (lower is faster; vertical line shows min–max range).")
            wall_chart = _build_avg_wall_time_chart(sum_a, sum_b, same_model=same_model)
            if wall_chart is not None:
                st.altair_chart(wall_chart, width="stretch")
            else:
                st.info("No successful runs available to chart wall-clock response time.")

    with chart_col2:
        with st.container(border=True):
            st.markdown("**Average Token Generation Speed**")
            st.caption("Decode-only rate from Ollama `eval_count / eval_duration` (higher is faster).")
            tps_chart = _build_avg_tps_chart(sum_a, sum_b, same_model=same_model)
            if tps_chart is not None:
                st.altair_chart(tps_chart, width="stretch")
            else:
                st.info("Ollama did not report `eval_count` / `eval_duration` for these runs.")

    # Per-run latency progression chart (cold-start vs warm runs)
    per_run_chart = _build_per_run_latency_chart(result.runs_a, result.runs_b, same_model=same_model)
    if per_run_chart is not None:
        with st.container(border=True):
            st.markdown("**Per-Run Wall-Clock Latency Progression**")
            st.caption(
                "Shows Run 1 through Run N sequentially for each model, making cold-start weight "
                "loading on Run 1 visible compared with warm subsequent runs."
            )
            st.altair_chart(per_run_chart, width="stretch")

    # Response Consistency Observations
    st.markdown("##### Response Consistency Observations")
    cons_col1, cons_col2 = st.columns(2)
    with cons_col1:
        _render_consistency_card(sum_a)
    with cons_col2:
        _render_consistency_card(sum_b)

    # Per-Run Measured Data Table
    st.markdown("##### Individual Run Measurements (Stored in SQLite)")
    run_rows = []
    for run in [*result.runs_a, *result.runs_b]:
        run_rows.append(
            {
                "Slot": f"Model {run.model_slot}",
                "Model": run.model_name,
                "Run #": run.run_index,
                "Status": "Success" if run.succeeded else f"Failed: {run.error or 'Error'}",
                "Wall Time (s)": _format_seconds(run.wall_time_seconds if run.succeeded else None),
                "Load Time (s)": _format_seconds(run.load_duration_seconds),
                "Prompt Eval (s)": _format_seconds(run.prompt_eval_duration_seconds),
                "Gen Time (s)": _format_seconds(run.eval_duration_seconds),
                "Output Tokens": run.eval_count if run.eval_count is not None else "N/A",
                "Gen Speed (tok/s)": _format_rate(run.tokens_per_second, "tok/s"),
                "Words": run.word_count,
                "Chars": run.char_count,
                "Timestamp": format_timestamp(run.created_at),
            }
        )
    st.dataframe(run_rows, width="stretch", hide_index=True)

    # Inspect actual generated responses per run
    with st.expander("Inspect Generated Responses by Run", expanded=False):
        out_tab_a, out_tab_b = st.tabs(
            [f"Model A · {exp.model_a}", f"Model B · {exp.model_b}"]
        )
        with out_tab_a:
            for run in result.runs_a:
                st.markdown(
                    f"**Run {run.run_index}** — "
                    f"`{_format_seconds(run.wall_time_seconds if run.succeeded else None)}` · "
                    f"`{_format_rate(run.tokens_per_second, 'tok/s')}` · `{run.word_count} words`"
                )
                if run.succeeded:
                    st.markdown(run.response_text)
                else:
                    st.error(run.error or "Run failed.")
                st.divider()
        with out_tab_b:
            for run in result.runs_b:
                st.markdown(
                    f"**Run {run.run_index}** — "
                    f"`{_format_seconds(run.wall_time_seconds if run.succeeded else None)}` · "
                    f"`{_format_rate(run.tokens_per_second, 'tok/s')}` · `{run.word_count} words`"
                )
                if run.succeeded:
                    st.markdown(run.response_text)
                else:
                    st.error(run.error or "Run failed.")
                st.divider()

    # CSV Export Controls
    exp_csv = comparison_service.export_experiment_csv(result)
    all_csv = comparison_service.export_all_experiments_csv()
    exp_short_id = exp.id[:8]

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Export This Experiment (CSV)",
            data=exp_csv.encode("utf-8"),
            file_name=f"localmind_experiment_{exp_short_id}.csv",
            mime="text/csv",
            key=f"dl_exp_csv_{exp.id}",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            label="Export All Stored Experiments (CSV)",
            data=all_csv.encode("utf-8"),
            file_name="localmind_all_experiments.csv",
            mime="text/csv",
            key="dl_all_exp_csv",
            width="stretch",
        )

    # Concise Experimental Limitations Section
    with st.expander("Experimental Limitations", expanded=True):
        st.markdown(
            """
            - **Model Size & Quantization:** Parameter count (e.g., 1B vs. 1.5B vs. 3B) and quantization format (e.g., Q4_K_M vs. Q8_0) directly impact both latency and output quality; faster models are not necessarily more accurate.
            - **Local Hardware & Background Load:** Measurements reflect your current computer's RAM capacity, memory bandwidth, CPU/GPU thermal state, and background OS applications at the time of testing.
            - **Prompt & Output Length:** Longer input prompts increase prompt-evaluation time, and models that generate more verbose responses will naturally have higher total wall-clock latency even at similar token generation speeds.
            - **Cold Starts:** Run 1 often includes disk-to-RAM weight loading (`Load Time`) if the model was not already resident in Ollama's memory cache, whereas Runs 2–N execute warm.
            - **Sequential Execution:** All runs for Model A complete before Model B starts so the two models do not compete for RAM/GPU simultaneously; however, system thermals or OS memory caching can still shift slightly between phases.
            - **Tokenizer Differences:** Open-source model families use different tokenizers, so `tok/s` is a model-specific decode metric and should be interpreted alongside output word count and wall-clock time rather than treated as an absolute ranking.
            """
        )


def _render_experimental_evaluation_tab(
    comparison_service: ComparisonService,
    model_names: list[str],
) -> None:
    """Render the multi-run Experimental Evaluation dashboard backed by SQLite."""
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 2, 1.2])
        with c1:
            eval_model_a = st.selectbox(
                "Model A",
                options=model_names,
                index=0,
                key="eval_model_a",
            )
        with c2:
            default_b = 1 if len(model_names) > 1 else 0
            eval_model_b = st.selectbox(
                "Model B",
                options=model_names,
                index=default_b,
                key="eval_model_b",
            )
        with c3:
            runs_per_model = st.number_input(
                "Runs per Model",
                min_value=MIN_EXPERIMENT_RUNS,
                max_value=MAX_EXPERIMENT_RUNS,
                value=DEFAULT_EXPERIMENT_RUNS,
                step=1,
                key="eval_runs_per_model",
                help="Number of repeated sequential executions per model (default: 3).",
            )

        st.caption(
            f"Runs `{eval_model_a}` {int(runs_per_model)} times sequentially, then `{eval_model_b}` "
            f"{int(runs_per_model)} times sequentially ({int(runs_per_model) * 2} total local runs). "
            "Every measured run is saved automatically to SQLite."
        )

        st.markdown(
            '<div style="font-size:12px; font-weight:600; color:#6B7280; margin:6px 0;">Quick evaluation prompts</div>',
            unsafe_allow_html=True,
        )
        preset_cols = st.columns(len(COMPARISON_PROMPT_PRESETS))
        for idx, preset in enumerate(COMPARISON_PROMPT_PRESETS):
            with preset_cols[idx]:
                if st.button(
                    preset["label"],
                    key=f"eval_preset_{idx}",
                    width="stretch",
                ):
                    st.session_state.eval_prompt_text = preset["prompt"]
                    st.rerun()

        eval_prompt = st.text_area(
            "Evaluation Prompt",
            key="eval_prompt_text",
            height=105,
            placeholder="Enter the exact prompt to run repeatedly on both local models...",
        )

        with st.expander("Optional System Prompt", expanded=False):
            eval_system_prompt = st.text_area(
                "Evaluation System Prompt",
                value=DEFAULT_SYSTEM_PROMPT,
                height=75,
                key="eval_system_prompt",
                label_visibility="collapsed",
            )

        run_eval_clicked = st.button(
            "Run Experimental Evaluation",
            key="run_experiment_btn",
            type="primary",
        )

    if run_eval_clicked:
        if not (eval_prompt or "").strip():
            st.warning("Please enter a prompt before starting an experimental evaluation.")
        else:
            status_box = st.empty()
            progress_bar = st.progress(0.0)

            def _on_progress(done_steps: int, total_steps: int, message: str) -> None:
                ratio = min(max(done_steps / max(total_steps, 1), 0.0), 1.0)
                progress_bar.progress(ratio)
                status_box.info(message)

            result = comparison_service.run_experiment(
                model_a=eval_model_a,
                model_b=eval_model_b,
                prompt=eval_prompt,
                runs_per_model=int(runs_per_model),
                system_prompt=eval_system_prompt,
                progress_callback=_on_progress,
            )
            status_box.empty()
            progress_bar.empty()
            st.session_state.selected_experiment_id = result.experiment.id
            st.session_state.active_experiment_result = result
            st.success(
                f"Completed {int(runs_per_model) * 2} local runs and saved experiment "
                f"`{result.experiment.id[:8]}` to SQLite."
            )

    # Load saved experiments from SQLite so historical evaluations persist across restarts
    stored_experiments = comparison_service.list_experiments(limit=50)
    active_result: ExperimentEvaluationResult | None = None

    if stored_experiments:
        st.divider()
        hist_col, del_col = st.columns([5, 1.1], vertical_alignment="bottom")
        exp_ids = [e.id for e in stored_experiments]
        exp_labels = {}
        for e in stored_experiments:
            snippet = e.prompt if len(e.prompt) <= 44 else e.prompt[:43].rstrip() + "…"
            exp_labels[e.id] = (
                f"{format_timestamp(e.created_at)} · {e.model_a} vs {e.model_b} "
                f"({e.runs_per_model}x) — {snippet}"
            )

        current_selected = st.session_state.get("selected_experiment_id")
        if current_selected not in exp_ids:
            current_selected = exp_ids[0]
            st.session_state.selected_experiment_id = current_selected

        with hist_col:
            chosen_exp_id = st.selectbox(
                f"Saved Experiments in SQLite ({len(stored_experiments)})",
                options=exp_ids,
                index=exp_ids.index(current_selected),
                format_func=lambda eid: exp_labels.get(eid, eid),
                key="saved_experiment_select",
            )
            st.session_state.selected_experiment_id = chosen_exp_id

        with del_col:
            with st.popover("Delete", width="stretch"):
                st.caption("Delete this stored experiment from SQLite?")
                if st.button(
                    "Confirm Delete",
                    key=f"confirm_del_exp_{chosen_exp_id}",
                    width="stretch",
                ):
                    comparison_service.delete_experiment(chosen_exp_id)
                    st.session_state.pop("selected_experiment_id", None)
                    st.session_state.pop("active_experiment_result", None)
                    st.rerun()

        active_result = comparison_service.load_experiment(chosen_exp_id)
    else:
        active_result = st.session_state.get("active_experiment_result")

    if active_result is not None:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        _render_experiment_results(active_result, comparison_service=comparison_service)
    else:
        st.info(
            "No experimental evaluations stored yet. Configure two local models and click "
            "**Run Experimental Evaluation** above to collect multi-run latency, throughput, "
            "and consistency measurements."
        )


# =============================================================================
# Main Entry Point for Model Comparison Page
# =============================================================================


def render_model_comparison(
    comparison_service: ComparisonService,
    health: OllamaHealth,
    models: list[LocalModelInfo],
) -> None:
    """Render the Model Comparison module with Quick Comparison & Experimental Evaluation tabs."""
    st.markdown(
        """
        <div class="lm-page-header">
            <div>
                <h2 class="lm-page-title">Model Comparison</h2>
                <p class="lm-page-subtitle">
                    Compare two locally installed open-source models side by side or run repeated multi-run experimental evaluations persisted to SQLite.
                </p>
            </div>
            <span class="lm-pill lm-pill-model">Local Benchmark</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not health.server_running or not models:
        render_ollama_setup_banner(
            health=health,
            has_models=bool(models),
            retry_key="cmp_retry_ollama",
        )
        return

    model_names = [m.name for m in models]

    if len(model_names) < 2:
        st.info(
            f"Only one local model (`{model_names[0]}`) is currently installed. "
            "Pull a second model (for example `ollama pull qwen2.5:1.5b` or `ollama pull gemma2:2b`) "
            "to compare two distinct architectures side by side. You can still test with the same model in both slots."
        )

    tab_quick, tab_eval = st.tabs(["Quick Comparison", "Experimental Evaluation (Multi-Run)"])

    with tab_quick:
        _render_quick_comparison_tab(
            comparison_service=comparison_service,
            model_names=model_names,
        )

    with tab_eval:
        _render_experimental_evaluation_tab(
            comparison_service=comparison_service,
            model_names=model_names,
        )
