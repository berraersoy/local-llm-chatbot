"""Model Comparison and Multi-Run Experimental Evaluation service."""

from __future__ import annotations

import csv
import difflib
import io
import statistics
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

from config import (
    DEFAULT_EXPERIMENT_RUNS,
    DEFAULT_SYSTEM_PROMPT,
    MAX_EXPERIMENT_RUNS,
    OLLAMA_COMPARISON_READ_TIMEOUT,
)
from database.db import (
    ChatDatabase,
    ExperimentRecord,
    ExperimentRunRecord,
    utc_now_iso,
)
from services.ollama_service import GenerationResult, OllamaError, OllamaService


@dataclass(frozen=True)
class ModelComparisonEntry:
    """Measured output and timing breakdown for one model in a single-run comparison."""

    model_name: str
    response_text: str
    wall_time_seconds: float
    eval_count: Optional[int]
    eval_duration_seconds: Optional[float]
    prompt_eval_count: Optional[int]
    prompt_eval_duration_seconds: Optional[float]
    load_duration_seconds: Optional[float]
    tokens_per_second: Optional[float]
    word_count: int
    char_count: int
    approx_words_per_second: Optional[float]
    approx_chars_per_second: Optional[float]
    error: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        return self.error is None


@dataclass(frozen=True)
class ComparisonResult:
    """Side-by-side comparison outcome for a single-run comparison."""

    prompt: str
    created_at: str
    entry_a: ModelComparisonEntry
    entry_b: ModelComparisonEntry
    faster_model: Optional[str]
    wall_time_delta_seconds: Optional[float]


@dataclass(frozen=True)
class ModelExperimentSummary:
    """Aggregate statistics and objective consistency observations across multiple runs."""

    model_slot: str
    model_name: str
    total_runs: int
    succeeded_runs: int
    failed_runs: int
    avg_wall_time_seconds: Optional[float]
    min_wall_time_seconds: Optional[float]
    max_wall_time_seconds: Optional[float]
    std_wall_time_seconds: Optional[float]
    avg_tokens_per_second: Optional[float]
    min_tokens_per_second: Optional[float]
    max_tokens_per_second: Optional[float]
    avg_eval_tokens: Optional[float]
    avg_word_count: Optional[float]
    min_word_count: Optional[int]
    max_word_count: Optional[int]
    avg_char_count: Optional[float]
    avg_load_duration_seconds: Optional[float]
    unique_response_count: int
    mean_pairwise_similarity: Optional[float]
    consistency_observations: tuple[str, ...]


@dataclass(frozen=True)
class ExperimentEvaluationResult:
    """Complete multi-run experimental evaluation record, per-run data, and summaries."""

    experiment: ExperimentRecord
    runs_a: list[ExperimentRunRecord]
    runs_b: list[ExperimentRunRecord]
    summary_a: ModelExperimentSummary
    summary_b: ModelExperimentSummary


ProgressCallback = Callable[[int, int, str], None]

CSV_COLUMNS: tuple[str, ...] = (
    "experiment_id",
    "experiment_created_at",
    "run_created_at",
    "model_slot",
    "model_name",
    "run_index",
    "succeeded",
    "wall_time_seconds",
    "load_duration_seconds",
    "prompt_eval_duration_seconds",
    "eval_duration_seconds",
    "eval_count",
    "tokens_per_second",
    "word_count",
    "char_count",
    "error",
    "prompt",
    "response_text",
)


def _ns_to_seconds(ns: Optional[int]) -> Optional[float]:
    if ns is None or ns < 0:
        return None
    return ns / 1_000_000_000.0


def _entry_from_generation(result: GenerationResult) -> ModelComparisonEntry:
    eval_sec = _ns_to_seconds(result.eval_duration_ns)
    prompt_eval_sec = _ns_to_seconds(result.prompt_eval_duration_ns)
    load_sec = _ns_to_seconds(result.load_duration_ns)

    tokens_per_sec: Optional[float] = None
    if result.eval_count and eval_sec and eval_sec > 0:
        tokens_per_sec = result.eval_count / eval_sec

    words = result.content.split()
    word_count = len(words)
    char_count = len(result.content)

    approx_wps: Optional[float] = None
    approx_cps: Optional[float] = None
    if result.wall_time_seconds > 0:
        approx_wps = word_count / result.wall_time_seconds
        approx_cps = char_count / result.wall_time_seconds

    return ModelComparisonEntry(
        model_name=result.model,
        response_text=result.content,
        wall_time_seconds=result.wall_time_seconds,
        eval_count=result.eval_count,
        eval_duration_seconds=eval_sec,
        prompt_eval_count=result.prompt_eval_count,
        prompt_eval_duration_seconds=prompt_eval_sec,
        load_duration_seconds=load_sec,
        tokens_per_second=tokens_per_sec,
        word_count=word_count,
        char_count=char_count,
        approx_words_per_second=approx_wps,
        approx_chars_per_second=approx_cps,
        error=None,
    )


def _error_entry(model_name: str, error_message: str) -> ModelComparisonEntry:
    return ModelComparisonEntry(
        model_name=model_name,
        response_text="",
        wall_time_seconds=0.0,
        eval_count=None,
        eval_duration_seconds=None,
        prompt_eval_count=None,
        prompt_eval_duration_seconds=None,
        load_duration_seconds=None,
        tokens_per_second=None,
        word_count=0,
        char_count=0,
        approx_words_per_second=None,
        approx_chars_per_second=None,
        error=error_message,
    )


def _compute_mean_pairwise_similarity(texts: list[str]) -> Optional[float]:
    """Compute mean pairwise SequenceMatcher ratio (0.0–1.0) across normalized texts."""
    if len(texts) < 2:
        return None
    normalized = [" ".join(t.split()) for t in texts]
    ratios: list[float] = []
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            ratios.append(difflib.SequenceMatcher(None, normalized[i], normalized[j]).ratio())
    return statistics.mean(ratios) if ratios else None


def summarize_model_runs(
    model_slot: str,
    model_name: str,
    runs: list[ExperimentRunRecord],
) -> ModelExperimentSummary:
    """Compute strictly measured aggregate statistics and factual consistency observations."""
    total_runs = len(runs)
    ok_runs = [r for r in runs if r.succeeded]
    succeeded_count = len(ok_runs)
    failed_count = total_runs - succeeded_count

    if not ok_runs:
        notes = (
            f"All {total_runs} run(s) failed; no latency or consistency statistics available."
            if total_runs > 0
            else "No runs recorded for this model.",
        )
        return ModelExperimentSummary(
            model_slot=model_slot,
            model_name=model_name,
            total_runs=total_runs,
            succeeded_runs=0,
            failed_runs=failed_count,
            avg_wall_time_seconds=None,
            min_wall_time_seconds=None,
            max_wall_time_seconds=None,
            std_wall_time_seconds=None,
            avg_tokens_per_second=None,
            min_tokens_per_second=None,
            max_tokens_per_second=None,
            avg_eval_tokens=None,
            avg_word_count=None,
            min_word_count=None,
            max_word_count=None,
            avg_char_count=None,
            avg_load_duration_seconds=None,
            unique_response_count=0,
            mean_pairwise_similarity=None,
            consistency_observations=notes,
        )

    wall_times = [r.wall_time_seconds for r in ok_runs]
    avg_wall = statistics.mean(wall_times)
    min_wall = min(wall_times)
    max_wall = max(wall_times)
    std_wall = statistics.stdev(wall_times) if len(wall_times) >= 2 else 0.0

    tps_values = [r.tokens_per_second for r in ok_runs if r.tokens_per_second is not None]
    avg_tps = statistics.mean(tps_values) if tps_values else None
    min_tps = min(tps_values) if tps_values else None
    max_tps = max(tps_values) if tps_values else None

    eval_counts = [r.eval_count for r in ok_runs if r.eval_count is not None]
    avg_eval_tokens = statistics.mean(eval_counts) if eval_counts else None

    word_counts = [r.word_count for r in ok_runs]
    avg_words = statistics.mean(word_counts)
    min_words = min(word_counts)
    max_words = max(word_counts)

    char_counts = [r.char_count for r in ok_runs]
    avg_chars = statistics.mean(char_counts)

    load_durations = [r.load_duration_seconds for r in ok_runs if r.load_duration_seconds is not None]
    avg_load = statistics.mean(load_durations) if load_durations else None

    normalized_texts = [" ".join(r.response_text.split()) for r in ok_runs]
    unique_count = len(set(normalized_texts))
    mean_sim = _compute_mean_pairwise_similarity([r.response_text for r in ok_runs])

    observations: list[str] = []

    if succeeded_count == 1:
        observations.append("Only 1 successful run recorded; multi-run consistency requires at least 2 runs.")
    else:
        if unique_count == 1:
            observations.append(
                f"Identical normalized output across all {succeeded_count} runs (deterministic phrasing)."
            )
        elif unique_count < succeeded_count:
            observations.append(
                f"{unique_count} unique outputs across {succeeded_count} runs "
                f"(mean pairwise textual similarity: {mean_sim * 100:.1f}%)."
            )
        else:
            observations.append(
                f"All {succeeded_count} runs produced distinct phrasing due to sampling variation "
                f"(mean pairwise textual similarity: {mean_sim * 100:.1f}%)."
            )

        word_spread = max_words - min_words
        if word_spread == 0:
            observations.append(f"Constant output length: {min_words} words on every run.")
        else:
            observations.append(
                f"Output length ranged from {min_words} to {max_words} words "
                f"(spread: {word_spread} words; mean: {avg_words:.1f} words)."
            )

        # Objective cold-start observation: only attribute to cold start when measured
        # load_duration_seconds confirms substantial model loading on Run 1.
        ordered = sorted(ok_runs, key=lambda r: r.run_index)
        first_run = ordered[0]
        later_runs = ordered[1:]
        if first_run.run_index == 1 and later_runs:
            warm_avg_wall = statistics.mean(r.wall_time_seconds for r in later_runs)
            warm_loads = [
                r.load_duration_seconds
                for r in later_runs
                if r.load_duration_seconds is not None
            ]
            warm_avg_load = statistics.mean(warm_loads) if warm_loads else 0.0
            first_load = first_run.load_duration_seconds

            is_measured_cold_start = (
                first_load is not None
                and first_load >= 0.25
                and first_load > warm_avg_load * 2.0
                and first_run.wall_time_seconds > warm_avg_wall * 1.25
            )
            if is_measured_cold_start:
                observations.append(
                    f"Cold-start model loading observed: Run 1 wall time ({first_run.wall_time_seconds:.2f} s; "
                    f"load time: {first_load:.2f} s) exceeded the warm Runs 2–{ordered[-1].run_index} "
                    f"mean ({warm_avg_wall:.2f} s)."
                )
            else:
                observations.append(
                    f"Wall-clock latency across runs ranged from {min_wall:.2f} s to {max_wall:.2f} s "
                    f"(mean: {avg_wall:.2f} s; SD: {std_wall:.2f} s)."
                )

    if failed_count > 0:
        observations.append(
            f"{failed_count} of {total_runs} run(s) failed and were excluded from latency averages."
        )

    return ModelExperimentSummary(
        model_slot=model_slot,
        model_name=model_name,
        total_runs=total_runs,
        succeeded_runs=succeeded_count,
        failed_runs=failed_count,
        avg_wall_time_seconds=avg_wall,
        min_wall_time_seconds=min_wall,
        max_wall_time_seconds=max_wall,
        std_wall_time_seconds=std_wall,
        avg_tokens_per_second=avg_tps,
        min_tokens_per_second=min_tps,
        max_tokens_per_second=max_tps,
        avg_eval_tokens=avg_eval_tokens,
        avg_word_count=avg_words,
        min_word_count=min_words,
        max_word_count=max_words,
        avg_char_count=avg_chars,
        avg_load_duration_seconds=avg_load,
        unique_response_count=unique_count,
        mean_pairwise_similarity=mean_sim,
        consistency_observations=tuple(observations),
    )


def _format_csv_float(value: Optional[float], decimals: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


def export_experiments_to_csv(results: list[ExperimentEvaluationResult]) -> str:
    """Serialize one or more experimental evaluations into standard UTF-8 CSV."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(CSV_COLUMNS))
    writer.writeheader()

    for result in results:
        exp = result.experiment
        for run in [*result.runs_a, *result.runs_b]:
            writer.writerow(
                {
                    "experiment_id": exp.id,
                    "experiment_created_at": exp.created_at,
                    "run_created_at": run.created_at,
                    "model_slot": run.model_slot,
                    "model_name": run.model_name,
                    "run_index": run.run_index,
                    "succeeded": "true" if run.succeeded else "false",
                    "wall_time_seconds": _format_csv_float(run.wall_time_seconds, 4),
                    "load_duration_seconds": _format_csv_float(run.load_duration_seconds, 4),
                    "prompt_eval_duration_seconds": _format_csv_float(
                        run.prompt_eval_duration_seconds, 4
                    ),
                    "eval_duration_seconds": _format_csv_float(run.eval_duration_seconds, 4),
                    "eval_count": "" if run.eval_count is None else str(run.eval_count),
                    "tokens_per_second": _format_csv_float(run.tokens_per_second, 2),
                    "word_count": str(run.word_count),
                    "char_count": str(run.char_count),
                    "error": run.error or "",
                    "prompt": exp.prompt,
                    "response_text": run.response_text,
                }
            )

    return buffer.getvalue()


class ComparisonService:
    """Runs single-shot and multi-run sequential comparisons across local Ollama models."""

    def __init__(
        self,
        ollama: OllamaService,
        db: Optional[ChatDatabase] = None,
    ) -> None:
        self.ollama = ollama
        self.db = db

    def run_single_model(
        self,
        model_name: str,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> ModelComparisonEntry:
        """Execute a single prompt against one local model and collect real timings."""
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Prompt cannot be empty.")

        messages = [{"role": "user", "content": clean_prompt}]
        try:
            result = self.ollama.generate_chat_once(
                model=model_name,
                messages=messages,
                system_prompt=system_prompt,
                read_timeout=OLLAMA_COMPARISON_READ_TIMEOUT,
            )
            return _entry_from_generation(result)
        except OllamaError as exc:
            return _error_entry(model_name, str(exc))

    def compare_models(
        self,
        model_a: str,
        model_b: str,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> ComparisonResult:
        """
        Compare two locally installed models on the exact same prompt (single run each).

        Models are evaluated sequentially rather than concurrently so they do not
        compete for the same local RAM/GPU resources and distort latency measurements.
        """
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Please enter a prompt to compare models.")
        if not model_a or not model_b:
            raise ValueError("Please select two locally installed models.")

        entry_a = self.run_single_model(model_a, clean_prompt, system_prompt=system_prompt)
        entry_b = self.run_single_model(model_b, clean_prompt, system_prompt=system_prompt)

        faster_model: Optional[str] = None
        delta: Optional[float] = None
        if entry_a.succeeded and entry_b.succeeded:
            delta = abs(entry_a.wall_time_seconds - entry_b.wall_time_seconds)
            if entry_a.wall_time_seconds < entry_b.wall_time_seconds:
                faster_model = entry_a.model_name
            elif entry_b.wall_time_seconds < entry_a.wall_time_seconds:
                faster_model = entry_b.model_name
            else:
                faster_model = "Tie"

        return ComparisonResult(
            prompt=clean_prompt,
            created_at=utc_now_iso(),
            entry_a=entry_a,
            entry_b=entry_b,
            faster_model=faster_model,
            wall_time_delta_seconds=delta,
        )

    def run_experiment(
        self,
        model_a: str,
        model_b: str,
        prompt: str,
        runs_per_model: int = DEFAULT_EXPERIMENT_RUNS,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> ExperimentEvaluationResult:
        """
        Execute a multi-run local evaluation on two models and persist every run to SQLite.

        All runs for Model A complete sequentially before Model B begins so local
        memory and compute resources are not contended simultaneously.
        """
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Please enter a prompt for the experimental evaluation.")
        if not model_a or not model_b:
            raise ValueError("Please select two locally installed models.")
        if not (1 <= int(runs_per_model) <= MAX_EXPERIMENT_RUNS):
            raise ValueError(
                f"Runs per model must be between 1 and {MAX_EXPERIMENT_RUNS}."
            )

        runs_count = int(runs_per_model)
        total_steps = runs_count * 2

        if self.db is not None:
            experiment = self.db.create_experiment(
                prompt=clean_prompt,
                model_a=model_a,
                model_b=model_b,
                runs_per_model=runs_count,
                system_prompt=system_prompt,
            )
        else:
            experiment = ExperimentRecord(
                id=str(uuid.uuid4()),
                prompt=clean_prompt,
                system_prompt=system_prompt,
                model_a=model_a,
                model_b=model_b,
                runs_per_model=runs_count,
                created_at=utc_now_iso(),
                completed_runs=0,
            )

        runs_a: list[ExperimentRunRecord] = []
        runs_b: list[ExperimentRunRecord] = []
        step = 0

        for slot, model_name, bucket in [
            ("A", model_a, runs_a),
            ("B", model_b, runs_b),
        ]:
            for run_idx in range(1, runs_count + 1):
                if progress_callback is not None:
                    progress_callback(
                        step,
                        total_steps,
                        f"Model {slot} ({model_name}) · Run {run_idx} of {runs_count}…",
                    )

                entry = self.run_single_model(
                    model_name=model_name,
                    prompt=clean_prompt,
                    system_prompt=system_prompt,
                )

                if self.db is not None:
                    record = self.db.add_experiment_run(
                        experiment_id=experiment.id,
                        model_slot=slot,
                        model_name=model_name,
                        run_index=run_idx,
                        response_text=entry.response_text,
                        wall_time_seconds=entry.wall_time_seconds,
                        load_duration_seconds=entry.load_duration_seconds,
                        prompt_eval_duration_seconds=entry.prompt_eval_duration_seconds,
                        eval_duration_seconds=entry.eval_duration_seconds,
                        eval_count=entry.eval_count,
                        tokens_per_second=entry.tokens_per_second,
                        word_count=entry.word_count,
                        char_count=entry.char_count,
                        succeeded=entry.succeeded,
                        error=entry.error,
                    )
                else:
                    record = ExperimentRunRecord(
                        id=step + 1,
                        experiment_id=experiment.id,
                        model_slot=slot,
                        model_name=model_name,
                        run_index=run_idx,
                        response_text=entry.response_text,
                        wall_time_seconds=entry.wall_time_seconds,
                        load_duration_seconds=entry.load_duration_seconds,
                        prompt_eval_duration_seconds=entry.prompt_eval_duration_seconds,
                        eval_duration_seconds=entry.eval_duration_seconds,
                        eval_count=entry.eval_count,
                        tokens_per_second=entry.tokens_per_second,
                        word_count=entry.word_count,
                        char_count=entry.char_count,
                        succeeded=entry.succeeded,
                        error=entry.error,
                        created_at=utc_now_iso(),
                    )

                bucket.append(record)
                step += 1

        if progress_callback is not None:
            progress_callback(total_steps, total_steps, "Evaluation complete.")

        refreshed_exp = (
            self.db.get_experiment(experiment.id)
            if self.db is not None
            else ExperimentRecord(
                id=experiment.id,
                prompt=experiment.prompt,
                system_prompt=experiment.system_prompt,
                model_a=experiment.model_a,
                model_b=experiment.model_b,
                runs_per_model=experiment.runs_per_model,
                created_at=experiment.created_at,
                completed_runs=len(runs_a) + len(runs_b),
            )
        )
        assert refreshed_exp is not None

        return ExperimentEvaluationResult(
            experiment=refreshed_exp,
            runs_a=runs_a,
            runs_b=runs_b,
            summary_a=summarize_model_runs("A", model_a, runs_a),
            summary_b=summarize_model_runs("B", model_b, runs_b),
        )

    def list_experiments(self, limit: int = 50) -> list[ExperimentRecord]:
        """Return stored experiments from SQLite (empty list if no DB configured)."""
        if self.db is None:
            return []
        return self.db.list_experiments(limit=limit)

    def load_experiment(self, experiment_id: str) -> Optional[ExperimentEvaluationResult]:
        """Reconstruct a full ExperimentEvaluationResult from SQLite."""
        if self.db is None:
            return None
        exp = self.db.get_experiment(experiment_id)
        if exp is None:
            return None
        all_runs = self.db.get_experiment_runs(experiment_id)
        runs_a = [r for r in all_runs if r.model_slot == "A"]
        runs_b = [r for r in all_runs if r.model_slot == "B"]
        return ExperimentEvaluationResult(
            experiment=exp,
            runs_a=runs_a,
            runs_b=runs_b,
            summary_a=summarize_model_runs("A", exp.model_a, runs_a),
            summary_b=summarize_model_runs("B", exp.model_b, runs_b),
        )

    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete a stored experiment from SQLite."""
        if self.db is None:
            return False
        return self.db.delete_experiment(experiment_id)

    def export_experiment_csv(self, result: ExperimentEvaluationResult) -> str:
        """Export a single experimental evaluation to CSV."""
        return export_experiments_to_csv([result])

    def export_all_experiments_csv(self, limit: int = 200) -> str:
        """Export all stored experiments from SQLite into a single CSV document."""
        if self.db is None:
            return export_experiments_to_csv([])
        stored = self.db.list_experiments(limit=limit)
        loaded: list[ExperimentEvaluationResult] = []
        for exp in stored:
            res = self.load_experiment(exp.id)
            if res is not None:
                loaded.append(res)
        return export_experiments_to_csv(loaded)
