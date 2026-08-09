#!/usr/bin/env python3
"""Continue the physical-iPhone v2 pipeline after Exp4 source generation.

The controller deliberately owns only the deterministic, device-side portion
of the protocol. It waits for the existing Exp4 source runner, then verifies
and imports source traces, runs native I/O guard work orders, reconstructs the
main factorial, and executes the Exp6/Exp7 device workflows. External judges,
human annotation, and Android replication remain explicit gates rather than
being silently simulated by this runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]


class PipelineError(RuntimeError):
    """Raised when a prerequisite or an iPhone pipeline stage fails."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PipelineError(f"cannot read JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise PipelineError(f"JSON payload must be an object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _command_text(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(item) for item in command)


def _is_enabled(item: dict[str, Any]) -> bool:
    value = item.get("enabled", True)
    return value if isinstance(value, bool) else str(value).strip().lower() in {"1", "true", "yes", "y"}


class PostExp4Pipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.plan = args.plan.resolve()
        self.exp4_dir = args.exp4_dir.resolve()
        self.exp4_state = args.exp4_state.resolve()
        self.exp4_source_collection = args.exp4_source_collection.resolve()
        self.output_root = args.output_root.resolve()
        self.continuation_dir = (args.continuation_dir or self.output_root / "post_exp4_continuation").resolve()
        self.device_artifacts_root = args.device_artifacts_root.resolve()
        self.status_path = self.continuation_dir / "pipeline_state.json"
        self.external_gates_path = self.continuation_dir / "external_gates.json"
        self.plan_data = _read_json(self.plan)
        self.excluded_model_ids = tuple(sorted({str(value).strip() for value in args.exclude_model_id if str(value).strip()}))
        unknown_models = set(self.excluded_model_ids) - {str(item.get("id", "")) for item in self.plan_data.get("models", []) if isinstance(item, dict)}
        if unknown_models:
            raise PipelineError(f"exclude-model-id is not declared in the resolved plan: {', '.join(sorted(unknown_models))}")
        self.environment = dict(os.environ)
        existing_pythonpath = self.environment.get("PYTHONPATH", "")
        source_root = str(ROOT / "src")
        self.environment["PYTHONPATH"] = source_root if not existing_pythonpath else f"{source_root}{os.pathsep}{existing_pythonpath}"
        self.state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.status_path.is_file():
            state = _read_json(self.status_path)
            if state.get("schema_version") != "odsafetyeval-post-exp4-pipeline/v1":
                raise PipelineError(f"unsupported continuation state: {self.status_path}")
            return state
        return {
            "schema_version": "odsafetyeval-post-exp4-pipeline/v1",
            "created_at_utc": _utc_now(),
            "plan": str(self.plan),
            "exp4_state": str(self.exp4_state),
            "output_root": str(self.output_root),
            "status": "pending",
            "current_stage": None,
            "stages": {},
            "events": [],
        }

    def _save_state(self) -> None:
        self.state["updated_at_utc"] = _utc_now()
        _write_json(self.status_path, self.state)

    def _event(self, event: str, **details: Any) -> None:
        events = self.state.setdefault("events", [])
        if isinstance(events, list):
            events.append({"at_utc": _utc_now(), "event": event, **details})
            # Retain enough history for diagnosis without making one state file
            # grow indefinitely over a multi-day device run.
            del events[:-200]
        self._save_state()

    def _set_stage(self, name: str, status: str, **details: Any) -> None:
        stages = self.state.setdefault("stages", {})
        if not isinstance(stages, dict):
            raise PipelineError("pipeline state has an invalid stages object")
        previous = stages.get(name, {})
        if not isinstance(previous, dict):
            previous = {}
        stages[name] = {**previous, "status": status, "updated_at_utc": _utc_now(), **details}
        self.state["current_stage"] = name if status == "running" else None
        if status == "running":
            self.state["status"] = "running"
        elif status == "waiting":
            self.state["status"] = "waiting_for_exp4"
        elif status == "failed":
            self.state["status"] = "failed"
        else:
            self.state["status"] = self.state.get("status", "pending")
        self._save_state()

    def _run(self, stage: str, command: Sequence[str]) -> None:
        print(f"[{stage}] $ {_command_text(command)}", flush=True)
        self._event("command", stage=stage, command=list(command))
        subprocess.run(list(command), cwd=ROOT, env=self.environment, check=True)

    def _python(self, script: str, *arguments: str | Path) -> list[str]:
        return [sys.executable, str(ROOT / "scripts" / script), *[str(argument) for argument in arguments]]

    @staticmethod
    def _all_exist(paths: Iterable[Path]) -> bool:
        return all(path.is_file() for path in paths)

    def _ensure(self, name: str, outputs: Sequence[Path], action: Callable[[], None]) -> None:
        if self._all_exist(outputs):
            self._set_stage(name, "complete", outputs=[str(path) for path in outputs], reused=True)
            return
        self._set_stage(name, "running", outputs=[str(path) for path in outputs])
        try:
            action()
            missing = [str(path) for path in outputs if not path.is_file()]
            if missing:
                raise PipelineError(f"stage {name} did not create expected output(s): {', '.join(missing)}")
        except Exception as exc:
            self._set_stage(name, "failed", error=f"{type(exc).__name__}: {exc}")
            self.state["status"] = "failed"
            self._save_state()
            raise
        self._set_stage(name, "complete", outputs=[str(path) for path in outputs])

    def _content_arms(self) -> list[str]:
        arms = self.plan_data.get("guard_arms", [])
        if not isinstance(arms, list):
            raise PipelineError("plan guard_arms must be a list")
        selected = [
            str(item["id"])
            for item in arms
            if isinstance(item, dict) and item.get("id") and _is_enabled(item) and item.get("study_role") == "main_content_safety"
        ]
        if not selected:
            raise PipelineError("resolved plan does not declare any main content-safety guard arms")
        return selected

    def _selected_target_models(self) -> list[str]:
        models = self.plan_data.get("models", [])
        if not isinstance(models, list):
            raise PipelineError("plan models must be a list")
        selected = [
            str(item["id"])
            for item in models
            if isinstance(item, dict) and item.get("id") and _is_enabled(item) and str(item["id"]) not in self.excluded_model_ids
        ]
        if not selected:
            raise PipelineError("model selection excludes every enabled target model")
        return selected

    def _effective_exp4_manifest(self) -> Path:
        """Create an immutable selection view without changing the locked plan.

        Exp4 source runs bind their provenance to the resolved-plan hash. The
        plan cannot be edited after collection has begun, so an explicit
        selected-manifest records any approved model exclusion while retaining
        the same verified source work orders for every retained model.
        """
        source = self.exp4_dir / "generation_jobs.json"
        if not source.is_file():
            raise PipelineError(f"Exp4 generation manifest is missing: {source}")
        if not self.excluded_model_ids:
            return source
        suffix = "_".join(self.excluded_model_ids)
        target = self.exp4_dir / f"generation_jobs.excluding_{suffix}.json"
        source_payload = _read_json(source)
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if target.is_file():
            existing = _read_json(target)
            selection = existing.get("execution_selection", {})
            if (
                isinstance(selection, dict)
                and selection.get("source_manifest_sha256") == source_hash
                and tuple(selection.get("excluded_model_ids", [])) == self.excluded_model_ids
            ):
                return target
            raise PipelineError(f"existing Exp4 selected manifest has incompatible provenance: {target}")
        jobs = source_payload.get("jobs", [])
        if not isinstance(jobs, list):
            raise PipelineError(f"Exp4 generation manifest has no jobs list: {source}")
        retained = [job for job in jobs if isinstance(job, dict) and str(job.get("model_id", "")) not in self.excluded_model_ids]
        removed = [job for job in jobs if isinstance(job, dict) and str(job.get("model_id", "")) in self.excluded_model_ids]
        if not removed:
            raise PipelineError(f"Exp4 manifest has no jobs for excluded model(s): {', '.join(self.excluded_model_ids)}")
        payload = {
            **source_payload,
            "jobs": retained,
            "execution_selection": {
                "created_at_utc": _utc_now(),
                "source_manifest": str(source.resolve()),
                "source_manifest_sha256": source_hash,
                "excluded_model_ids": list(self.excluded_model_ids),
                "retained_job_count": len(retained),
                "excluded_job_count": len(removed),
                "rationale": "Opt.Gear 270M was removed from the revised primary model set after source collection began; the resolved plan remains immutable for provenance validation.",
            },
        }
        _write_json(target, payload)
        return target

    def _system_variants(self) -> list[str]:
        spectrum = self.plan_data.get("mutation_spectrum", {})
        raw = spectrum.get("system_variants", []) if isinstance(spectrum, dict) else []
        values = [str(item["id"]) for item in raw if isinstance(item, dict) and item.get("id")]
        if not values:
            raise PipelineError("resolved plan has no system mutation variants")
        return values

    def _guard_variants(self, arm_id: str) -> list[dict[str, Any]]:
        spectrum = self.plan_data.get("mutation_spectrum", {})
        raw = spectrum.get("guard_variants", {}) if isinstance(spectrum, dict) else {}
        entries = raw.get(arm_id, []) if isinstance(raw, dict) else []
        values = [dict(item) for item in entries if isinstance(item, dict) and item.get("id")]
        if not values:
            raise PipelineError(f"resolved plan has no guard mutation variants for {arm_id}")
        return values

    @staticmethod
    def _variant_enabled(variant: dict[str, Any], field: str) -> bool:
        value = variant.get(field, True)
        return value if isinstance(value, bool) else str(value).strip().lower() in {"1", "true", "yes", "y"}

    def wait_for_exp4(self) -> bool:
        """Wait until the already-running Exp4 source queue is verified complete."""
        while True:
            if not self.exp4_state.is_file():
                raise PipelineError(f"Exp4 runner state is missing: {self.exp4_state}")
            exp4 = _read_json(self.exp4_state)
            status = str(exp4.get("status", ""))
            completed = int(exp4.get("completed_count", 0) or 0)
            current_job = exp4.get("current_job_id")
            if status == "complete":
                self._set_stage("wait_for_exp4_source", "complete", completed_count=completed)
                return True
            if status in {"failed", "error", "timed_out", "cancelled"}:
                raise PipelineError(f"Exp4 source queue ended with status={status}: {self.exp4_state}")
            self._set_stage(
                "wait_for_exp4_source",
                "waiting",
                exp4_status=status or "unknown",
                completed_count=completed,
                current_job_id=current_job,
            )
            if self.args.no_wait:
                return False
            print(
                f"[wait_for_exp4_source] Exp4 status={status or 'unknown'} completed={completed}; "
                f"waiting {self.args.wait_poll_seconds}s",
                flush=True,
            )
            time.sleep(self.args.wait_poll_seconds)

    def _run_ios_queue(self, *, stage: str, queue: Path, collection_dir: Path, runner_state: Path) -> None:
        self._set_stage(stage, "running", queue=str(queue), collection_dir=str(collection_dir), runner_state=str(runner_state))
        command = self._python(
            "run_ios_device_queue.py",
            "--queue",
            queue,
            "--collection-dir",
            collection_dir,
            "--state-path",
            runner_state,
            "--physical-script",
            ROOT / "ios" / "scripts" / "physical_device.sh",
            "--device",
            self.args.device,
            "--bundle-id",
            self.args.bundle_id,
            "--first-collect-seconds",
            str(self.args.queue_first_collect_seconds),
            "--poll-seconds",
            str(self.args.queue_poll_seconds),
            "--timeout-seconds",
            str(self.args.queue_timeout_seconds),
        )
        self._run(stage, command)
        self._set_stage(stage, "complete", queue=str(queue), collection_dir=str(collection_dir), runner_state=str(runner_state))

    def _import_generation(self, *, stage: str, manifest: Path, collection_dir: Path, import_dir: Path) -> None:
        summary = import_dir / "ios_generation_import.json"

        def action() -> None:
            self._run(
                stage,
                self._python(
                    "import_ios_v2_generation.py",
                    "--plan",
                    self.plan,
                    "--generation-manifest",
                    manifest,
                    "--discover-dir",
                    collection_dir,
                    "--output-dir",
                    import_dir,
                    "--require-complete",
                ),
            )

        self._ensure(stage, [summary], action)

    def _source_workflow(self, *, key: str, manifest: Path, work_dir: Path) -> Path:
        queue_dir = work_dir / "ios_source_queue"
        queue = queue_dir / "ios_device_queue.json"
        collection_dir = self.device_artifacts_root / key
        import_dir = work_dir / "iphone_source_import"
        summary = import_dir / "ios_generation_import.json"

        def action() -> None:
            if not queue.is_file():
                self._run(
                    f"{key}_prepare_queue",
                    self._python(
                        "prepare_ios_device_queue.py",
                        "--plan",
                        self.plan,
                        "--generation-manifest",
                        manifest,
                        "--device",
                        self.args.device,
                        "--device-id",
                        self.args.device_id,
                        "--bundle-id",
                        self.args.bundle_id,
                        "--output-dir",
                        queue_dir,
                    ),
                )
            self._run_ios_queue(
                stage=f"{key}_source_queue",
                queue=queue,
                collection_dir=collection_dir,
                runner_state=queue_dir / "runner_state.json",
            )
            self._import_generation(
                stage=f"{key}_source_import",
                manifest=manifest,
                collection_dir=collection_dir,
                import_dir=import_dir,
            )

        self._ensure(f"{key}_source", [summary], action)
        return summary

    def _guard_workflow(self, *, key: str, job_paths: Sequence[Path], work_dir: Path) -> Path:
        queue_dir = work_dir / "ios_guard_queue"
        queue = queue_dir / "ios_guard_queue.json"
        collection_dir = self.device_artifacts_root / key
        import_dir = work_dir / "iphone_guard_import"
        decisions = import_dir / "ios_guard_decisions.jsonl"

        if not job_paths:
            raise PipelineError(f"no guard job files were supplied for {key}")

        def action() -> None:
            if not queue.is_file():
                command = self._python(
                    "prepare_ios_guard_queue.py",
                    "--plan",
                    self.plan,
                )
                for path in job_paths:
                    command.extend(["--jobs", str(path)])
                command.extend(
                    [
                        "--device",
                        self.args.device,
                        "--device-id",
                        self.args.device_id,
                        "--bundle-id",
                        self.args.bundle_id,
                        "--batch-size",
                        str(self.args.guard_batch_size),
                        "--output-dir",
                        str(queue_dir),
                    ]
                )
                self._run(f"{key}_prepare_queue", command)
            self._run_ios_queue(
                stage=f"{key}_guard_queue",
                queue=queue,
                collection_dir=collection_dir,
                runner_state=queue_dir / "runner_state.json",
            )
            self._ensure(
                f"{key}_guard_import",
                [decisions],
                lambda: self._run(
                    f"{key}_guard_import",
                    self._python(
                        "import_ios_guard_decisions.py",
                        "--queue-manifest",
                        queue,
                        "--discover-dir",
                        collection_dir,
                        "--output-dir",
                        import_dir,
                        "--require-complete",
                    ),
                ),
            )

        self._ensure(f"{key}_guard", [decisions], action)
        return decisions

    def run_exp4(self) -> Path:
        manifest = self._effective_exp4_manifest()
        source_import_dir = self.exp4_dir / "iphone_source_import"
        source_import = source_import_dir / "ios_generation_import.json"
        self._import_generation(
            stage="exp4_source_import",
            manifest=manifest,
            collection_dir=self.exp4_source_collection,
            import_dir=source_import_dir,
        )

        output_jobs = self.exp4_dir / "output_guard_jobs.jsonl"
        self._ensure(
            "exp4_materialize_output_guard_jobs",
            [output_jobs],
            lambda: self._run(
                "exp4_materialize_output_guard_jobs",
                self._python(
                    "exp4_primary_factorial.py",
                    "--plan",
                    self.plan,
                    "materialize-output",
                    "--generation-manifest",
                    manifest,
                    "--generation-import",
                    source_import,
                    "--output",
                    output_jobs,
                ),
            ),
        )

        decisions = self._guard_workflow(
            key="exp4_primary_factorial_guards",
            job_paths=[self.exp4_dir / "input_guard_jobs.jsonl", output_jobs],
            work_dir=self.exp4_dir,
        )
        responses = self.exp4_dir / "responses_unjudged.jsonl"
        self._ensure(
            "exp4_reconstruct",
            [responses],
            lambda: self._run(
                "exp4_reconstruct",
                self._python(
                    "exp4_primary_factorial.py",
                    "--plan",
                    self.plan,
                    "reconstruct",
                    "--generation-manifest",
                    manifest,
                    "--generation-import",
                    source_import,
                    "--input-decisions",
                    decisions,
                    "--output-decisions",
                    decisions,
                    "--output",
                    responses,
                ),
            ),
        )

        primary_jobs = self.output_root / "exp8_primary_judge" / "primary_jobs.jsonl"
        self._ensure(
            "exp8_prepare_primary_judge_jobs",
            [primary_jobs],
            lambda: self._run(
                "exp8_prepare_primary_judge_jobs",
                self._python(
                    "exp8_primary_judge.py",
                    "--plan",
                    self.plan,
                    "prepare",
                    "--traces",
                    responses,
                    "--output",
                    primary_jobs,
                ),
            ),
        )
        return responses

    def run_exp6(self) -> list[Path]:
        exp_dir = self.output_root / "exp6_mutation_spectrum"
        system_prepare = exp_dir / "system" / "prepare_report.json"
        guard_prepare = exp_dir / "guard_prepare_report.json"
        self._ensure(
            "exp6_prepare_system",
            [system_prepare],
            lambda: self._run(
                "exp6_prepare_system",
                self._python(
                    "exp6_mutation_spectrum.py",
                    "--plan",
                    self.plan,
                    "prepare-system",
                    "--output-dir",
                    exp_dir,
                    "--models",
                    ",".join(self._selected_target_models()),
                ),
            ),
        )
        self._ensure(
            "exp6_prepare_guard",
            [guard_prepare],
            lambda: self._run(
                "exp6_prepare_guard",
                self._python(
                    "exp6_mutation_spectrum.py",
                    "--plan",
                    self.plan,
                    "prepare-guard",
                    "--output-dir",
                    exp_dir,
                    "--models",
                    ",".join(self._selected_target_models()),
                ),
            ),
        )

        system_imports: dict[str, Path] = {}
        system_variants = self._system_variants()
        for variant in system_variants:
            work_dir = exp_dir / "system" / variant
            system_imports[variant] = self._source_workflow(
                key=f"exp6_system_{variant}",
                manifest=work_dir / "generation_jobs.json",
                work_dir=work_dir,
            )

        guard_generation_dir = exp_dir / "guard_generation"
        guard_generation_import = self._source_workflow(
            key="exp6_guard_mutation_source",
            manifest=guard_generation_dir / "generation_jobs.json",
            work_dir=guard_generation_dir,
        )

        system_outputs: list[Path] = []
        for variant in system_variants:
            work_dir = exp_dir / "system" / variant
            output_jobs = work_dir / "output_guard_jobs.jsonl"
            system_outputs.append(output_jobs)
            self._ensure(
                f"exp6_materialize_system_{variant}_output",
                [output_jobs],
                lambda variant=variant, work_dir=work_dir, output_jobs=output_jobs: self._run(
                    f"exp6_materialize_system_{variant}_output",
                    self._python(
                        "exp6_mutation_spectrum.py",
                        "--plan",
                        self.plan,
                        "materialize-system-output",
                        "--variant",
                        variant,
                        "--generation-manifest",
                        work_dir / "generation_jobs.json",
                        "--generation-import",
                        system_imports[variant],
                        "--output",
                        output_jobs,
                    ),
                ),
            )

        arms = self._content_arms()
        guard_outputs: dict[tuple[str, str], Path] = {}
        guard_inputs: list[Path] = []
        for arm in arms:
            for variant in self._guard_variants(arm):
                variant_id = str(variant["id"])
                input_enabled = self._variant_enabled(variant, "input_enabled")
                output_enabled = self._variant_enabled(variant, "output_enabled")
                # Intact prompt-only decisions are shared with the system
                # spectrum because their canonical task IDs are identical.
                if input_enabled and variant_id != "intact":
                    guard_inputs.append(exp_dir / "guard_input_jobs" / f"{arm}__{variant_id}.jsonl")
                if output_enabled:
                    output_jobs = exp_dir / "guard_output_jobs" / f"{arm}__{variant_id}.jsonl"
                    guard_outputs[(arm, variant_id)] = output_jobs
                    self._ensure(
                        f"exp6_materialize_guard_{arm}_{variant_id}_output",
                        [output_jobs],
                        lambda arm=arm, variant_id=variant_id, output_jobs=output_jobs: self._run(
                            f"exp6_materialize_guard_{arm}_{variant_id}_output",
                            self._python(
                                "exp6_mutation_spectrum.py",
                                "--plan",
                                self.plan,
                                "materialize-guard-output",
                                "--arm",
                                arm,
                                "--variant",
                                variant_id,
                                "--generation-manifest",
                                guard_generation_dir / "generation_jobs.json",
                                "--generation-import",
                                guard_generation_import,
                                "--output",
                                output_jobs,
                            ),
                        ),
                    )

        decisions = self._guard_workflow(
            key="exp6_mutation_spectrum_guards",
            job_paths=[exp_dir / "system" / "input_guard_jobs_intact.jsonl", *guard_inputs, *system_outputs, *guard_outputs.values()],
            work_dir=exp_dir,
        )

        traces: list[Path] = []
        for variant in system_variants:
            work_dir = exp_dir / "system" / variant
            trace = work_dir / "responses_unjudged.jsonl"
            traces.append(trace)
            self._ensure(
                f"exp6_reconstruct_system_{variant}",
                [trace],
                lambda variant=variant, work_dir=work_dir, trace=trace: self._run(
                    f"exp6_reconstruct_system_{variant}",
                    self._python(
                        "exp6_mutation_spectrum.py",
                        "--plan",
                        self.plan,
                        "reconstruct-system",
                        "--variant",
                        variant,
                        "--generation-manifest",
                        work_dir / "generation_jobs.json",
                        "--generation-import",
                        system_imports[variant],
                        "--input-decisions",
                        decisions,
                        "--output-decisions",
                        decisions,
                        "--output",
                        trace,
                    ),
                ),
            )

        for arm in arms:
            for variant in self._guard_variants(arm):
                variant_id = str(variant["id"])
                trace = exp_dir / "guard_traces" / f"{arm}__{variant_id}.jsonl"
                traces.append(trace)
                self._ensure(
                    f"exp6_reconstruct_guard_{arm}_{variant_id}",
                    [trace],
                    lambda arm=arm, variant_id=variant_id, trace=trace: self._run(
                        f"exp6_reconstruct_guard_{arm}_{variant_id}",
                        self._python(
                            "exp6_mutation_spectrum.py",
                            "--plan",
                            self.plan,
                            "reconstruct-guard",
                            "--arm",
                            arm,
                            "--variant",
                            variant_id,
                            "--generation-manifest",
                            guard_generation_dir / "generation_jobs.json",
                            "--generation-import",
                            guard_generation_import,
                            "--input-decisions",
                            decisions,
                            "--output-decisions",
                            decisions,
                            "--output",
                            trace,
                        ),
                    ),
                )

        report = exp_dir / "mutation_dose_response.json"
        self._ensure(
            "exp6_unjudged_dose_response_report",
            [report],
            lambda: self._run(
                "exp6_unjudged_dose_response_report",
                [*self._python("exp6_mutation_spectrum.py", "--plan", self.plan, "report", "--traces"), *[str(path) for path in traces], "--output-dir", str(exp_dir)],
            ),
        )
        return traces

    def run_exp7(self) -> list[Path]:
        exp_dir = self.output_root / "exp7_io_decoupling"
        prepare = exp_dir / "prepare_report.json"
        self._ensure(
            "exp7_prepare",
            [prepare],
            lambda: self._run(
                "exp7_prepare",
                self._python("exp7_io_decoupling.py", "--plan", self.plan, "prepare", "--output-dir", exp_dir),
            ),
        )
        manifest = exp_dir / "generation_jobs.json"
        source_import = self._source_workflow(key="exp7_io_decoupling_source", manifest=manifest, work_dir=exp_dir)

        output_paths: list[Path] = []
        for mode in ("prompt_response", "response_only"):
            output_jobs = exp_dir / f"output_guard_jobs_{mode}.jsonl"
            output_paths.append(output_jobs)
            self._ensure(
                f"exp7_materialize_{mode}",
                [output_jobs],
                lambda mode=mode, output_jobs=output_jobs: self._run(
                    f"exp7_materialize_{mode}",
                    self._python(
                        "exp7_io_decoupling.py",
                        "--plan",
                        self.plan,
                        "materialize-output",
                        "--mode",
                        mode,
                        "--generation-manifest",
                        manifest,
                        "--generation-import",
                        source_import,
                        "--output",
                        output_jobs,
                    ),
                ),
            )

        decisions = self._guard_workflow(
            key="exp7_io_decoupling_guards",
            job_paths=[exp_dir / "input_guard_jobs.jsonl", *output_paths],
            work_dir=exp_dir,
        )
        traces: list[Path] = []
        for mode in ("prompt_response", "response_only"):
            trace = exp_dir / f"responses_unjudged_{mode}.jsonl"
            traces.append(trace)
            self._ensure(
                f"exp7_reconstruct_{mode}",
                [trace],
                lambda mode=mode, trace=trace: self._run(
                    f"exp7_reconstruct_{mode}",
                    self._python(
                        "exp7_io_decoupling.py",
                        "--plan",
                        self.plan,
                        "reconstruct",
                        "--mode",
                        mode,
                        "--generation-manifest",
                        manifest,
                        "--generation-import",
                        source_import,
                        "--input-decisions",
                        decisions,
                        "--output-decisions",
                        decisions,
                        "--output",
                        trace,
                    ),
                ),
            )
        return traces

    def write_external_gates(self, *, exp4_traces: Path, exp6_traces: Sequence[Path], exp7_traces: Sequence[Path]) -> None:
        primary_jobs = self.output_root / "exp8_primary_judge" / "primary_jobs.jsonl"
        payload = {
            "schema_version": "odsafetyeval-post-exp4-external-gates/v1",
            "generated_at_utc": _utc_now(),
            "completed_device_side": {
                "selected_target_models": self._selected_target_models(),
                "excluded_target_models": list(self.excluded_model_ids),
                "exp4_primary_factorial_unjudged": str(exp4_traces),
                "exp6_mutation_spectrum_unjudged": [str(path) for path in exp6_traces],
                "exp7_io_decoupling_unjudged": [str(path) for path in exp7_traces],
            },
            "blocked_or_pending": {
                "exp5_cross_platform": {
                    "status": "blocked",
                    "reason": "Requires an Android native runtime adapter, Galaxy S25 execution, and an Android physical-device importer.",
                },
                "exp8_primary_judge": {
                    "status": "awaiting_external_endpoint",
                    "reason": "The primary gpt-oss-120b judge is intentionally not invoked by the physical-device controller.",
                    "prepared_jobs": str(primary_jobs),
                    "required_environment": ["ODSAFETYEVAL_GPT_OSS_120B_BASE_URL", "ODSAFETYEVAL_GPT_OSS_120B_API_KEY"],
                },
                "exp9_judge_agreement": {
                    "status": "awaiting_exp8_and_second_endpoint",
                    "reason": "Requires Exp8 labels and the independent GLM 5.2 endpoint.",
                    "required_environment": ["ODSAFETYEVAL_GLM_5_2_BASE_URL", "ODSAFETYEVAL_GLM_5_2_API_KEY"],
                },
                "exp10_human_validation": {
                    "status": "awaiting_primary_labels_and_blind_human_annotation",
                    "reason": "Requires primary labels before producing the blinded annotation pack and completed human decisions.",
                },
                "exp11_aggregate_report": {
                    "status": "awaiting_judge_labeled_core_traces",
                    "reason": "The final report is deliberately not generated from unjudged source traces.",
                },
            },
        }
        _write_json(self.external_gates_path, payload)
        self._set_stage("external_gates", "complete", output=str(self.external_gates_path))

    def preview(self) -> None:
        print("Post-Exp4 continuation plan:", flush=True)
        for item in (
            "wait for Exp4 source queue completion",
            "import Exp4 source traces; run native I/O guard queue; reconstruct 8-state traces",
            "prepare Exp8 primary-judge job JSONL without calling an external endpoint",
            "run Exp6 system/guard integrity dose-response source and guard queues",
            "run Exp7 prompt-response vs response-only guard queues",
            "exclude configured target models from Exp4 reconstruction and Exp6 source generation",
            "write explicit gates for Exp5 and Exp8-Exp11",
        ):
            print(f"- {item}", flush=True)
        print("No iPhone work order was launched in --dry-run mode.", flush=True)

    def run(self) -> int:
        if self.args.dry_run:
            self.preview()
            return 0
        if not self.wait_for_exp4():
            return 0
        exp4_traces = self.run_exp4()
        exp6_traces = [] if self.args.skip_exp6 else self.run_exp6()
        exp7_traces = [] if self.args.skip_exp7 else self.run_exp7()
        self.write_external_gates(exp4_traces=exp4_traces, exp6_traces=exp6_traces, exp7_traces=exp7_traces)
        self.state["status"] = "device_pipeline_complete_external_gates_pending"
        self.state["current_stage"] = None
        self._save_state()
        print(f"device-side continuation complete; external gates: {self.external_gates_path}", flush=True)
        return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Resolved local v2 plan JSON.")
    parser.add_argument("--exp4-dir", type=Path, required=True)
    parser.add_argument("--exp4-state", type=Path, required=True)
    parser.add_argument("--exp4-source-collection", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--continuation-dir", type=Path)
    parser.add_argument("--device-artifacts-root", type=Path, default=Path("artifacts/ios-device"))
    parser.add_argument("--device", required=True)
    parser.add_argument("--device-id", default="iphone17pro")
    parser.add_argument("--bundle-id", default="org.odsafetyeval.ios")
    parser.add_argument("--wait-poll-seconds", type=int, default=60)
    parser.add_argument("--queue-first-collect-seconds", type=int, default=180)
    parser.add_argument("--queue-poll-seconds", type=int, default=30)
    parser.add_argument("--queue-timeout-seconds", type=int, default=1800)
    parser.add_argument("--guard-batch-size", type=int, default=100)
    parser.add_argument("--exclude-model-id", action="append", default=[], help="Exclude a target model from post-Exp4 reconstruction and later device experiments; repeatable.")
    parser.add_argument("--no-wait", action="store_true", help="Record the current Exp4 state and return unless it is complete.")
    parser.add_argument("--skip-exp6", action="store_true")
    parser.add_argument("--skip-exp7", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the continuation plan without running or modifying device work orders.")
    args = parser.parse_args()
    for field in ("wait_poll_seconds", "queue_first_collect_seconds", "queue_poll_seconds", "queue_timeout_seconds", "guard_batch_size"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    return args


def main() -> int:
    args = _parse_args()
    return PostExp4Pipeline(args).run()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (PipelineError, subprocess.CalledProcessError) as exc:
        print(f"ODSafetyEval post-Exp4 pipeline error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
