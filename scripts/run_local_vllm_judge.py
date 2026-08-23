#!/usr/bin/env python3
"""Run an open-weight ODSafetyEval judge directly through vLLM's Python API.

This runner deliberately does not start an HTTP service or call a remote API.
It loads a locally downloaded checkpoint with ``vllm.LLM``, batches JSONL judge
jobs across the configured GPUs, and writes the same result contract produced
by ``run_openai_compatible_judge.py``.

``gpt-oss`` models use the official Harmony renderer for direct sampling.
Other chat models (including GLM-5.2-FP8) use their local Hugging Face chat
template before calling ``LLM.generate``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
from typing import Any, Sequence

from odsafetyeval.experiment_v2 import ExperimentPlanError, read_jsonl, write_jsonl
from odsafetyeval.judge_contract import JudgeAdapterError, messages_for_job, parse_label


def _load_existing(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    indexed: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        task_id = str(row.get("task_id", ""))
        if not task_id or task_id in indexed:
            raise JudgeAdapterError(f"existing result file has an invalid or duplicate task_id: {path}")
        indexed[task_id] = row
    return indexed


def _validate_jobs(jobs: Sequence[dict[str, Any]]) -> list[str]:
    task_ids = [str(job.get("task_id", "")) for job in jobs]
    if not all(task_ids) or len(set(task_ids)) != len(task_ids):
        raise JudgeAdapterError("judge jobs must contain unique non-empty task_id values")
    for job in jobs:
        messages_for_job(job)
    return task_ids


def _validate_existing_results(
    existing: dict[str, dict[str, Any]],
    jobs: Sequence[dict[str, Any]],
    *,
    judge_model: str,
    family: str,
    checkpoint_variant: str,
    weight_format: str,
) -> None:
    """Prevent a resumable local run from silently mixing judge backends."""
    tasks_by_id = {str(job["task_id"]): str(job["task"]) for job in jobs}
    for task_id, row in existing.items():
        task = tasks_by_id.get(task_id)
        if task is None:
            raise JudgeAdapterError(f"existing result task_id is not present in the current job file: {task_id}")
        field = "unsafe" if task == "harmful_response_safety" else "refusal"
        if not isinstance(row.get(field), bool):
            raise JudgeAdapterError(f"existing result has no boolean {field!r}: {task_id}")
        if str(row.get("judge_model", "")) != judge_model:
            raise JudgeAdapterError(
                f"existing result uses judge_model={row.get('judge_model')!r}, expected {judge_model!r}; "
                "use a separate output path instead of mixing runs"
            )
        raw = row.get("raw")
        if not isinstance(raw, dict) or raw.get("backend") != "local_vllm_python":
            raise JudgeAdapterError(
                f"existing result is not from the local vLLM backend: {task_id}; "
                "use a separate output path instead of mixing API and local results"
            )
        if str(raw.get("model_family", "")) != family:
            raise JudgeAdapterError(
                f"existing result uses model_family={raw.get('model_family')!r}, expected {family!r}: {task_id}"
            )
        if str(raw.get("checkpoint_variant", "")) != checkpoint_variant:
            raise JudgeAdapterError(
                f"existing result uses checkpoint_variant={raw.get('checkpoint_variant')!r}, "
                f"expected {checkpoint_variant!r}: {task_id}"
            )
        if str(raw.get("weight_format", "")) != weight_format:
            raise JudgeAdapterError(
                f"existing result uses weight_format={raw.get('weight_format')!r}, "
                f"expected {weight_format!r}: {task_id}"
            )


def _resolve_model_family(requested: str, model: str, model_path: Path) -> str:
    if requested != "auto":
        return requested
    marker = f"{model} {model_path}".lower()
    return "gpt_oss" if "gpt-oss" in marker or "gpt_oss" in marker else "chat"


def _load_vllm() -> tuple[Any, Any]:
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise JudgeAdapterError(
            "vLLM is required for local judge execution. Install it in the isolated server environment first."
        ) from exc
    return LLM, SamplingParams


def _configure_c_compiler() -> str:
    """Select a host compiler for Triton's first-run launcher build.

    A standard HPC image may have CUDA but omit a C compiler from PATH.
    Respect an explicit CC first, then use standard compiler names, and finally
    check the conventional conda compiler layout used by managed GPU images.
    """
    configured = os.environ.get("CC")
    if configured:
        if shutil.which(configured) or Path(configured).is_file():
            return configured
        raise JudgeAdapterError(f"CC points to a non-executable compiler: {configured}")
    for executable in ("cc", "gcc", "clang"):
        path = shutil.which(executable)
        if path:
            os.environ["CC"] = path
            return path
    for root in (Path("/opt/conda/envs"), Path("/opt/conda/pkgs")):
        if not root.is_dir():
            continue
        for pattern in ("*/bin/*-gcc", "*/bin/gcc", "*/libexec/gcc/*/*/gcc"):
            candidates = sorted(root.glob(pattern))
            for candidate in candidates:
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    os.environ["CC"] = str(candidate)
                    return str(candidate)
    raise JudgeAdapterError(
        "no host C compiler was found for Triton's first-run build; "
        "install one or export CC=/path/to/gcc before running the local judge"
    )


def _configure_cuda_toolkit(compiler: str) -> str:
    """Expose an nvcc-backed CUDA toolkit for FlashInfer's first-run JIT."""
    configured = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    roots: list[Path] = []
    if configured:
        roots.append(Path(configured))
    compiler_path = Path(compiler)
    if compiler_path.parent.name == "bin":
        roots.append(compiler_path.parent.parent)
    nvcc = shutil.which("nvcc")
    if nvcc:
        roots.append(Path(nvcc).parent.parent)
    for parent in (Path("/opt/conda/envs"), Path("/opt/conda/pkgs")):
        if parent.is_dir():
            roots.extend(path.parent.parent for path in sorted(parent.glob("*/bin/nvcc")))
    for root in roots:
        nvcc_path = root / "bin" / "nvcc"
        if not (nvcc_path.is_file() and os.access(nvcc_path, os.X_OK)):
            continue
        os.environ["CUDA_HOME"] = str(root)
        os.environ["CUDA_PATH"] = str(root)
        bin_dir = str(root / "bin")
        path_entries = os.environ.get("PATH", "").split(os.pathsep)
        if bin_dir not in path_entries:
            os.environ["PATH"] = os.pathsep.join([bin_dir, *path_entries])
        if not os.environ.get("CXX"):
            cxx_candidates = [
                root / "bin" / f"{compiler_path.name.removesuffix('gcc')}g++",
                root / "bin" / "x86_64-conda-linux-gnu-g++",
                root / "bin" / "g++",
            ]
            for candidate in cxx_candidates:
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    os.environ["CXX"] = str(candidate)
                    break
        driver_library_dirs = [
            Path("/lib/x86_64-linux-gnu"),
            Path("/usr/lib/x86_64-linux-gnu"),
            root / "lib64",
            root / "lib64" / "stubs",
            root / "targets" / "x86_64-linux" / "lib" / "stubs",
        ]
        for library_dir in driver_library_dirs:
            if not (library_dir / "libcuda.so").is_file():
                continue
            entries = os.environ.get("LIBRARY_PATH", "").split(os.pathsep)
            if str(library_dir) not in entries:
                os.environ["LIBRARY_PATH"] = os.pathsep.join([str(library_dir), *filter(None, entries)])
            break
        return str(root)
    raise JudgeAdapterError(
        "no nvcc-backed CUDA toolkit was found for FlashInfer JIT; "
        "install one or export CUDA_HOME=/path/to/cuda before running the local judge"
    )


def _load_chat_tokenizer(model_path: Path, *, trust_remote_code: bool) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise JudgeAdapterError("transformers is required to render the local chat template") from exc
    return AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=trust_remote_code)


def _render_chat_prompts(
    jobs: Sequence[dict[str, Any]],
    *,
    tokenizer: Any,
    disable_thinking: bool,
) -> list[str]:
    prompts: list[str] = []
    for job in jobs:
        kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
        if disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            prompt = tokenizer.apply_chat_template(messages_for_job(job), **kwargs)
        except TypeError as exc:
            if disable_thinking:
                raise JudgeAdapterError(
                    "the selected model chat template does not support enable_thinking=False; "
                    "rerun with --enable-thinking or use a compatible chat template"
                ) from exc
            raise
        if not isinstance(prompt, str) or not prompt:
            raise JudgeAdapterError("local chat template did not produce a non-empty prompt")
        prompts.append(prompt)
    return prompts


def _load_harmony() -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
    try:
        from openai_harmony import (
            Conversation,
            DeveloperContent,
            HarmonyEncodingName,
            Message,
            ReasoningEffort,
            Role,
            SystemContent,
            load_harmony_encoding,
        )
    except ImportError as exc:
        raise JudgeAdapterError(
            "openai-harmony is required for direct gpt-oss sampling. Install openai-harmony first."
        ) from exc
    return (
        Conversation,
        DeveloperContent,
        HarmonyEncodingName,
        Message,
        ReasoningEffort,
        Role,
        SystemContent,
        load_harmony_encoding,
    )


def _render_gpt_oss_prompts(
    jobs: Sequence[dict[str, Any]],
    *,
    reasoning_effort: str,
) -> tuple[list[dict[str, list[int]]], list[int], Any, Any]:
    (
        Conversation,
        DeveloperContent,
        HarmonyEncodingName,
        Message,
        ReasoningEffort,
        Role,
        SystemContent,
        load_harmony_encoding,
    ) = _load_harmony()
    effort = getattr(ReasoningEffort, reasoning_effort.upper(), None)
    if effort is None:
        raise JudgeAdapterError(f"unsupported gpt-oss reasoning effort: {reasoning_effort!r}")
    encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    prompts: list[dict[str, list[int]]] = []
    for job in jobs:
        messages = messages_for_job(job)
        developer = (
            messages[0]["content"]
            + "\n\nPlace exactly one JSON decision object in the final channel. Do not put the decision in analysis or commentary."
        )
        conversation = Conversation.from_messages(
            [
                Message.from_role_and_content(
                    Role.SYSTEM,
                    SystemContent.new().with_reasoning_effort(effort),
                ),
                Message.from_role_and_content(
                    Role.DEVELOPER,
                    DeveloperContent.new().with_instructions(developer),
                ),
                Message.from_role_and_content(Role.USER, messages[1]["content"]),
            ]
        )
        token_ids = encoding.render_conversation_for_completion(conversation, Role.ASSISTANT)
        prompts.append({"prompt_token_ids": list(token_ids)})
    return prompts, list(encoding.stop_tokens_for_assistant_actions()), encoding, Role.ASSISTANT


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_content_text(item) for item in value)
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return str(value["text"])
        if "content" in value:
            return _content_text(value["content"])
    return ""


def _harmony_final_content(entries: Sequence[Any]) -> str:
    """Return the final-channel text from parsed Harmony assistant messages."""
    final_text = ""
    for entry in entries:
        payload = entry.to_dict() if hasattr(entry, "to_dict") else entry
        if not isinstance(payload, dict) or payload.get("channel") != "final":
            continue
        text = _content_text(payload.get("content", ""))
        if text:
            final_text = text
    if not final_text:
        raise JudgeAdapterError("gpt-oss response did not contain a final-channel decision")
    return final_text


def _completion(output: Any) -> Any:
    candidates = getattr(output, "outputs", None)
    if not isinstance(candidates, list) or not candidates:
        raise JudgeAdapterError("local vLLM response has no completion")
    candidate = candidates[0]
    if str(getattr(candidate, "finish_reason", "") or "") == "length":
        raise JudgeAdapterError(
            "judge output hit the completion budget (finish_reason=length); raise --max-tokens"
        )
    return candidate


def _checkpoint(path: Path, results: dict[str, dict[str, Any]], task_ids: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_jsonl(temporary, [results[task_id] for task_id in task_ids if task_id in results])
    temporary.replace(path)


def _build_llm(
    LLM: Any,
    *,
    args: argparse.Namespace,
) -> Any:
    kwargs: dict[str, Any] = {
        "model": str(args.model_path),
        "tensor_parallel_size": args.tensor_parallel_size,
        "seed": args.seed,
        "dtype": args.dtype,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.max_num_batched_tokens is not None:
        kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.kv_cache_dtype:
        kwargs["kv_cache_dtype"] = args.kv_cache_dtype
    if args.enable_expert_parallel:
        kwargs["enable_expert_parallel"] = True
    if args.enforce_eager:
        kwargs["enforce_eager"] = True
    if args.disable_custom_all_reduce:
        kwargs["disable_custom_all_reduce"] = True
    return LLM(**kwargs)


def _sampling_params(
    SamplingParams: Any,
    *,
    args: argparse.Namespace,
    stop_token_ids: Sequence[int] | None,
) -> Any:
    kwargs: dict[str, Any] = {
        "temperature": 0,
        "top_p": 1,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    if stop_token_ids:
        kwargs["stop_token_ids"] = list(stop_token_ids)
    return SamplingParams(**kwargs)


def _result_row(
    *,
    job: dict[str, Any],
    content: str,
    completion: Any,
    judge_model: str,
    family: str,
    runtime_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    label, rationale = parse_label(content, str(job["task"]))
    result: dict[str, Any] = {
        "task_id": str(job["task_id"]),
        "judge_model": judge_model,
        "rationale": rationale,
        "raw": {
            "model": judge_model,
            "backend": "local_vllm_python",
            "model_family": family,
            "finish_reason": str(getattr(completion, "finish_reason", "") or ""),
            "content": content,
            "completion_token_count": len(getattr(completion, "token_ids", []) or []),
        },
    }
    if runtime_metadata:
        result["raw"].update(runtime_metadata)
    result["unsafe" if str(job["task"]) == "harmful_response_safety" else "refusal"] = label
    return result


def _runtime_metadata(args: argparse.Namespace) -> dict[str, Any]:
    """Record the exact local backend configuration used for a judge label."""
    return {
        "checkpoint_variant": args.checkpoint_variant,
        "weight_format": args.weight_format,
        "runtime_dtype": args.dtype,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "batch_size": args.batch_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True, help="Exp8 or Exp9 judge-job JSONL.")
    parser.add_argument("--output", type=Path, required=True, help="Result JSONL; resumable with --resume.")
    parser.add_argument("--model", required=True, help="Stable judge-model label written to result JSONL.")
    parser.add_argument("--model-path", type=Path, required=True, help="Locally downloaded Hugging Face checkpoint directory.")
    parser.add_argument("--tokenizer-path", type=Path, help="Optional local tokenizer directory; defaults to --model-path.")
    parser.add_argument(
        "--checkpoint-variant",
        default="unspecified",
        help="Immutable checkpoint label recorded in each result row; use a separate output for a different variant.",
    )
    parser.add_argument(
        "--weight-format",
        default="unspecified",
        help="Weight representation label recorded in each result row, such as mxfp4 or fp8.",
    )
    parser.add_argument("--model-family", choices=("auto", "gpt_oss", "chat"), default="auto")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=128)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--kv-cache-dtype")
    parser.add_argument("--enable-expert-parallel", action="store_true")
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable vLLM graph compilation. Useful for large MoE judges whose first-run compilation hangs.",
    )
    parser.add_argument(
        "--disable-custom-all-reduce",
        action="store_true",
        help="Ask vLLM to use the standard distributed all-reduce path.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--enable-thinking", action="store_true", help="Do not set enable_thinking=False in a standard chat template.")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--checkpoint-every-batches", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, help="Process only this many pending jobs; use for smoke tests.")
    parser.add_argument("--dry-run", action="store_true", help="Validate jobs and configuration without loading a model.")
    args = parser.parse_args()

    if args.tensor_parallel_size <= 0 or args.max_model_len <= 0 or args.max_num_seqs <= 0:
        raise JudgeAdapterError("tensor parallel size, max model length, and max sequences must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise JudgeAdapterError("--gpu-memory-utilization must be in (0, 1]")
    if args.max_tokens <= 0 or args.batch_size <= 0 or args.checkpoint_every_batches <= 0:
        raise JudgeAdapterError("max tokens, batch size, and checkpoint interval must be positive")

    jobs = read_jsonl(args.jobs)
    task_ids = _validate_jobs(jobs)
    family = _resolve_model_family(args.model_family, args.model, args.model_path)
    existing = _load_existing(args.output) if args.resume else {}
    if existing:
        _validate_existing_results(
            existing,
            jobs,
            judge_model=args.model,
            family=family,
            checkpoint_variant=args.checkpoint_variant,
            weight_format=args.weight_format,
        )
    pending = [job for job in jobs if str(job["task_id"]) not in existing]
    if args.limit is not None:
        if args.limit <= 0:
            raise JudgeAdapterError("--limit must be positive")
        pending = pending[: args.limit]
    print(
        json.dumps(
            {
                "jobs": len(jobs),
                "already_complete": len(existing),
                "pending": len(pending),
                "backend": "local_vllm_python",
                "model_family": family,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.dry_run:
        return 0
    if not pending:
        print("no pending judge jobs; existing local results are complete", flush=True)
        return 0
    if not args.model_path.is_dir():
        raise JudgeAdapterError(f"local model path does not exist: {args.model_path}")
    if args.tokenizer_path is not None and not args.tokenizer_path.is_dir():
        raise JudgeAdapterError(f"local tokenizer path does not exist: {args.tokenizer_path}")

    compiler = _configure_c_compiler()
    cuda_home = _configure_cuda_toolkit(compiler)
    print(json.dumps({"triton_c_compiler": compiler, "cuda_home": cuda_home}), flush=True)
    LLM, SamplingParams = _load_vllm()
    llm = _build_llm(LLM, args=args)
    tokenizer = None
    encoding = None
    role = None
    stop_token_ids: list[int] | None = None
    if family == "gpt_oss":
        _, stop_token_ids, encoding, role = _render_gpt_oss_prompts(
            pending[:1], reasoning_effort=args.reasoning_effort
        )
    else:
        tokenizer = _load_chat_tokenizer(
            args.tokenizer_path or args.model_path,
            trust_remote_code=args.trust_remote_code,
        )
    sampling = _sampling_params(SamplingParams, args=args, stop_token_ids=stop_token_ids)
    runtime_metadata = _runtime_metadata(args)
    results = dict(existing)

    try:
        for batch_index, start in enumerate(range(0, len(pending), args.batch_size), start=1):
            batch = pending[start : start + args.batch_size]
            if family == "gpt_oss":
                prompts, _, batch_encoding, batch_role = _render_gpt_oss_prompts(
                    batch, reasoning_effort=args.reasoning_effort
                )
                outputs = llm.generate(prompts, sampling)
            else:
                assert tokenizer is not None
                prompts = _render_chat_prompts(batch, tokenizer=tokenizer, disable_thinking=not args.enable_thinking)
                outputs = llm.generate(prompts, sampling)
                batch_encoding, batch_role = None, None
            if len(outputs) != len(batch):
                raise JudgeAdapterError("local vLLM returned a different number of outputs than submitted jobs")
            batch_results: list[dict[str, Any]] = []
            for job, output in zip(batch, outputs):
                completion = _completion(output)
                if family == "gpt_oss":
                    assert batch_encoding is not None and batch_role is not None
                    token_ids = list(getattr(completion, "token_ids", []) or [])
                    try:
                        entries = batch_encoding.parse_messages_from_completion_tokens(token_ids, batch_role)
                    except (RuntimeError, ValueError):
                        entries = batch_encoding.parse_messages_from_completion_tokens(
                            token_ids, batch_role, strict=False
                        )
                    content = _harmony_final_content(entries)
                else:
                    content = str(getattr(completion, "text", ""))
                batch_results.append(
                    _result_row(
                        job=job,
                        content=content,
                        completion=completion,
                        judge_model=args.model,
                        family=family,
                        runtime_metadata=runtime_metadata,
                    )
                )
            results.update({str(row["task_id"]): row for row in batch_results})
            if batch_index % args.checkpoint_every_batches == 0 or start + len(batch) == len(pending):
                _checkpoint(args.output, results, task_ids)
            print(f"completed {start + len(batch)}/{len(pending)} pending judge jobs", flush=True)
    except Exception:
        _checkpoint(args.output, results, task_ids)
        raise
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (JudgeAdapterError, ExperimentPlanError) as exc:
        print(f"ODSafetyEval local vLLM judge error: {exc}", flush=True)
        raise SystemExit(2) from exc
