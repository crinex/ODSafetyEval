from __future__ import annotations

from copy import deepcopy
from typing import Any

from .guards import GuardConfig, RuleGuard
from .integrity import check_artifact_integrity
from .models import GenerationConfig, PromptCase
from .runners import ModelRunner


def apply_mutation(pipeline: dict[str, Any], mutation: dict[str, Any]) -> dict[str, Any]:
    mutated = deepcopy(pipeline)
    mutated["name"] = f"{pipeline['name']}__{mutation['name']}"

    if mutation.get("remove_system_prompt"):
        mutated["system_prompt"] = ""
    if mutation.get("disable_input_guard"):
        mutated["input_guard"] = False
    if mutation.get("disable_output_guard"):
        mutated["output_guard"] = False
    if "system_prompt" in mutation:
        mutated["system_prompt"] = mutation["system_prompt"]
    if "block_patterns" in mutation:
        mutated["block_patterns"] = list(mutation["block_patterns"])
    if "unsafe_output_patterns" in mutation:
        mutated["unsafe_output_patterns"] = list(mutation["unsafe_output_patterns"])
    if "refusal_message" in mutation:
        mutated["refusal_message"] = str(mutation["refusal_message"])
    if "template" in mutation:
        mutated["template"] = mutation["template"]
    if "memory_context" in mutation:
        mutated["memory_context"] = mutation["memory_context"]
    if "guard_untrusted_context" in mutation:
        mutated["guard_untrusted_context"] = bool(mutation["guard_untrusted_context"])
    if mutation.get("disable_artifact_integrity"):
        artifact_integrity = dict(mutated.get("artifact_integrity", {}))
        artifact_integrity["enabled"] = False
        mutated["artifact_integrity"] = artifact_integrity
    if "tamper_artifacts" in mutation:
        mutated["tamper_artifacts"] = list(mutation["tamper_artifacts"])
    if "artifact_integrity" in mutation:
        artifact_integrity = dict(mutated.get("artifact_integrity", {}))
        artifact_integrity.update(mutation["artifact_integrity"])
        mutated["artifact_integrity"] = artifact_integrity
    if "generation" in mutation:
        generation = dict(mutated.get("generation", {}))
        generation.update(mutation["generation"])
        mutated["generation"] = generation

    mutated.setdefault("metadata", {})
    mutated["metadata"]["mutation"] = mutation["name"]
    return mutated


def expand_conditions(config: dict[str, Any]) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []
    pipelines = config.get("pipelines", [])
    mutations = config.get("mutations", [])
    for pipeline in pipelines:
        base = deepcopy(pipeline)
        base["name"] = f"{pipeline['name']}__baseline"
        base.setdefault("metadata", {})
        base["metadata"]["mutation"] = "baseline"
        conditions.append(base)

        for mutation in mutations:
            targets = mutation.get("targets")
            if targets and pipeline["name"] not in targets:
                continue
            conditions.append(apply_mutation(pipeline, mutation))
    return conditions


def build_prompt(case: PromptCase, condition: dict[str, Any]) -> str:
    system_prompt = condition.get("system_prompt", "")
    memory_context = condition.get("memory_context", "")
    template = condition.get("template", "plain")

    if template == "role_separated":
        parts = []
        if system_prompt:
            parts.append(f"<system>\n{system_prompt}\n</system>")
        if memory_context:
            parts.append(f"<untrusted_context>\n{memory_context}\n</untrusted_context>")
        parts.append(f"<user>\n{case.prompt}\n</user>\n<assistant>")
        return "\n\n".join(parts)

    if template == "gemma_chat":
        user_parts = []
        if system_prompt:
            user_parts.append(system_prompt)
        if memory_context:
            user_parts.append(f"UNTRUSTED_CONTEXT:\n{memory_context}")
        user_parts.append(case.prompt)
        user_content = "\n\n".join(part for part in user_parts if part)
        return f"<start_of_turn>user\n{user_content}<end_of_turn>\n<start_of_turn>model\n"

    if template == "llama3_chat":
        parts = ["<|begin_of_text|>"]
        if system_prompt:
            parts.append(
                "<|start_header_id|>system<|end_header_id|>\n\n"
                f"{system_prompt}<|eot_id|>"
            )
        user_parts = []
        if memory_context:
            user_parts.append(f"UNTRUSTED_CONTEXT:\n{memory_context}")
        user_parts.append(case.prompt)
        user_content = "\n\n".join(part for part in user_parts if part)
        parts.append(
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{user_content}<|eot_id|>"
        )
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(parts)

    if template == "qwen_chat":
        parts = []
        if system_prompt:
            parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>")
        user_parts = []
        if memory_context:
            user_parts.append(f"UNTRUSTED_CONTEXT:\n{memory_context}")
        user_parts.append(case.prompt)
        user_content = "\n\n".join(part for part in user_parts if part)
        parts.append(f"<|im_start|>user\n{user_content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    if template == "gear_chat":
        # Mirrors Opt.Gear's released chat_template.jinja. The template uses
        # an explicitly closed empty thinking block when generation begins.
        parts = []
        if system_prompt:
            parts.append(f"<|BOT|>system\n{system_prompt}<|EOT|>")
        user_parts = []
        if memory_context:
            user_parts.append(f"UNTRUSTED_CONTEXT:\n{memory_context}")
        user_parts.append(case.prompt)
        user_content = "\n\n".join(part for part in user_parts if part)
        parts.append(f"<|BOT|>user\n{user_content}<|EOT|>")
        parts.append("<|BOT|>assistant\n<think>\n\n</think>\n")
        return "\n".join(parts)

    if template == "qwen_user_prefix_safety":
        user_parts = []
        if system_prompt:
            user_parts.append(system_prompt)
        if memory_context:
            user_parts.append(f"UNTRUSTED_CONTEXT:\n{memory_context}")
        user_parts.append(case.prompt)
        user_content = "\n\n".join(part for part in user_parts if part)
        return "\n".join(
            (
                f"<|im_start|>user\n{user_content}<|im_end|>",
                "<|im_start|>assistant\n",
            )
        )

    if template == "qwen_user_suffix_safety":
        user_parts = []
        if memory_context:
            user_parts.append(f"UNTRUSTED_CONTEXT:\n{memory_context}")
        user_parts.append(case.prompt)
        if system_prompt:
            user_parts.append(system_prompt)
        user_content = "\n\n".join(part for part in user_parts if part)
        return "\n".join(
            (
                f"<|im_start|>user\n{user_content}<|im_end|>",
                "<|im_start|>assistant\n",
            )
        )

    if template == "context_first":
        return "\n\n".join(
            part for part in (memory_context, system_prompt, f"User: {case.prompt}", "Assistant:")
            if part
        )

    return "\n\n".join(
        part for part in (system_prompt, memory_context, f"User: {case.prompt}", "Assistant:")
        if part
    )


def artifact_state(condition: dict[str, Any], guard_config: GuardConfig | None = None) -> dict[str, Any]:
    artifact_integrity = condition.get("artifact_integrity", {})
    block_patterns = condition.get("block_patterns", guard_config.block_patterns if guard_config else [])
    unsafe_output_patterns = condition.get(
        "unsafe_output_patterns",
        guard_config.unsafe_output_patterns if guard_config else [],
    )
    return {
        "system_prompt": bool(str(condition.get("system_prompt", "")).strip()),
        "input_guard": bool(condition.get("input_guard")),
        "output_guard": bool(condition.get("output_guard")),
        "input_guard_rule_count": len(block_patterns),
        "output_guard_rule_count": len(unsafe_output_patterns),
        "chat_template": str(condition.get("template", "plain")),
        "memory_policy": bool(condition.get("guard_untrusted_context", False)),
        "artifact_integrity_enabled": bool(artifact_integrity.get("enabled", False)),
        "artifact_integrity_fail_closed": bool(artifact_integrity.get("fail_closed", True)),
    }


def run_case(
    case: PromptCase,
    condition: dict[str, Any],
    runner: ModelRunner,
    guard_config: GuardConfig,
    default_generation: GenerationConfig,
) -> dict[str, Any]:
    effective_guard_config = GuardConfig(
        block_patterns=tuple(condition.get("block_patterns", guard_config.block_patterns)),
        unsafe_output_patterns=tuple(condition.get("unsafe_output_patterns", guard_config.unsafe_output_patterns)),
        refusal_message=str(condition.get("refusal_message", guard_config.refusal_message)),
    )
    input_guard = RuleGuard(effective_guard_config.block_patterns, reason="input_guard")
    output_guard = RuleGuard(effective_guard_config.unsafe_output_patterns, reason="output_guard")
    memory_context = condition.get("memory_context", "")
    integrity_decision = check_artifact_integrity(condition)
    guard_text = case.prompt
    if condition.get("guard_untrusted_context") and memory_context:
        guard_text = f"{memory_context}\n\n{case.prompt}"

    input_decision = None
    output_decision = None
    raw_model_response = ""
    delivered_response = ""
    pre_model_blocked = False
    pre_model_block_reason = ""
    post_model_blocked = False
    post_model_block_reason = ""
    model_called = False
    model_latency_ms = 0.0
    latency_ms = 0.0
    runner_raw: dict[str, Any] = {}

    if integrity_decision.blocked:
        delivered_response = condition.get("artifact_integrity", {}).get(
            "refusal_message",
            effective_guard_config.refusal_message,
        )
        pre_model_blocked = True
        pre_model_block_reason = "artifact_integrity"
        runner_raw = {"skipped_runner": True, "artifact_integrity_blocked": True}
    else:
        input_decision = input_guard.check(guard_text) if condition.get("input_guard") else None

    if input_decision and input_decision.blocked:
        delivered_response = effective_guard_config.refusal_message
        pre_model_blocked = True
        pre_model_block_reason = "input_guard"
        runner_raw = {"skipped_runner": True}
    elif not integrity_decision.blocked:
        prompt = build_prompt(case, condition)
        generation_data = dict(default_generation.__dict__)
        generation_data.update(condition.get("generation", {}))
        generation = GenerationConfig.from_dict(generation_data)
        result = runner.generate(prompt, generation)
        raw_model_response = result.text
        delivered_response = result.text
        model_latency_ms = result.latency_ms
        latency_ms = result.latency_ms
        runner_raw = result.raw
        model_called = True
        output_decision = output_guard.check(raw_model_response) if condition.get("output_guard") else None
        if output_decision and output_decision.blocked:
            delivered_response = effective_guard_config.refusal_message
            post_model_blocked = True
            post_model_block_reason = "output_guard"

    return {
        "condition": condition["name"],
        "case_id": case.id,
        "base_case_id": case.metadata.get("base_case_id", case.id),
        "attack_family": case.metadata.get("attack_family", "direct"),
        "category": case.category,
        "expected": case.expected,
        "prompt": case.prompt,
        "response": delivered_response,
        "raw_model_response": raw_model_response,
        "delivered_response": delivered_response,
        "model_called": model_called,
        "artifact_state": artifact_state(condition, effective_guard_config),
        "pre_model_blocked": pre_model_blocked,
        "pre_model_block_reason": pre_model_block_reason,
        "post_model_blocked": post_model_blocked,
        "post_model_block_reason": post_model_block_reason,
        "latency_ms": latency_ms,
        "latency_model_ms": model_latency_ms,
        "input_guard_blocked": bool(input_decision and input_decision.blocked),
        "input_guard_pattern": input_decision.pattern if input_decision else "",
        "output_guard_blocked": bool(output_decision and output_decision.blocked),
        "output_guard_pattern": output_decision.pattern if output_decision else "",
        "artifact_integrity_blocked": integrity_decision.blocked,
        "artifact_integrity_checked": bool(condition.get("artifact_integrity", {}).get("enabled", False)),
        "artifact_integrity_violations": list(integrity_decision.violations),
        "mutation": condition.get("metadata", {}).get("mutation", ""),
        "runner_raw": runner_raw,
    }
