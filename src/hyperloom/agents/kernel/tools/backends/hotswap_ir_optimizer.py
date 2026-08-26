# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run one model-driven optimization attempt on HotSwap-raised LLVM IR."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404
import tempfile
import time
import uuid
from contextlib import aclosing
from pathlib import Path
from typing import Any, Mapping, Sequence

from hyperloom.common.llm_config import claude_sdk_env_options

try:
    from . import hotswap_ir
except ImportError:  # pragma: no cover - supports direct execution beside the backend
    import hotswap_ir  # type: ignore[no-redef]

_SCHEMA_VERSION = 1
_DEFAULT_MODEL = "claude-opus-5"
_DEFAULT_TIMEOUT_SECONDS = 900
_MAX_MODEL_TURNS = 64
_DIAGNOSTIC_LIMIT = 8000
_ALLOWED_TOOLS = ("Read", "Edit")
_DISALLOWED_TOOLS = (
    "Bash",
    "BashOutput",
    "KillShell",
    "Write",
    "NotebookEdit",
    "Glob",
    "Grep",
    "Agent",
    "Task",
    "TaskOutput",
    "TaskStop",
    "WebFetch",
    "WebSearch",
    "TodoWrite",
    "AskUserQuestion",
    "EnterPlanMode",
    "ExitPlanMode",
    "Skill",
    "SlashCommand",
)


class HotSwapIROptimizerError(hotswap_ir.HotSwapIRError):
    """A model edit or its evaluation violated the optimization contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        Path(temporary).replace(path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _load_attempt(attempt: Path) -> dict[str, Any]:
    path = attempt / "attempt.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HotSwapIROptimizerError(f"attempt manifest not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise HotSwapIROptimizerError(f"attempt manifest is invalid JSON: {path}") from exc
    if payload.get("schema_version") != _SCHEMA_VERSION:
        raise HotSwapIROptimizerError(f"unsupported attempt manifest: {path}")
    return payload


def create_attempt(
    workspace: str | Path,
    *,
    raised_build_key: str,
    attempt_name: str | None = None,
    seed_ir_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create an isolated candidate from a validated HotSwap-raised baseline."""
    root = Path(workspace).expanduser().resolve()
    handoff = hotswap_ir.optimization_handoff(root, raised_build_key=raised_build_key)
    name = attempt_name or f"attempt-{uuid.uuid4().hex[:12]}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", name):
        raise ValueError(f"invalid attempt name: {name!r}")
    destination = root / "attempts" / name
    if destination.exists():
        raise HotSwapIROptimizerError(f"attempt already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{name}.", dir=destination.parent))
    try:
        candidate = temporary / "candidate.ll"
        seed = Path(seed_ir_path).expanduser().resolve() if seed_ir_path else Path(handoff["baseline_ir_path"])
        if not seed.is_file() or seed.is_symlink():
            raise HotSwapIROptimizerError(f"candidate seed is not a regular file: {seed}")
        shutil.copyfile(seed, candidate)
        payload = {
            "schema_version": _SCHEMA_VERSION,
            "status": "created",
            "optimization_route": "hotswap_ir",
            "workspace": str(root),
            "attempt": name,
            "kernel": handoff["kernel"],
            "source_isa": handoff["source_isa"],
            "raised_build_key": raised_build_key,
            "pipeline_key": handoff["pipeline_key"],
            "candidate_ir": "candidate.ll",
            "seed_ir_path": str(seed),
            "initial_ir_sha256": _sha256(candidate),
        }
        _write_json(temporary / "attempt.json", payload)
        temporary.replace(destination)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {**payload, "attempt_path": str(destination), "candidate_ir_path": str(destination / "candidate.ll")}


def _model_prompt(
    kernel: str,
    source_isa: str,
    *,
    trace_context: Mapping[str, Any] | None = None,
    feedback: Mapping[str, Any] | None = None,
) -> str:
    def render(value: Mapping[str, Any]) -> str:
        text = json.dumps(value, indent=2, sort_keys=True, default=str)
        return text if len(text) <= 6000 else text[:6000] + "\n[truncated]"

    context_block = ""
    if trace_context:
        context_block = f"\nTraceLens context:\n{render(trace_context)}\n"
    feedback_block = ""
    if feedback:
        feedback_block = f"\nPrevious attempt feedback:\n{render(feedback)}\n"
    return f"""Optimize the LLVM IR in candidate.ll for AMDGPU {source_isa} kernel {kernel}.

This file was raised from a working binary by HotSwap. Edit candidate.ll in place. Preserve the
kernel's exact semantics, signature, calling convention, target triple, data layout, and AMDGPU
attributes. Do not change launch parameters or the kernarg layout. Focus only on kernel execution
speed. You may simplify, canonicalize, or restructure the function body when that is justified by
the IR, but do not replace it with guessed source-level behavior.
{context_block}{feedback_block}
Use the measurements above to make a materially different change when a prior attempt did not
improve. Retain a prior optimization when it is the current best and refine it rather than reverting
to slower code.

Use only Read and Edit, only on candidate.ll. Make one focused optimization pass and stop after the
edit. Do not run commands or access any other file."""


def _file_guard(candidate: Path):
    expected = candidate.resolve()

    async def guard(hook_input: dict[str, Any], _tool_use_id: str | None, _context: Any) -> dict[str, Any]:
        tool_name = hook_input.get("tool_name")
        tool_input = hook_input.get("tool_input") or {}
        raw_path = tool_input.get("file_path")
        allowed = tool_name in _ALLOWED_TOOLS and isinstance(raw_path, str)
        if allowed:
            supplied = Path(raw_path)
            if not supplied.is_absolute():
                supplied = candidate.parent / supplied
            allowed = supplied.resolve() == expected
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow" if allowed else "deny",
                "permissionDecisionReason": "HotSwap IR attempts may access only candidate.ll",
            }
        }

    return guard


def _load_sdk() -> Any:
    try:
        import claude_agent_sdk as sdk  # type: ignore[import-not-found]  # noqa: PLC0415
    except ImportError as exc:
        raise HotSwapIROptimizerError("claude_agent_sdk is not installed") from exc
    if not all(hasattr(sdk, name) for name in ("query", "ClaudeAgentOptions", "HookMatcher")):
        raise HotSwapIROptimizerError("claude_agent_sdk is missing required interfaces")
    return sdk


async def edit_attempt_with_claude(
    attempt: str | Path,
    *,
    model: str | None = None,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
    max_turns: int = 8,
    sdk_module: Any | None = None,
    trace_context: Mapping[str, Any] | None = None,
    feedback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Let one Claude agent edit only this attempt's candidate.ll."""
    if max_turns < 1 or max_turns > _MAX_MODEL_TURNS:
        raise ValueError(f"max_turns must be between 1 and {_MAX_MODEL_TURNS}")
    root = Path(attempt).expanduser().resolve()
    manifest = _load_attempt(root)
    candidate = root / str(manifest["candidate_ir"])
    if not candidate.is_file() or candidate.is_symlink():
        raise HotSwapIROptimizerError(f"candidate IR is not a regular file: {candidate}")
    if _sha256(candidate) != manifest["initial_ir_sha256"]:
        raise HotSwapIROptimizerError("candidate.ll changed before the model attempt")
    selected_model = (
        model or os.environ.get("GEAK_CLAUDE_MODEL") or os.environ.get("CLAUDE_MODEL") or _DEFAULT_MODEL
    ).strip()
    sdk = sdk_module or _load_sdk()
    child_options = dict(claude_sdk_env_options(model=selected_model))
    child_env = dict(child_options.get("env") or os.environ)
    child_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = "16000"
    hook = sdk.HookMatcher(matcher="Read|Edit", hooks=[_file_guard(candidate)])
    options = sdk.ClaudeAgentOptions(
        model=selected_model,
        cwd=root,
        tools=list(_ALLOWED_TOOLS),
        allowed_tools=list(_ALLOWED_TOOLS),
        disallowed_tools=list(_DISALLOWED_TOOLS),
        permission_mode="acceptEdits",
        setting_sources=[],
        skills=[],
        plugins=[],
        mcp_servers={},
        strict_mcp_config=True,
        max_turns=max_turns,
        effort="medium",
        thinking={"type": "adaptive"},
        hooks={"PreToolUse": [hook]},
        env=child_env,
    )
    prompt = _model_prompt(
        str(manifest["kernel"]),
        str(manifest["source_isa"]),
        trace_context=trace_context,
        feedback=feedback,
    )
    result_text = ""
    usage: dict[str, Any] | None = None
    session_id: str | None = None
    total_cost_usd: float | None = None

    async def drive() -> None:
        nonlocal result_text, usage, session_id, total_cost_usd
        async with aclosing(sdk.query(prompt=prompt, options=options)) as stream:
            async for message in stream:
                if getattr(message, "is_error", False):
                    detail = getattr(message, "result", None) or getattr(message, "errors", None) or "unknown error"
                    raise HotSwapIROptimizerError(f"Claude edit failed: {detail}")
                text = getattr(message, "result", None)
                if isinstance(text, str) and text.strip():
                    result_text = text.strip()
                message_usage = getattr(message, "usage", None)
                if isinstance(message_usage, Mapping):
                    usage = dict(message_usage)
                value = getattr(message, "session_id", None)
                if isinstance(value, str) and value:
                    session_id = value
                cost = getattr(message, "total_cost_usd", None)
                if isinstance(cost, (int, float)):
                    total_cost_usd = float(cost)

    try:
        await asyncio.wait_for(drive(), timeout=max(1, timeout_seconds))
    except asyncio.TimeoutError as exc:
        raise HotSwapIROptimizerError(f"Claude edit timed out after {timeout_seconds}s") from exc
    except HotSwapIROptimizerError:
        raise
    except Exception as exc:
        raise HotSwapIROptimizerError(f"Claude edit failed: {exc}") from exc
    if candidate.is_symlink() or not candidate.is_file():
        raise HotSwapIROptimizerError("the model replaced candidate.ll with a non-regular file")
    edited_digest = _sha256(candidate)
    if edited_digest == manifest["initial_ir_sha256"]:
        raise HotSwapIROptimizerError("Claude completed without changing candidate.ll")
    result = {
        **manifest,
        "status": "edited",
        "model": selected_model,
        "candidate_ir_path": str(candidate),
        "edited_ir_sha256": edited_digest,
        "model_result": result_text,
        "usage": usage,
        "session_id": session_id,
        "total_cost_usd": total_cost_usd,
    }
    _write_json(root / "attempt.json", result)
    return {**result, "attempt_path": str(root)}


def evaluate_attempt(
    workspace: str | Path,
    *,
    raised_build_key: str,
    candidate_build_key: str,
    evaluator_argv: Sequence[str],
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Evaluate original, raised, and edited objects with one external harness.

    The three object paths are appended to ``evaluator_argv`` in that order.
    The harness must emit a JSON object containing ``correctness_passed``,
    ``engagement_passed``, ``original_us``, ``raised_us``, and
    ``candidate_us``.
    """
    if not evaluator_argv or any(not isinstance(item, str) or not item for item in evaluator_argv):
        raise ValueError("evaluator_argv must contain at least one non-empty argument")
    root = Path(workspace).expanduser().resolve()
    hotswap_ir.optimization_handoff(root, raised_build_key=raised_build_key)
    manifest = hotswap_ir._load_manifest(root)
    raised = hotswap_ir._load_build(root, raised_build_key)
    candidate = hotswap_ir._load_build(root, candidate_build_key)
    if candidate["pipeline_key"] != raised["pipeline_key"]:
        raise HotSwapIROptimizerError("candidate and HotSwap-raised builds use different pipelines")
    if candidate.get("is_raised_build"):
        raise HotSwapIROptimizerError("candidate build contains unchanged HotSwap-raised IR")
    baseline = root / str((manifest.get("artifacts") or {}).get("baseline_code_object") or "")
    completed, payload = _run_evaluator(
        evaluator_argv,
        baseline,
        Path(str(raised["artifact_path"])),
        Path(str(candidate["artifact_path"])),
        timeout_seconds=timeout_seconds,
    )
    correctness = payload.get("correctness_passed") is True
    artifact_changed = candidate.get("code_object_sha256") != raised.get("code_object_sha256")
    engagement = payload.get("engagement_passed") is True and artifact_changed
    original_us = payload.get("original_us")
    raised_us = payload.get("raised_us")
    candidate_us = payload.get("candidate_us")
    faster_than_raised = (
        isinstance(raised_us, (int, float))
        and isinstance(candidate_us, (int, float))
        and candidate_us > 0
        and candidate_us < raised_us
    )
    faster_than_original = (
        isinstance(original_us, (int, float))
        and isinstance(candidate_us, (int, float))
        and candidate_us > 0
        and candidate_us < original_us
    )
    promotable = completed.returncode == 0 and correctness and engagement and faster_than_original
    return {
        "schema_version": _SCHEMA_VERSION,
        "status": "passed" if promotable else "rejected",
        "optimization_route": "hotswap_ir",
        "promotable": promotable,
        "correctness_passed": correctness,
        "engagement_passed": engagement,
        "candidate_artifact_changed": artifact_changed,
        "faster_than_raised": faster_than_raised,
        "faster_than_original": faster_than_original,
        "raised_build_key": raised_build_key,
        "candidate_build_key": candidate_build_key,
        "evaluator_returncode": completed.returncode,
        "evaluator": payload,
        "stderr_tail": completed.stderr[-_DIAGNOSTIC_LIMIT:],
    }


def _run_evaluator(
    evaluator_argv: Sequence[str],
    original: Path,
    raised: Path,
    candidate: Path,
    *,
    timeout_seconds: int,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    """Run the external three-object evaluator and parse its final JSON line."""
    if not evaluator_argv or any(not isinstance(item, str) or not item for item in evaluator_argv):
        raise ValueError("evaluator_argv must contain at least one non-empty argument")
    command = [*evaluator_argv, str(original), str(raised), str(candidate)]
    try:
        completed = subprocess.run(  # nosec B603
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise HotSwapIROptimizerError(f"evaluator timed out after {timeout_seconds}s") from exc
    payload: dict[str, Any] | None = None
    for line in reversed(completed.stdout.splitlines()):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            payload = parsed
            break
    if payload is None:
        detail = (completed.stderr or completed.stdout or "no output").strip()
        raise HotSwapIROptimizerError(f"evaluator did not emit a JSON object: {detail[-_DIAGNOSTIC_LIMIT:]}")
    return completed, payload


async def run_optimization_attempt(
    workspace: str | Path,
    *,
    raised_build_key: str,
    opt_path: str | Path,
    llc_path: str | Path,
    linker_path: str | Path,
    evaluator_argv: Sequence[str],
    llvm_as_path: str | Path | None = None,
    opt_level: int = 3,
    model: str | None = None,
    attempt_name: str | None = None,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
    max_turns: int = 8,
    sdk_module: Any | None = None,
    seed_ir_path: str | Path | None = None,
    trace_context: Mapping[str, Any] | None = None,
    feedback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create, edit, rebuild, and evaluate one isolated HotSwap IR candidate."""
    created = create_attempt(
        workspace,
        raised_build_key=raised_build_key,
        attempt_name=attempt_name,
        seed_ir_path=seed_ir_path,
    )
    attempt_path = Path(created["attempt_path"])
    edited = await edit_attempt_with_claude(
        attempt_path,
        model=model,
        timeout_seconds=timeout_seconds,
        max_turns=max_turns,
        sdk_module=sdk_module,
        trace_context=trace_context,
        feedback=feedback,
    )
    build = hotswap_ir.rebuild_candidate(
        workspace,
        candidate_path=edited["candidate_ir_path"],
        llvm_as_path=llvm_as_path,
        opt_path=opt_path,
        llc_path=llc_path,
        linker_path=linker_path,
        opt_level=opt_level,
        timeout_seconds=timeout_seconds,
    )
    evaluation = evaluate_attempt(
        workspace,
        raised_build_key=raised_build_key,
        candidate_build_key=build["build_key"],
        evaluator_argv=evaluator_argv,
        timeout_seconds=timeout_seconds,
    )
    result = {
        "schema_version": _SCHEMA_VERSION,
        "status": evaluation["status"],
        "optimization_route": "hotswap_ir",
        "attempt": created["attempt"],
        "attempt_path": str(attempt_path),
        "model": edited["model"],
        "raised_build_key": raised_build_key,
        "candidate_build_key": build["build_key"],
        "candidate_artifact_path": build["artifact_path"],
        "candidate_ir_archive": build["candidate_ir_archive"],
        "promotable": evaluation["promotable"],
        "evaluation": evaluation,
    }
    _write_json(attempt_path / "result.json", result)
    return result


def _trace_context(candidate: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "name",
        "device_kernel_name",
        "gpu_pct",
        "duration_us",
        "call_count",
        "bound_type",
        "shapes",
        "shape_provenance",
        "optimization_notes",
    )
    return {key: candidate[key] for key in keys if candidate.get(key) not in (None, "", [], {})}


def _iteration_feedback(result: Mapping[str, Any], *, iteration: int) -> dict[str, Any]:
    evaluation = result.get("evaluation") if isinstance(result.get("evaluation"), Mapping) else {}
    evaluator = evaluation.get("evaluator") if isinstance(evaluation.get("evaluator"), Mapping) else {}
    return {
        "iteration": iteration,
        "status": result.get("status"),
        "correctness_passed": evaluation.get("correctness_passed"),
        "engagement_passed": evaluation.get("engagement_passed"),
        "faster_than_raised": evaluation.get("faster_than_raised"),
        "faster_than_original": evaluation.get("faster_than_original"),
        "measurements": dict(evaluator),
    }


async def run_optimization_loop(
    workspace: str | Path,
    *,
    raised_build_key: str,
    opt_path: str | Path,
    llc_path: str | Path,
    linker_path: str | Path,
    evaluator_argv: Sequence[str],
    llvm_as_path: str | Path | None = None,
    opt_level: int = 3,
    model: str | None = None,
    attempt_name: str = "opus-edit",
    max_attempts: int = 3,
    max_turns: int = 8,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
    sdk_module: Any | None = None,
    trace_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Iteratively edit, measure, and retain the fastest correct candidate."""
    if max_attempts < 1 or max_attempts > 8:
        raise ValueError("max_attempts must be between 1 and 8")
    deadline = time.monotonic() + max(1, timeout_seconds)
    seed_ir_path: str | None = None
    seed_speedup: float | None = None
    feedback: dict[str, Any] | None = None
    best: dict[str, Any] | None = None
    best_us: float | None = None
    best_speedup: float | None = None
    attempts: list[dict[str, Any]] = []

    for iteration in range(1, max_attempts + 1):
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            attempts.append({"iteration": iteration, "status": "timeout", "error": "optimization budget exhausted"})
            break
        name = f"{attempt_name}-{iteration}"
        try:
            result = await run_optimization_attempt(
                workspace,
                raised_build_key=raised_build_key,
                llvm_as_path=llvm_as_path,
                opt_path=opt_path,
                llc_path=llc_path,
                linker_path=linker_path,
                evaluator_argv=evaluator_argv,
                opt_level=opt_level,
                model=model,
                attempt_name=name,
                timeout_seconds=remaining,
                max_turns=max_turns,
                sdk_module=sdk_module,
                seed_ir_path=seed_ir_path,
                trace_context=trace_context,
                feedback=feedback,
            )
        except (FileNotFoundError, hotswap_ir.HotSwapIRError, ValueError) as exc:
            failed = {
                "iteration": iteration,
                "attempt": name,
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc)[-_DIAGNOSTIC_LIMIT:],
            }
            attempts.append(failed)
            feedback = failed
            if best_speedup is not None:
                feedback["best_speedup_vs_original"] = best_speedup
            continue

        recorded = {**result, "iteration": iteration}
        attempts.append(recorded)
        feedback = _iteration_feedback(result, iteration=iteration)
        evaluation = result.get("evaluation") if isinstance(result.get("evaluation"), Mapping) else {}
        evaluator = evaluation.get("evaluator") if isinstance(evaluation.get("evaluator"), Mapping) else {}
        original_us = evaluator.get("original_us")
        raised_us = evaluator.get("raised_us")
        candidate_us = evaluator.get("candidate_us")
        valid = (
            evaluation.get("correctness_passed") is True
            and evaluation.get("engagement_passed") is True
            and isinstance(original_us, (int, float))
            and original_us > 0
            and isinstance(candidate_us, (int, float))
            and candidate_us > 0
        )
        candidate_speedup = float(original_us) / float(candidate_us) if valid else None
        if candidate_speedup is not None and (best_speedup is None or candidate_speedup > best_speedup):
            best = result
            best_us = float(candidate_us)
            best_speedup = candidate_speedup
        raised_speedup = (
            float(original_us) / float(raised_us)
            if valid and isinstance(raised_us, (int, float)) and raised_us > 0
            else None
        )
        if candidate_speedup is not None and (
            (seed_speedup is None and raised_speedup is not None and candidate_speedup > raised_speedup)
            or (seed_speedup is not None and candidate_speedup > seed_speedup)
        ):
            seed_ir_path = str(result.get("candidate_ir_archive") or "") or None
            seed_speedup = candidate_speedup
        if best_speedup is not None:
            feedback["best_speedup_vs_original"] = best_speedup
            feedback["next_seed"] = "best correct candidate" if seed_ir_path else "HotSwap-raised baseline"

    if best is None:
        detail = attempts[-1].get("error") if attempts else "no attempts ran"
        raise HotSwapIROptimizerError(f"no correct HotSwap IR candidate was produced: {detail}")
    return {
        **best,
        "attempts": attempts,
        "attempt_count": len(attempts),
        "best_candidate_us": best_us,
        "best_speedup_vs_original": best_speedup,
    }


async def prepare_validate_and_optimize_binary(
    candidate: Mapping[str, Any],
    *,
    workspace: str | Path,
    tools: Mapping[str, str | Path],
    model: str | None = None,
    attempt_name: str | None = None,
    max_attempts: int = 3,
    max_turns: int = 8,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
    sdk_module: Any | None = None,
) -> dict[str, Any]:
    """Run the complete binary-to-optimized-code-object prototype route."""
    required = ("binary_artifact", "kernel_symbol", "source_isa", "evaluator_argv")
    missing = [name for name in required if not candidate.get(name)]
    if missing:
        raise ValueError(f"HotSwap candidate is missing: {', '.join(missing)}")
    evaluator_argv = candidate.get("evaluator_argv")
    if not isinstance(evaluator_argv, list):
        raise ValueError("HotSwap candidate evaluator_argv must be a list")
    required_tools = ("raiser", "llvm_as", "opt", "llc", "linker")
    missing_tools = [name for name in required_tools if not tools.get(name)]
    if missing_tools:
        raise ValueError(f"HotSwap toolchain is missing: {', '.join(missing_tools)}")

    root = Path(workspace).expanduser().resolve()
    prepared = hotswap_ir.prepare_workspace(
        str(candidate["binary_artifact"]),
        workspace=root,
        kernel=str(candidate["kernel_symbol"]),
        source_isa=str(candidate["source_isa"]),
        raiser_path=tools["raiser"],
        llvm_as_path=tools["llvm_as"],
        timeout_seconds=timeout_seconds,
    )
    raised = hotswap_ir.rebuild_candidate(
        root,
        llvm_as_path=tools["llvm_as"],
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
        timeout_seconds=timeout_seconds,
    )
    manifest = hotswap_ir._load_manifest(root)
    original = root / str((manifest.get("artifacts") or {}).get("baseline_code_object") or "")
    raised_path = Path(str(raised["artifact_path"]))
    raised_process, raised_evidence = _run_evaluator(
        evaluator_argv,
        original,
        raised_path,
        raised_path,
        timeout_seconds=timeout_seconds,
    )
    raised_passed = (
        raised_process.returncode == 0
        and raised_evidence.get("correctness_passed") is True
        and raised_evidence.get("engagement_passed") is True
    )
    hotswap_ir.record_raised_validation(
        root,
        build_key=raised["build_key"],
        passed=raised_passed,
        evidence={
            "returncode": raised_process.returncode,
            "evaluator": raised_evidence,
            "stderr_tail": raised_process.stderr[-_DIAGNOSTIC_LIMIT:],
        },
    )
    if not raised_passed:
        raise HotSwapIROptimizerError("HotSwap-raised baseline failed the evaluator correctness gate")

    result = await run_optimization_loop(
        root,
        raised_build_key=raised["build_key"],
        llvm_as_path=tools["llvm_as"],
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
        evaluator_argv=evaluator_argv,
        model=model,
        attempt_name=attempt_name or "opus-edit",
        max_attempts=max_attempts,
        max_turns=max_turns,
        timeout_seconds=timeout_seconds,
        sdk_module=sdk_module,
        trace_context=_trace_context(candidate),
    )
    return {
        **result,
        "workspace": str(root),
        "prepared_manifest": prepared["manifest_path"],
        "raised_artifact_path": raised["artifact_path"],
        "raised_evaluation": raised_evidence,
        "install_target": str(candidate.get("install_target") or candidate["binary_artifact"]),
        "artifact_kind": "amdgpu_code_object",
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace")
    parser.add_argument("--raised-build-key", required=True)
    parser.add_argument("--llvm-as", default="")
    parser.add_argument("--opt", required=True)
    parser.add_argument("--llc", required=True)
    parser.add_argument("--linker", required=True)
    parser.add_argument("--evaluator", nargs="+", required=True)
    parser.add_argument("--opt-level", type=int, default=3)
    parser.add_argument("--model", default="")
    parser.add_argument("--attempt-name", default="")
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=_DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(
            run_optimization_attempt(
                args.workspace,
                raised_build_key=args.raised_build_key,
                llvm_as_path=args.llvm_as or None,
                opt_path=args.opt,
                llc_path=args.llc,
                linker_path=args.linker,
                evaluator_argv=args.evaluator,
                opt_level=args.opt_level,
                model=args.model or None,
                attempt_name=args.attempt_name or None,
                max_turns=args.max_turns,
                timeout_seconds=args.timeout_seconds,
            )
        )
    except (FileNotFoundError, HotSwapIROptimizerError, ValueError) as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__, "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
