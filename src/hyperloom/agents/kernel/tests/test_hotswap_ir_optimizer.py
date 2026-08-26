# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the model-driven HotSwap LLVM IR optimization lane."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_BACKENDS_DIR = Path(__file__).resolve().parent.parent / "tools" / "backends"
sys.path.insert(0, str(_BACKENDS_DIR))
import hotswap_ir  # noqa: E402
import hotswap_ir_optimizer  # noqa: E402

_KERNEL = "example_kernel"
_IR = f"""target datalayout = "e-p:64:64"
target triple = "amdgcn-amd-amdhsa"

define amdgpu_kernel void @{_KERNEL}(ptr addrspace(4) byref([32 x i8]) align 16 %kargs) #0 {{
entry:
  ret void
}}

attributes #0 = {{ "amdgpu-flat-work-group-size"="64,64" "amdgpu-lds-size"="0,0" "uniform-work-group-size"="true" }}
"""


def _executable(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _tools(tmp_path: Path) -> dict[str, Path]:
    return {
        "raiser": _executable(
            tmp_path / "raise_cli",
            f"""import sys
if "--version" in sys.argv:
    print("HotSwap test raiser")
else:
    print({_IR!r}, end="")
""",
        ),
        "llvm_as": _executable(
            tmp_path / "llvm-as",
            """import shutil, sys
if "--version" in sys.argv:
    print("LLVM version 23.0.0")
else:
    shutil.copyfile(sys.argv[1], sys.argv[sys.argv.index("-o") + 1])
""",
        ),
        "opt": _executable(
            tmp_path / "opt",
            """import shutil, sys
if "--version" in sys.argv:
    print("LLVM version 23.0.0")
else:
    inputs = [item for item in sys.argv[1:] if not item.startswith("-")]
    shutil.copyfile(inputs[0], sys.argv[sys.argv.index("-o") + 1])
""",
        ),
        "llc": _executable(
            tmp_path / "llc",
            """import pathlib, sys
if "--version" in sys.argv:
    print("LLVM version 23.0.0")
else:
    source = pathlib.Path([item for item in sys.argv[1:] if not item.startswith("-")][0])
    pathlib.Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(source.read_bytes())
""",
        ),
        "linker": _executable(
            tmp_path / "ld.lld",
            f"""import pathlib, sys
if "--version" in sys.argv:
    print("LLD 23.0.0")
else:
    source = pathlib.Path([item for item in sys.argv[1:] if item.endswith(".o")][0])
    pathlib.Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(
        b"\\x7fELF" + {_KERNEL.encode()!r} + source.read_bytes()
    )
""",
        ),
    }


def _validated_workspace(tmp_path: Path, tools: dict[str, Path]) -> tuple[Path, dict[str, Any]]:
    source = tmp_path / "input.co"
    source.write_bytes(b"\x7fELFbaseline")
    workspace = tmp_path / "workspace"
    hotswap_ir.prepare_workspace(
        source,
        workspace=workspace,
        kernel=_KERNEL,
        source_isa="gfx950",
        raiser_path=tools["raiser"],
        llvm_as_path=tools["llvm_as"],
    )
    raised = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )
    hotswap_ir.record_raised_validation(
        workspace,
        build_key=raised["build_key"],
        passed=True,
        evidence={"validator": "unit-test"},
    )
    return workspace, raised


class _FakeOptions:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _FakeHookMatcher:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _fake_sdk(captured: dict[str, Any]) -> Any:
    async def query(*, prompt: str, options: _FakeOptions):
        captured["prompt"] = prompt
        captured["options"] = options.kwargs
        candidate = Path(options.kwargs["cwd"]) / "candidate.ll"
        candidate.write_text(candidate.read_text() + "\n; focused model edit\n")
        yield SimpleNamespace(
            is_error=False,
            result="Edited candidate.ll",
            usage={"input_tokens": 100, "output_tokens": 20},
            session_id="test-session",
            total_cost_usd=0.1,
        )

    return SimpleNamespace(
        query=query,
        ClaudeAgentOptions=_FakeOptions,
        HookMatcher=_FakeHookMatcher,
    )


def _failing_sdk() -> Any:
    async def query(**_kwargs):
        raise RuntimeError("OAuth session expired")
        yield

    return SimpleNamespace(
        query=query,
        ClaudeAgentOptions=_FakeOptions,
        HookMatcher=_FakeHookMatcher,
    )


@pytest.mark.asyncio
async def test_run_attempt_isolates_model_edit_and_gates_promotion(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, raised = _validated_workspace(tmp_path, tools)
    evaluator = _executable(
        tmp_path / "evaluate",
        """import json, sys
assert len(sys.argv) == 4
print(json.dumps({
    "correctness_passed": True,
    "engagement_passed": True,
    "original_us": 12.0,
    "raised_us": 10.0,
    "candidate_us": 8.0,
}))
""",
    )
    captured: dict[str, Any] = {}

    result = await hotswap_ir_optimizer.run_optimization_attempt(
        workspace,
        raised_build_key=raised["build_key"],
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
        evaluator_argv=[str(evaluator)],
        model="claude-opus-5",
        attempt_name="smoke",
        max_turns=16,
        sdk_module=_fake_sdk(captured),
    )

    assert result["status"] == "passed"
    assert result["promotable"] is True
    assert (workspace / "candidate.ll").read_text() == _IR
    assert Path(result["candidate_ir_archive"]).read_text().endswith("; focused model edit\n")
    assert captured["options"]["tools"] == ["Read", "Edit"]
    assert captured["options"]["allowed_tools"] == ["Read", "Edit"]
    assert captured["options"]["setting_sources"] == []
    assert captured["options"]["max_turns"] == 16
    assert "Bash" in captured["options"]["disallowed_tools"]
    assert json.loads((workspace / "attempts" / "smoke" / "result.json").read_text())["promotable"] is True


@pytest.mark.asyncio
async def test_model_transport_failure_uses_optimizer_error(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, raised = _validated_workspace(tmp_path, tools)
    created = hotswap_ir_optimizer.create_attempt(
        workspace,
        raised_build_key=raised["build_key"],
        attempt_name="model-failure",
    )

    with pytest.raises(hotswap_ir_optimizer.HotSwapIROptimizerError, match="OAuth session expired"):
        await hotswap_ir_optimizer.edit_attempt_with_claude(
            created["attempt_path"],
            sdk_module=_failing_sdk(),
        )


@pytest.mark.asyncio
async def test_file_guard_denies_every_path_except_candidate(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.ll"
    candidate.write_text(_IR)
    guard = hotswap_ir_optimizer._file_guard(candidate)

    allowed = await guard(
        {"tool_name": "Edit", "tool_input": {"file_path": "candidate.ll"}},
        None,
        None,
    )
    denied_path = await guard(
        {"tool_name": "Read", "tool_input": {"file_path": str(tmp_path / "other.ll")}},
        None,
        None,
    )
    denied_tool = await guard(
        {"tool_name": "Bash", "tool_input": {"file_path": str(candidate)}},
        None,
        None,
    )

    assert allowed["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert denied_path["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert denied_tool["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_evaluator_rejects_a_wrong_candidate_even_if_it_is_faster(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, raised = _validated_workspace(tmp_path, tools)
    candidate = tmp_path / "candidate.ll"
    candidate.write_text(_IR + "\n; edit\n")
    build = hotswap_ir.rebuild_candidate(
        workspace,
        candidate_path=candidate,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )
    evaluator = _executable(
        tmp_path / "evaluate",
        """import json
print(json.dumps({
    "correctness_passed": False,
    "engagement_passed": True,
    "raised_us": 10.0,
    "candidate_us": 5.0,
}))
""",
    )

    result = hotswap_ir_optimizer.evaluate_attempt(
        workspace,
        raised_build_key=raised["build_key"],
        candidate_build_key=build["build_key"],
        evaluator_argv=[str(evaluator)],
    )

    assert result["status"] == "rejected"
    assert result["promotable"] is False
    assert result["faster_than_raised"] is True


def test_evaluator_requires_candidate_to_beat_the_original_binary(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, raised = _validated_workspace(tmp_path, tools)
    candidate = tmp_path / "candidate.ll"
    candidate.write_text(_IR + "\n; edit\n")
    build = hotswap_ir.rebuild_candidate(
        workspace,
        candidate_path=candidate,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )
    evaluator = _executable(
        tmp_path / "evaluate",
        """import json
print(json.dumps({
    "correctness_passed": True,
    "engagement_passed": True,
    "original_us": 8.0,
    "raised_us": 12.0,
    "candidate_us": 10.0,
}))
""",
    )

    result = hotswap_ir_optimizer.evaluate_attempt(
        workspace,
        raised_build_key=raised["build_key"],
        candidate_build_key=build["build_key"],
        evaluator_argv=[str(evaluator)],
    )

    assert result["faster_than_raised"] is True
    assert result["faster_than_original"] is False
    assert result["promotable"] is False


@pytest.mark.asyncio
async def test_prepare_validate_and_optimize_runs_the_complete_route(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    source = tmp_path / "input.co"
    source.write_bytes(b"\x7fELFbaseline")
    evaluator = _executable(
        tmp_path / "evaluate",
        """import json, sys
assert len(sys.argv) == 4
raised = sys.argv[2] == sys.argv[3]
print(json.dumps({
    "correctness_passed": True,
    "engagement_passed": True,
    "original_us": 12.0,
    "raised_us": 10.0,
    "candidate_us": 10.0 if raised else 8.0,
}))
""",
    )

    captured: dict[str, Any] = {}
    result = await hotswap_ir_optimizer.prepare_validate_and_optimize_binary(
        {
            "binary_artifact": str(source),
            "kernel_symbol": _KERNEL,
            "source_isa": "gfx950",
            "evaluator_argv": [str(evaluator)],
            "install_target": str(source),
            "gpu_pct": 12.5,
            "bound_type": "memory",
        },
        workspace=tmp_path / "workspace",
        tools=tools,
        model="claude-opus-5",
        attempt_name="integrated",
        sdk_module=_fake_sdk(captured),
    )

    assert result["status"] == "passed"
    assert result["promotable"] is True
    assert result["artifact_kind"] == "amdgpu_code_object"
    assert Path(result["candidate_artifact_path"]).is_file()
    assert result["raised_evaluation"]["correctness_passed"] is True
    assert result["attempt_count"] == 3
    assert "TraceLens context" in captured["prompt"]
    assert '"gpu_pct": 12.5' in captured["prompt"]
    assert "Previous attempt feedback" in captured["prompt"]
    assert '"raised_us": 10.0' in captured["prompt"]


@pytest.mark.asyncio
async def test_optimization_loop_feeds_back_results_and_keeps_best_seed(tmp_path: Path, monkeypatch) -> None:
    ir_paths = []
    calls: list[dict[str, Any]] = []
    outcomes = [
        (10.0, True),
        (11.0, False),
        (8.0, True),
    ]
    for index in range(3):
        path = tmp_path / f"candidate-{index + 1}.ll"
        path.write_text(f"; candidate {index + 1}\n", encoding="utf-8")
        ir_paths.append(path)

    async def run_attempt(*_args, **kwargs):
        iteration = len(calls)
        calls.append(kwargs)
        candidate_us, correct = outcomes[iteration]
        return {
            "status": "passed" if correct and candidate_us < 9.0 else "rejected",
            "candidate_artifact_path": str(tmp_path / f"candidate-{iteration + 1}.co"),
            "candidate_ir_archive": str(ir_paths[iteration]),
            "promotable": correct and candidate_us < 9.0,
            "evaluation": {
                "correctness_passed": correct,
                "engagement_passed": True,
                "faster_than_raised": candidate_us < 12.0,
                "faster_than_original": candidate_us < 9.0,
                "evaluator": {
                    "original_us": 9.0,
                    "raised_us": 12.0,
                    "candidate_us": candidate_us,
                    "vgpr_count": 48 + iteration,
                },
            },
        }

    monkeypatch.setattr(hotswap_ir_optimizer, "run_optimization_attempt", run_attempt)

    result = await hotswap_ir_optimizer.run_optimization_loop(
        tmp_path / "workspace",
        raised_build_key="a" * 64,
        opt_path="opt",
        llc_path="llc",
        linker_path="ld.lld",
        evaluator_argv=["evaluate"],
        max_attempts=3,
        trace_context={"gpu_pct": 12.5, "bound_type": "memory"},
    )

    assert result["attempt_count"] == 3
    assert result["best_candidate_us"] == 8.0
    assert result["candidate_ir_archive"] == str(ir_paths[2])
    assert calls[0]["seed_ir_path"] is None
    assert calls[1]["seed_ir_path"] == str(ir_paths[0])
    assert calls[2]["seed_ir_path"] == str(ir_paths[0])
    assert calls[1]["feedback"]["measurements"]["candidate_us"] == 10.0
    assert calls[1]["feedback"]["measurements"]["vgpr_count"] == 48
    assert calls[0]["trace_context"]["bound_type"] == "memory"


@pytest.mark.asyncio
async def test_optimization_loop_feeds_failure_to_next_attempt(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict[str, Any]] = []
    candidate_ir = tmp_path / "candidate.ll"
    candidate_ir.write_text("; candidate\n", encoding="utf-8")

    async def run_attempt(*_args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise hotswap_ir_optimizer.HotSwapIROptimizerError("candidate failed to compile")
        return {
            "status": "passed",
            "candidate_artifact_path": str(tmp_path / "candidate.co"),
            "candidate_ir_archive": str(candidate_ir),
            "promotable": True,
            "evaluation": {
                "correctness_passed": True,
                "engagement_passed": True,
                "faster_than_raised": True,
                "faster_than_original": True,
                "evaluator": {
                    "original_us": 10.0,
                    "raised_us": 11.0,
                    "candidate_us": 9.0,
                },
            },
        }

    monkeypatch.setattr(hotswap_ir_optimizer, "run_optimization_attempt", run_attempt)

    result = await hotswap_ir_optimizer.run_optimization_loop(
        tmp_path / "workspace",
        raised_build_key="a" * 64,
        opt_path="opt",
        llc_path="llc",
        linker_path="ld.lld",
        evaluator_argv=["evaluate"],
        max_attempts=2,
    )

    assert result["attempt_count"] == 2
    assert result["attempts"][0]["status"] == "failed"
    assert calls[1]["feedback"]["error_type"] == "HotSwapIROptimizerError"
    assert calls[1]["feedback"]["error"] == "candidate failed to compile"
    assert calls[1]["seed_ir_path"] is None
