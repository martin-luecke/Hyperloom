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
    identity = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )
    hotswap_ir.record_identity_validation(
        workspace,
        build_key=identity["build_key"],
        passed=True,
        evidence={"validator": "unit-test"},
    )
    return workspace, identity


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


@pytest.mark.asyncio
async def test_run_attempt_isolates_model_edit_and_gates_promotion(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, identity = _validated_workspace(tmp_path, tools)
    evaluator = _executable(
        tmp_path / "evaluate",
        """import json, sys
assert len(sys.argv) == 4
print(json.dumps({
    "correctness_passed": True,
    "engagement_passed": True,
    "original_us": 12.0,
    "identity_us": 10.0,
    "candidate_us": 8.0,
}))
""",
    )
    captured: dict[str, Any] = {}

    result = await hotswap_ir_optimizer.run_optimization_attempt(
        workspace,
        identity_build_key=identity["build_key"],
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
        evaluator_argv=[str(evaluator)],
        model="claude-opus-5",
        attempt_name="smoke",
        sdk_module=_fake_sdk(captured),
    )

    assert result["status"] == "passed"
    assert result["promotable"] is True
    assert (workspace / "candidate.ll").read_text() == _IR
    assert Path(result["candidate_ir_archive"]).read_text().endswith("; focused model edit\n")
    assert captured["options"]["tools"] == ["Read", "Edit"]
    assert captured["options"]["allowed_tools"] == ["Read", "Edit"]
    assert captured["options"]["setting_sources"] == []
    assert "Bash" in captured["options"]["disallowed_tools"]
    assert json.loads((workspace / "attempts" / "smoke" / "result.json").read_text())["promotable"] is True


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
    workspace, identity = _validated_workspace(tmp_path, tools)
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
    "identity_us": 10.0,
    "candidate_us": 5.0,
}))
""",
    )

    result = hotswap_ir_optimizer.evaluate_attempt(
        workspace,
        identity_build_key=identity["build_key"],
        candidate_build_key=build["build_key"],
        evaluator_argv=[str(evaluator)],
    )

    assert result["status"] == "rejected"
    assert result["promotable"] is False
    assert result["faster_than_identity"] is True


def test_evaluator_requires_candidate_to_beat_the_original_binary(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, identity = _validated_workspace(tmp_path, tools)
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
    "identity_us": 12.0,
    "candidate_us": 10.0,
}))
""",
    )

    result = hotswap_ir_optimizer.evaluate_attempt(
        workspace,
        identity_build_key=identity["build_key"],
        candidate_build_key=build["build_key"],
        evaluator_argv=[str(evaluator)],
    )

    assert result["faster_than_identity"] is True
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
identity = sys.argv[2] == sys.argv[3]
print(json.dumps({
    "correctness_passed": True,
    "engagement_passed": True,
    "original_us": 12.0,
    "identity_us": 10.0,
    "candidate_us": 10.0 if identity else 8.0,
}))
""",
    )

    result = await hotswap_ir_optimizer.prepare_validate_and_optimize_binary(
        {
            "binary_artifact": str(source),
            "kernel_symbol": _KERNEL,
            "source_isa": "gfx950",
            "evaluator_argv": [str(evaluator)],
            "install_target": str(source),
        },
        workspace=tmp_path / "workspace",
        tools=tools,
        model="claude-opus-5",
        attempt_name="integrated",
        sdk_module=_fake_sdk({}),
    )

    assert result["status"] == "passed"
    assert result["promotable"] is True
    assert result["artifact_kind"] == "amdgpu_code_object"
    assert Path(result["candidate_artifact_path"]).is_file()
    assert result["identity_evaluation"]["correctness_passed"] is True
