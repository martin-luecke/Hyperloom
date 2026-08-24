# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the direct HotSwap LLVM IR backend."""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

import pytest

_BACKENDS_DIR = Path(__file__).resolve().parent.parent / "tools" / "backends"
sys.path.insert(0, str(_BACKENDS_DIR))
import hotswap_ir  # noqa: E402

_KERNEL = "_Z14example_kernelv"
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


def _tools(tmp_path: Path, *, linker_major: int = 23) -> dict[str, Path]:
    raiser = _executable(
        tmp_path / "raise_cli",
        f"""import sys
if "--version" in sys.argv:
    print("HotSwap test raiser")
else:
    print({_IR!r}, end="")
""",
    )
    llvm_as = _executable(
        tmp_path / "llvm-as",
        """import pathlib, shutil, sys
if "--version" in sys.argv:
    print("LLVM version 23.0.0")
else:
    shutil.copyfile(sys.argv[1], sys.argv[sys.argv.index("-o") + 1])
""",
    )
    llc = _executable(
        tmp_path / "llc",
        """import pathlib, sys
if "--version" in sys.argv:
    print("LLVM version 23.0.0")
else:
    pathlib.Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(b"object")
""",
    )
    opt = _executable(
        tmp_path / "opt",
        """import shutil, sys
if "--version" in sys.argv:
    print("LLVM version 23.0.0")
else:
    inputs = [item for item in sys.argv[1:] if not item.startswith("-")]
    shutil.copyfile(inputs[0], sys.argv[sys.argv.index("-o") + 1])
""",
    )
    linker = _executable(
        tmp_path / "ld.lld",
        f"""import pathlib, sys
if "--version" in sys.argv:
    print("LLD {linker_major}.0.0")
else:
    pathlib.Path(sys.argv[sys.argv.index("-o") + 1]).write_bytes(b"\\x7fELF" + {_KERNEL.encode()!r})
""",
    )
    return {"raiser": raiser, "llvm_as": llvm_as, "opt": opt, "llc": llc, "linker": linker}


def _prepare(tmp_path: Path, tools: dict[str, Path]) -> tuple[Path, dict]:
    code_object = tmp_path / "input.co"
    code_object.write_bytes(b"\x7fELFbaseline")
    workspace = tmp_path / "workspace"
    manifest = hotswap_ir.prepare_workspace(
        code_object,
        workspace=workspace,
        kernel=_KERNEL,
        source_isa="gfx950",
        raiser_path=tools["raiser"],
        llvm_as_path=tools["llvm_as"],
    )
    return workspace, manifest


def test_executable_resolution_preserves_driver_symlink_name(tmp_path: Path) -> None:
    driver = _executable(tmp_path / "lld", "import sys\nprint(sys.argv[0])\n")
    linker = tmp_path / "ld.lld"
    linker.symlink_to(driver.name)

    resolved = hotswap_ir._resolve_executable(linker, "ld.lld")

    assert resolved == linker.absolute()
    assert resolved.is_symlink()


def test_prepare_creates_separate_baseline_and_editable_ir(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, manifest = _prepare(tmp_path, tools)

    assert manifest["status"] == "prepared"
    assert manifest["optimization_route"] == "hotswap_ir"
    assert (workspace / "baseline.ll").read_text() == _IR
    assert (workspace / "candidate.ll").read_text() == _IR
    assert (workspace / "baseline.ll").stat().st_mode & 0o222 == 0
    assert manifest["abi"]["arguments"] == ["ptr addrspace(4) byref([32 x i8]) align 16"]
    assert json.loads((workspace / "manifest.json").read_text())["kernel"] == _KERNEL


def test_rebuild_emits_a_content_addressed_binary_result(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, _ = _prepare(tmp_path, tools)

    result = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )
    cached = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )

    assert result["status"] == "rebuilt"
    assert result["artifact_kind"] == "amdgpu_code_object"
    assert result["is_identity_build"] is True
    assert result["identity_validation_status"] == "not_run"
    assert result["optimization_eligible"] is False
    assert Path(result["artifact_path"]).read_bytes().startswith(b"\x7fELF")
    assert Path(result["candidate_ir_archive"]).read_text() == _IR
    assert result["build_key"] in result["artifact_path"]
    assert cached["cached"] is True


def test_rebuild_accepts_and_archives_an_isolated_candidate(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, _ = _prepare(tmp_path, tools)
    candidate = tmp_path / "attempt" / "candidate.ll"
    candidate.parent.mkdir()
    candidate.write_text(_IR + "\n; isolated edit\n")

    result = hotswap_ir.rebuild_candidate(
        workspace,
        candidate_path=candidate,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )

    assert result["is_identity_build"] is False
    assert Path(result["candidate_ir_archive"]).read_text().endswith("; isolated edit\n")
    assert (workspace / "candidate.ll").read_text() == _IR


def test_rebuild_rejects_an_abi_change_before_compilation(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, _ = _prepare(tmp_path, tools)
    candidate = workspace / "candidate.ll"
    candidate.write_text(candidate.read_text().replace("[32 x i8]", "[24 x i8]"))

    with pytest.raises(hotswap_ir.HotSwapIRError, match="arguments"):
        hotswap_ir.rebuild_candidate(
            workspace,
            opt_path=tools["opt"],
            llc_path=tools["llc"],
            linker_path=tools["linker"],
        )


def test_rebuild_rejects_mixed_llvm_major_versions(tmp_path: Path) -> None:
    tools = _tools(tmp_path, linker_major=22)
    workspace, _ = _prepare(tmp_path, tools)

    with pytest.raises(hotswap_ir.HotSwapIRError, match="major versions"):
        hotswap_ir.rebuild_candidate(
            workspace,
            opt_path=tools["opt"],
            llc_path=tools["llc"],
            linker_path=tools["linker"],
        )


def test_prepare_refuses_to_replace_an_existing_workspace(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, _ = _prepare(tmp_path, tools)

    with pytest.raises(hotswap_ir.HotSwapIRError, match="already exists"):
        hotswap_ir.prepare_workspace(
            workspace / "baseline.co",
            workspace=workspace,
            kernel=_KERNEL,
            source_isa="gfx950",
            raiser_path=tools["raiser"],
            llvm_as_path=tools["llvm_as"],
        )


def test_identity_validation_unlocks_the_optimization_handoff(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, _ = _prepare(tmp_path, tools)
    build = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )

    with pytest.raises(hotswap_ir.HotSwapIRIneligibleError, match="has not been recorded"):
        hotswap_ir.optimization_handoff(workspace, identity_build_key=build["build_key"])

    validation = hotswap_ir.record_identity_validation(
        workspace,
        build_key=build["build_key"],
        passed=True,
        evidence={"validator": "unit-test", "max_error": 0.0},
    )
    handoff = hotswap_ir.optimization_handoff(workspace, identity_build_key=build["build_key"])
    cached = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )
    stored_build = json.loads((workspace / "builds" / build["build_key"] / "build.json").read_text())

    assert validation["status"] == "identity_validated"
    assert handoff["status"] == "identity_validated"
    assert handoff["optimization_eligible"] is True
    assert handoff["editable_ir_path"] == str(workspace / "candidate.ll")
    assert cached["identity_validation_status"] == "identity_validated"
    assert cached["optimization_eligible"] is True
    assert "optimization_eligible" not in stored_build


def test_failed_identity_validation_is_a_typed_refusal(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, _ = _prepare(tmp_path, tools)
    build = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )
    hotswap_ir.record_identity_validation(
        workspace,
        build_key=build["build_key"],
        passed=False,
        evidence={"validator": "unit-test", "reason": "numerical mismatch"},
    )

    with pytest.raises(hotswap_ir.HotSwapIRIneligibleError, match="failed identity validation"):
        hotswap_ir.optimization_handoff(workspace, identity_build_key=build["build_key"])


def test_edited_ir_cannot_be_recorded_as_an_identity_build(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, _ = _prepare(tmp_path, tools)
    candidate = workspace / "candidate.ll"
    candidate.write_text(candidate.read_text() + "\n; model edit\n")
    build = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
    )

    assert build["is_identity_build"] is False
    with pytest.raises(hotswap_ir.HotSwapIRError, match="unchanged baseline IR"):
        hotswap_ir.record_identity_validation(
            workspace,
            build_key=build["build_key"],
            passed=True,
            evidence={"validator": "unit-test"},
        )


def test_identity_validation_is_scoped_to_the_exact_build_pipeline(tmp_path: Path) -> None:
    tools = _tools(tmp_path)
    workspace, _ = _prepare(tmp_path, tools)
    identity = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
        opt_level=3,
    )
    hotswap_ir.record_identity_validation(
        workspace,
        build_key=identity["build_key"],
        passed=True,
        evidence={"validator": "unit-test"},
    )
    candidate = workspace / "candidate.ll"
    candidate.write_text(candidate.read_text() + "\n; model edit\n")

    same_pipeline = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
        opt_level=3,
    )
    different_pipeline = hotswap_ir.rebuild_candidate(
        workspace,
        opt_path=tools["opt"],
        llc_path=tools["llc"],
        linker_path=tools["linker"],
        opt_level=2,
    )

    assert same_pipeline["optimization_eligible"] is True
    assert different_pipeline["optimization_eligible"] is False
