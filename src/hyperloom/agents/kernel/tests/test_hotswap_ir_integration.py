# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the Hyperloom-facing HotSwap IR route."""

from __future__ import annotations

import argparse
import json
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

from hyperloom.agents.kernel.tools import _hotswap_registry as registry
from hyperloom.agents.kernel.tools import apply_kernel_patch
from hyperloom.agents.kernel.tools import kernel_optimization
from hyperloom.orchestrator.kernel import request_handlers


def _executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _candidate(tmp_path: Path) -> dict:
    artifact = tmp_path / "original.co"
    artifact.write_bytes(b"\x7fELForiginal")
    evaluator = _executable(tmp_path / "evaluate")
    return {
        "kernel_id": "k001",
        "name": "trace_kernel",
        "reusable_native_kernel": False,
        "optimization_route": "hotswap_ir",
        "binary_artifact": str(artifact),
        "kernel_symbol": "device_kernel",
        "source_isa": "gfx950",
        "evaluator_argv": [str(evaluator)],
        "install_target": str(artifact),
        "artifact_kind": "amdgpu_code_object",
        "gpu_pct": 12.0,
        "shapes": [[1024]],
        "shape_provenance": "tracelens",
    }


def test_registry_enriches_only_an_exact_trace_match(tmp_path: Path) -> None:
    artifact = tmp_path / "kernel.co"
    artifact.write_bytes(b"\x7fELForiginal")
    evaluator = _executable(tmp_path / "evaluate")
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "kernels": [
                    {
                        "trace_name": "trace_kernel",
                        "binary_artifact": "kernel.co",
                        "kernel_symbol": "device_kernel",
                        "source_isa": "gfx950",
                        "evaluator_argv": ["evaluate"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    candidates = [
        {"name": "trace_kernel", "reusable_native_kernel": False},
        {"name": "other_kernel", "reusable_native_kernel": False},
    ]

    assert registry.enrich_candidates(candidates, registry_path=registry_path) == 1
    assert registry.is_hotswap_candidate(candidates[0])
    assert candidates[0]["binary_artifact"] == str(artifact)
    assert candidates[0]["install_target"] == str(artifact)
    assert candidates[1].get("optimization_route") is None


def test_kernel_optimization_verification_emits_binary_bundle(tmp_path: Path) -> None:
    candidate_artifact = tmp_path / "candidate.co"
    candidate_artifact.write_bytes(b"\x7fELFcandidate")
    install_target = tmp_path / "live.co"
    install_target.write_bytes(b"\x7fELForiginal")
    attempt = {
        "attempt_id": "hotswap_ir-test",
        "backend": "hotswap_ir",
        "status": "completed",
        "promotable": True,
        "correctness_passed": True,
        "micro_speedup": 1.2,
        "candidate_artifact_path": str(candidate_artifact),
        "artifact_kind": "amdgpu_code_object",
        "artifact_bundle": {
            "type": "binary_artifact",
            "artifact_kind": "amdgpu_code_object",
            "artifact_path": str(candidate_artifact),
            "install_target": str(install_target),
        },
        "backend_paths": {},
    }
    args = argparse.Namespace(
        source_file="",
        kernel_repo="",
        repo="",
        correctness_passed=None,
        accuracy_passed=None,
        micro_speedup=None,
        e2e_gain_pct=None,
        dry_run=False,
    )

    verification = kernel_optimization.build_verification(args, [attempt], True)

    assert verification["correctness_passed"] is True
    assert verification["micro_speedup"] == 1.2
    assert verification["best_artifact_path"] == str(candidate_artifact)
    assert verification["best_artifact_bundle"]["install_target"] == str(install_target)
    assert verification["artifact_kind"] == "amdgpu_code_object"
    assert verification["integration_validation_status"] == "pending"
    assert kernel_optimization.make_proposal(verification)["decision"] == "KEEP"


def test_binary_apply_and_revert_are_byte_exact(tmp_path: Path) -> None:
    target = tmp_path / "live.co"
    target.write_bytes(b"\x7fELForiginal")
    candidate = tmp_path / "candidate.co"
    candidate.write_bytes(b"\x7fELFoptimized")

    applied = apply_kernel_patch.apply_binary_artifact(
        artifact_path=candidate,
        target_file=target,
        backup_root=tmp_path / "backups",
        kernel_id="k001",
    )
    assert applied["status"] == "ok"
    assert target.read_bytes() == b"\x7fELFoptimized"

    reverted = apply_kernel_patch.revert_kernel_patch(applied["manifest_path"])
    assert reverted["status"] == "ok"
    assert target.read_bytes() == b"\x7fELForiginal"


def test_request_routing_accepts_binary_without_weakening_source_gate(tmp_path: Path) -> None:
    candidate = _candidate(tmp_path)
    payload = {"kernel_id": "k001", "candidate": candidate}

    assert request_handlers._validate_reusable_native_kernel(payload) is None
    assert payload["optimization_route"] == "hotswap_ir"
    assert request_handlers._backend_order_for_candidate({}, candidate) == ["hotswap_ir"]

    source_rejection = request_handlers._validate_reusable_native_kernel(
        {
            "kernel_id": "k002",
            "candidate": {
                "kernel_id": "k002",
                "name": "opaque",
                "reusable_native_kernel": False,
            },
        }
    )
    assert source_rejection is not None
    assert source_rejection["error_class"] == "non_reusable_kernel"


def test_batch_selection_includes_registered_binary_candidate(tmp_path: Path) -> None:
    candidate = _candidate(tmp_path)
    candidates_path = tmp_path / "kernel_candidates.json"
    candidates_path.write_text(json.dumps({"hot_kernels": [candidate]}), encoding="utf-8")

    selected = request_handlers._batch_kernel_candidates(
        {
            "candidates_path": str(candidates_path),
            "optimization_route": "hotswap_ir",
        }
    )

    assert [item["kernel_id"] for item in selected] == ["k001"]


def test_candidate_artifact_enrichment_moves_binary_into_routable_set(tmp_path: Path, monkeypatch) -> None:
    candidate = _candidate(tmp_path)
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "kernels": [
                    {
                        "trace_name": candidate["name"],
                        "binary_artifact": candidate["binary_artifact"],
                        "kernel_symbol": candidate["kernel_symbol"],
                        "source_isa": candidate["source_isa"],
                        "evaluator_argv": candidate["evaluator_argv"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    artifact_path = tmp_path / "kernel_candidates.json"
    artifact_path.write_text(
        json.dumps(
            {
                "hot_kernels": [
                    {
                        "kernel_id": "k001",
                        "name": candidate["name"],
                        "reusable_native_kernel": False,
                        "skip_reason": "source file not resolved",
                    }
                ],
                "routable_kernels": [],
                "skipped_kernels": [],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(registry.REGISTRY_ENV, str(registry_path))

    request_handlers._enrich_candidates_artifact(str(artifact_path), {})

    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert [item["kernel_id"] for item in payload["routable_kernels"]] == ["k001"]
    assert payload["skipped_kernels"] == []


def test_integrate_bundle_resolves_binary_artifact_and_target(tmp_path: Path) -> None:
    artifact = tmp_path / "candidate.co"
    target = tmp_path / "live.co"
    resolved: dict = {}

    request_handlers._fill_integrate_snapshot_from_bundle(
        resolved,
        {
            "type": "binary_artifact",
            "artifact_path": str(artifact),
            "install_target": str(target),
        },
    )

    assert resolved == {
        "patch_path": str(artifact),
        "target_file": str(target),
        "artifact_kind": "amdgpu_code_object",
    }


def test_hotswap_attempt_normalizes_backend_result(tmp_path: Path, monkeypatch) -> None:
    candidate = _candidate(tmp_path)
    built = tmp_path / "built.co"
    built.write_bytes(b"\x7fELFoptimized")
    candidate_ir = tmp_path / "candidate.ll"
    candidate_ir.write_text("define amdgpu_kernel void @device_kernel() { ret void }\n")

    captured = {}

    async def run(*_args, **kwargs):
        captured.update(kwargs)
        workspace = Path(kwargs["workspace"])
        attempt = workspace / "attempts" / "opus-edit"
        attempt.mkdir(parents=True)
        (attempt / "result.json").write_text("{}\n", encoding="utf-8")
        return {
            "promotable": True,
            "candidate_artifact_path": str(built),
            "candidate_ir_archive": str(candidate_ir),
            "workspace": str(workspace),
            "attempt_path": str(attempt),
            "raised_artifact_path": str(tmp_path / "raised.co"),
            "evaluation": {
                "correctness_passed": True,
                "engagement_passed": True,
                "evaluator": {"original_us": 12.0, "raised_us": 11.0, "candidate_us": 10.0},
            },
        }

    monkeypatch.setattr(
        kernel_optimization,
        "_import_backend",
        lambda _name: SimpleNamespace(prepare_validate_and_optimize_binary=run),
    )
    monkeypatch.setenv("HYPERLOOM_HOTSWAP_RAISER", "/tmp/raise_cli")
    monkeypatch.setenv("HYPERLOOM_HOTSWAP_MAX_TURNS", "16")
    args = argparse.Namespace(dry_run=False, budget_minutes=1)
    result = kernel_optimization._run_hotswap_ir_attempt(
        args=args,
        candidate=candidate,
        run_dir=tmp_path / "run",
        log_path=tmp_path / "run.log",
    )

    assert result["status"] == "completed"
    assert result["promotable"] is True
    assert result["micro_speedup"] == 1.2
    assert result["artifact_bundle"]["install_target"] == candidate["install_target"]
    assert captured["max_turns"] == 16


def test_kernel_optimization_cli_routes_binary_without_source(tmp_path: Path, monkeypatch, capsys) -> None:
    candidate = _candidate(tmp_path)
    candidate_artifact = tmp_path / "candidate.co"
    candidate_artifact.write_bytes(b"\x7fELFoptimized")
    candidates_path = tmp_path / "kernel_candidates.json"
    candidates_path.write_text(json.dumps({"hot_kernels": [candidate]}), encoding="utf-8")

    def run_attempt(*, args, candidate, run_dir, log_path):
        del args, run_dir, log_path
        return {
            "attempt_id": "hotswap_ir-test",
            "backend": "hotswap_ir",
            "status": "completed",
            "returncode": 0,
            "promotable": True,
            "correctness_passed": True,
            "engagement_passed": True,
            "micro_speedup": 1.2,
            "candidate_artifact_path": str(candidate_artifact),
            "artifact_kind": "amdgpu_code_object",
            "artifact_bundle": {
                "type": "binary_artifact",
                "artifact_kind": "amdgpu_code_object",
                "artifact_path": str(candidate_artifact),
                "install_target": candidate["install_target"],
            },
            "backend_paths": {},
        }

    monkeypatch.setattr(kernel_optimization, "_run_hotswap_ir_attempt", run_attempt)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "kernel_optimization.py",
            "--kernel-id",
            "k001",
            "--session-id",
            "test-session",
            "--workspace-path",
            str(tmp_path / "workspace"),
            "--candidates-path",
            str(candidates_path),
        ],
    )

    assert kernel_optimization.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selected_backends"] == ["hotswap_ir"]
    assert result["source_file"] == ""
    assert result["proposal"]["decision"] == "KEEP"
    assert result["artifact_kind"] == "amdgpu_code_object"
