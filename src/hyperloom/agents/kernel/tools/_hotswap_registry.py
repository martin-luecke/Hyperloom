# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Opt binary trace candidates into the HotSwap LLVM IR route."""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

REGISTRY_ENV = "HYPERLOOM_HOTSWAP_KERNEL_REGISTRY"
ROUTE = "hotswap_ir"
ARTIFACT_KIND = "amdgpu_code_object"
_BINARY_SUFFIXES = {".co", ".hsaco"}


class HotSwapRegistryError(ValueError):
    """The operator-supplied HotSwap registry is invalid or ambiguous."""


def is_hotswap_candidate(candidate: dict[str, Any] | None) -> bool:
    """Return whether a candidate carries a complete HotSwap route contract."""
    if not isinstance(candidate, dict) or candidate.get("optimization_route") != ROUTE:
        return False
    evaluator = candidate.get("evaluator_argv")
    return all(
        (
            str(candidate.get("binary_artifact") or "").strip(),
            str(candidate.get("kernel_symbol") or "").strip(),
            str(candidate.get("source_isa") or "").strip(),
            isinstance(evaluator, list),
            bool(evaluator),
            all(isinstance(item, str) and item for item in evaluator or []),
        )
    )


def candidate_target(candidate: dict[str, Any]) -> str:
    """Return the live code-object path used for deploy and attempt identity."""
    return str(candidate.get("install_target") or candidate.get("binary_artifact") or "").strip()


def _resolve_path(value: Any, *, root: Path, field: str) -> Path:
    raw = str(value or "").strip()
    if not raw:
        raise HotSwapRegistryError(f"HotSwap registry entry is missing {field}")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _resolve_evaluator_argv(value: Any, *, root: Path) -> list[str]:
    if not isinstance(value, list) or not value or any(not isinstance(item, str) or not item for item in value):
        raise HotSwapRegistryError("HotSwap registry evaluator_argv must be a non-empty string list")
    argv = list(value)
    executable = Path(argv[0]).expanduser()
    local_executable = (root / executable).resolve()
    if not executable.is_absolute() and executable.parent == Path(".") and local_executable.is_file():
        executable = local_executable
    if executable.is_absolute() or executable.parent != Path("."):
        if not executable.is_absolute():
            executable = root / executable
        executable = executable.resolve()
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise HotSwapRegistryError(f"HotSwap evaluator is not executable: {executable}")
        argv[0] = str(executable)
    elif shutil.which(argv[0]) is None:
        raise HotSwapRegistryError(f"HotSwap evaluator is not on PATH: {argv[0]}")
    return argv


def _validate_entry(raw: Any, *, root: Path, index: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise HotSwapRegistryError(f"HotSwap registry entry {index} must be an object")
    trace_name = str(raw.get("trace_name") or "").strip()
    device_name = str(raw.get("device_kernel_name") or "").strip()
    if not trace_name and not device_name:
        raise HotSwapRegistryError(f"HotSwap registry entry {index} needs trace_name or device_kernel_name")
    artifact = _resolve_path(raw.get("binary_artifact"), root=root, field="binary_artifact")
    if not artifact.is_file() or artifact.suffix.lower() not in _BINARY_SUFFIXES:
        raise HotSwapRegistryError(f"HotSwap code object is missing or unsupported: {artifact}")
    install_target = _resolve_path(raw.get("install_target") or artifact, root=root, field="install_target")
    if not install_target.is_file() or install_target.suffix.lower() not in _BINARY_SUFFIXES:
        raise HotSwapRegistryError(f"HotSwap install target is missing or unsupported: {install_target}")
    kernel_symbol = str(raw.get("kernel_symbol") or "").strip()
    if not kernel_symbol:
        raise HotSwapRegistryError(f"HotSwap registry entry {index} is missing kernel_symbol")
    source_isa = str(raw.get("source_isa") or "").strip().lower()
    if re.fullmatch(r"gfx[0-9a-z]+", source_isa) is None:
        raise HotSwapRegistryError(f"HotSwap registry entry {index} has invalid source_isa: {source_isa!r}")
    return {
        "trace_name": trace_name,
        "device_kernel_name": device_name,
        "binary_artifact": str(artifact),
        "kernel_symbol": kernel_symbol,
        "source_isa": source_isa,
        "evaluator_argv": _resolve_evaluator_argv(raw.get("evaluator_argv"), root=root),
        "install_target": str(install_target),
    }


def load_registry(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load and validate the optional operator-supplied registry."""
    raw_path = str(path or os.environ.get(REGISTRY_ENV) or "").strip()
    if not raw_path:
        return []
    registry_path = Path(raw_path).expanduser().resolve()
    try:
        payload = json.loads(registry_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HotSwapRegistryError(f"HotSwap registry not found: {registry_path}") from exc
    except json.JSONDecodeError as exc:
        raise HotSwapRegistryError(f"HotSwap registry is invalid JSON: {registry_path}") from exc
    entries = payload.get("kernels") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        raise HotSwapRegistryError("HotSwap registry must be a list or an object with a kernels list")
    return [_validate_entry(entry, root=registry_path.parent, index=index) for index, entry in enumerate(entries)]


def _matches(candidate: dict[str, Any], entry: dict[str, Any]) -> bool:
    trace_name = str(entry.get("trace_name") or "")
    device_name = str(entry.get("device_kernel_name") or "")
    return bool(
        (trace_name and str(candidate.get("name") or "") == trace_name)
        or (device_name and str(candidate.get("device_kernel_name") or "") == device_name)
    )


def enrich_candidates(
    candidates: list[dict[str, Any]],
    *,
    registry_path: str | Path | None = None,
) -> int:
    """Attach an explicit HotSwap contract to exact registry matches."""
    registry = load_registry(registry_path)
    enriched = 0
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        matches = [entry for entry in registry if _matches(candidate, entry)]
        if len(matches) > 1:
            raise HotSwapRegistryError(
                f"multiple HotSwap registry entries match trace candidate {candidate.get('name')!r}"
            )
        if not matches:
            continue
        entry = matches[0]
        candidate.update(
            {
                "optimization_route": ROUTE,
                "binary_artifact": entry["binary_artifact"],
                "kernel_symbol": entry["kernel_symbol"],
                "source_isa": entry["source_isa"],
                "evaluator_argv": list(entry["evaluator_argv"]),
                "install_target": entry["install_target"],
                "artifact_kind": ARTIFACT_KIND,
                "recommended_backends": [ROUTE],
                "skip_reason": "",
                "optimization_notes": "registered AMDGPU code object; optimize through HotSwap-raised LLVM IR",
            }
        )
        enriched += 1
    return enriched
