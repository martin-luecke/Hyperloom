# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Prepare and rebuild LLVM IR raised from an AMDGPU code object."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess  # nosec B404
import tempfile
from pathlib import Path
from typing import Any

_SCHEMA_VERSION = 1
_DEFAULT_TIMEOUT_SECONDS = 300
_DIAGNOSTIC_LIMIT = 8000


class HotSwapIRError(RuntimeError):
    """The HotSwap IR workspace or build contract was violated."""


class HotSwapIRIneligibleError(HotSwapIRError):
    """The raised IR is not eligible for model-driven optimization."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _resolve_executable(value: str | Path, label: str) -> Path:
    raw = str(value).strip()
    candidate = Path(raw).expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return Path(os.path.abspath(candidate))
    resolved = shutil.which(raw) if raw else None
    if resolved:
        return Path(os.path.abspath(resolved))
    raise FileNotFoundError(f"{label} is not executable: {value}")


def _tool_environment(tool: Path) -> dict[str, str]:
    env = dict(os.environ)
    library_dirs: list[Path] = []
    configured = os.environ.get("HYPERLOOM_HOTSWAP_LIBRARY_PATH", "").strip()
    if configured:
        library_dirs.extend(Path(item).expanduser() for item in configured.split(os.pathsep) if item)
    library_dirs.append(tool.parent.parent / "lib")
    if len(tool.parents) > 3:
        library_dirs.append(tool.parents[3] / "lib")
    existing = [str(path.resolve()) for path in library_dirs if path.is_dir()]
    if existing:
        current = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = os.pathsep.join([*existing, *([current] if current else [])])
    return env


def _run(
    command: list[str],
    *,
    timeout_seconds: int,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        completed = subprocess.run(  # nosec B603
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise HotSwapIRError(f"command timed out after {timeout_seconds}s: {command[0]}") from exc
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "no diagnostic output").strip()
        raise HotSwapIRError(f"command failed ({completed.returncode}): {command[0]}: {detail[-_DIAGNOSTIC_LIMIT:]}")
    return completed


def _tool_identity(path: Path, *, timeout_seconds: int) -> dict[str, Any]:
    completed = subprocess.run(  # nosec B603
        [str(path), "--version"],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    version = next((line.strip() for line in (completed.stdout or completed.stderr).splitlines() if line.strip()), "")
    return {
        "path": str(path),
        "version": version,
    }


def _llvm_major(identity: dict[str, Any]) -> int | None:
    version = str(identity.get("version") or "")
    match = re.search(r"(?:LLVM version|LLD)\s+(\d+)", version)
    if match is None:
        match = re.search(r"\b(\d+)\.\d+(?:\.\d+)?\b", version)
    return int(match.group(1)) if match else None


def _split_arguments(arguments: str) -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    for index, character in enumerate(arguments):
        if character in "([{<":
            depth += 1
        elif character in ")]}>" and depth:
            depth -= 1
        elif character == "," and depth == 0:
            parts.append(arguments[start:index])
            start = index + 1
    tail = arguments[start:]
    if tail.strip():
        parts.append(tail)
    return parts


def _normalize_argument(argument: str) -> str:
    without_name = re.sub(r"\s+%[-A-Za-z$._0-9]+\s*$", "", argument.strip())
    return re.sub(r"\s+", " ", without_name)


def _attribute_group(ir: str, reference: str) -> list[str]:
    if not reference:
        return []
    match = re.search(rf"(?m)^attributes\s+{re.escape(reference)}\s*=\s*\{{([^}}]*)\}}\s*$", ir)
    if match is None:
        raise HotSwapIRError(f"kernel references missing attribute group {reference}")
    return sorted(re.findall(r'"amdgpu-[^"]+"(?:="[^"]*")?|"uniform-work-group-size"(?:="[^"]*")?', match.group(1)))


def _module_value(ir: str, name: str) -> str:
    match = re.search(rf'(?m)^{re.escape(name)}\s*=\s*"([^"]+)"\s*$', ir)
    if match is None:
        raise HotSwapIRError(f"LLVM IR is missing {name}")
    return match.group(1)


def _kernel_headers(ir: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in re.finditer(r"(?ms)^define\s+([^\{]+?)\{", ir)
        if re.search(r"\bamdgpu_kernel\b", match.group(1))
    ]


def _kernel_abi(ir: str, kernel: str) -> dict[str, Any]:
    headers = _kernel_headers(ir)
    if len(headers) != 1:
        raise HotSwapIRError(f"expected one amdgpu_kernel definition, found {len(headers)}")
    header = headers[0]
    name_match = re.search(r'@(?:"(?P<quoted>[^"]+)"|(?P<plain>[-A-Za-z$._0-9]+))\s*\(', header)
    if name_match is None:
        raise HotSwapIRError("could not parse the amdgpu_kernel symbol")
    symbol = name_match.group("quoted") or name_match.group("plain") or ""
    if symbol != kernel:
        raise HotSwapIRError(f"raised kernel symbol {symbol!r} does not match {kernel!r}")
    closing = header.rfind(")")
    if closing < name_match.end():
        raise HotSwapIRError("could not parse the amdgpu_kernel arguments")
    prefix = re.sub(r"\s+", " ", header[: name_match.start()].strip())
    arguments = header[name_match.end() : closing]
    suffix = header[closing + 1 :].strip()
    attribute_match = re.search(r"#\d+", suffix)
    attribute_reference = attribute_match.group(0) if attribute_match else ""
    suffix = re.sub(r"#\d+", "", suffix)
    return {
        "target_triple": _module_value(ir, "target triple"),
        "target_datalayout": _module_value(ir, "target datalayout"),
        "symbol": symbol,
        "function_prefix": prefix,
        "arguments": [_normalize_argument(item) for item in _split_arguments(arguments)],
        "function_suffix": re.sub(r"\s+", " ", suffix).strip(),
        "target_attributes": _attribute_group(ir, attribute_reference),
    }


def _validate_candidate(baseline_ir: str, candidate_ir: str, kernel: str) -> dict[str, Any]:
    baseline = _kernel_abi(baseline_ir, kernel)
    candidate = _kernel_abi(candidate_ir, kernel)
    changed = [name for name in baseline if candidate.get(name) != baseline[name]]
    if changed:
        raise HotSwapIRError(f"candidate changed ABI-critical fields: {', '.join(changed)}")
    return candidate


def _publish(temporary: Path, destination: Path) -> None:
    try:
        temporary.replace(destination)
    except FileExistsError:
        shutil.rmtree(temporary)
        raise HotSwapIRError(f"destination already exists: {destination}") from None


def prepare_workspace(
    input_path: str | Path,
    *,
    workspace: str | Path,
    kernel: str,
    source_isa: str,
    raiser_path: str | Path,
    llvm_as_path: str | Path,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Raise one code object into an isolated, editable workspace."""
    source = Path(input_path).expanduser().resolve()
    destination = Path(workspace).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"code object not found: {source}")
    if destination.exists():
        raise HotSwapIRError(f"workspace already exists: {destination}")
    if not kernel.strip():
        raise ValueError("kernel symbol is required")
    isa = source_isa.strip().lower()
    if not re.fullmatch(r"gfx[0-9a-z]+", isa):
        raise ValueError(f"invalid AMDGPU ISA: {source_isa}")

    raiser = _resolve_executable(raiser_path, "HotSwap raiser")
    llvm_as = _resolve_executable(llvm_as_path, "llvm-as")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent))
    try:
        baseline_object = temporary / "baseline.co"
        shutil.copyfile(source, baseline_object)
        command = [
            str(raiser),
            str(baseline_object),
            f"--emit-ir={kernel}",
            f"--isa={isa}",
            f"--target-isa={isa}",
        ]
        raised = _run(command, timeout_seconds=timeout_seconds, env=_tool_environment(raiser))
        baseline_ir = raised.stdout
        abi = _kernel_abi(baseline_ir, kernel)
        baseline_path = temporary / "baseline.ll"
        candidate_path = temporary / "candidate.ll"
        baseline_path.write_text(baseline_ir, encoding="utf-8")
        candidate_path.write_text(baseline_ir, encoding="utf-8")
        verification_bc = temporary / ".baseline.bc"
        _run(
            [str(llvm_as), str(baseline_path), "-o", str(verification_bc)],
            timeout_seconds=timeout_seconds,
            env=_tool_environment(llvm_as),
        )
        verification_bc.unlink()
        manifest = {
            "schema_version": _SCHEMA_VERSION,
            "status": "prepared",
            "optimization_route": "hotswap_ir",
            "kernel": kernel,
            "source_isa": isa,
            "input": {
                "path": str(source),
                "sha256": _sha256(source),
                "size_bytes": source.stat().st_size,
            },
            "abi": abi,
            "artifacts": {
                "baseline_code_object": "baseline.co",
                "baseline_ir": "baseline.ll",
                "editable_ir": "candidate.ll",
            },
            "tools": {
                "raiser": _tool_identity(raiser, timeout_seconds=timeout_seconds),
                "llvm_as": _tool_identity(llvm_as, timeout_seconds=timeout_seconds),
            },
            "raise_command": [str(raiser), "baseline.co", *command[2:]],
            "baseline_ir_sha256": _sha256(baseline_path),
        }
        _atomic_write_json(temporary / "manifest.json", manifest)
        baseline_object.chmod(0o444)
        baseline_path.chmod(0o444)
        _publish(temporary, destination)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {**manifest, "workspace": str(destination), "manifest_path": str(destination / "manifest.json")}


def _load_manifest(workspace: Path) -> dict[str, Any]:
    manifest_path = workspace / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HotSwapIRError(f"workspace manifest not found: {manifest_path}") from exc
    except json.JSONDecodeError as exc:
        raise HotSwapIRError(f"workspace manifest is invalid JSON: {manifest_path}") from exc
    if manifest.get("schema_version") != _SCHEMA_VERSION or manifest.get("status") != "prepared":
        raise HotSwapIRError("unsupported HotSwap IR workspace manifest")
    return manifest


def _check_toolchain(identities: list[dict[str, Any]]) -> int | None:
    majors = [_llvm_major(identity) for identity in identities]
    if any(major is None for major in majors):
        unknown = [str(identity.get("path") or "") for identity, major in zip(identities, majors) if major is None]
        raise HotSwapIRError(f"could not determine LLVM major version for: {', '.join(unknown)}")
    known = {major for major in majors if major is not None}
    if len(known) > 1:
        raise HotSwapIRError(f"LLVM toolchain major versions do not match: {sorted(known)}")
    return next(iter(known), None)


def _json_digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _load_build(workspace: Path, build_key: str) -> dict[str, Any]:
    if not re.fullmatch(r"[0-9a-f]{64}", build_key):
        raise HotSwapIRError(f"invalid build key: {build_key!r}")
    result_path = workspace / "builds" / build_key / "build.json"
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise HotSwapIRError(f"build result not found: {result_path}") from exc
    except json.JSONDecodeError as exc:
        raise HotSwapIRError(f"build result is invalid JSON: {result_path}") from exc
    if result.get("schema_version") != _SCHEMA_VERSION or result.get("build_key") != build_key:
        raise HotSwapIRError(f"unsupported HotSwap IR build result: {result_path}")
    manifest = _load_manifest(workspace)
    pipeline = {
        "baseline_code_object_sha256": (manifest.get("input") or {}).get("sha256"),
        "baseline_ir_sha256": manifest.get("baseline_ir_sha256"),
        "source_isa": manifest.get("source_isa"),
        "opt_level": result.get("opt_level"),
        "tools": result.get("tools"),
    }
    pipeline_key = str(result.get("pipeline_key") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", pipeline_key) or _json_digest(pipeline) != pipeline_key:
        raise HotSwapIRError(f"build result has an invalid pipeline key: {result_path}")
    request = {
        "candidate_ir_sha256": result.get("candidate_ir_sha256"),
        "pipeline_key": pipeline_key,
    }
    if _json_digest(request) != build_key:
        raise HotSwapIRError(f"build result does not match its build key: {result_path}")
    artifact = workspace / "builds" / build_key / "candidate.co"
    if Path(str(result.get("artifact_path") or "")).resolve() != artifact.resolve():
        raise HotSwapIRError(f"build result names an unexpected artifact: {result_path}")
    if not artifact.is_file() or _sha256(artifact) != result.get("code_object_sha256"):
        raise HotSwapIRError(f"rebuilt code object is missing or modified: {artifact}")
    archived_ir = workspace / "builds" / build_key / "candidate.ll"
    if result.get("candidate_ir_archive"):
        if Path(str(result["candidate_ir_archive"])).resolve() != archived_ir.resolve():
            raise HotSwapIRError(f"build result names an unexpected IR archive: {result_path}")
        if not archived_ir.is_file() or _sha256(archived_ir) != result.get("candidate_ir_sha256"):
            raise HotSwapIRError(f"candidate IR archive is missing or modified: {archived_ir}")
    return result


def _identity_validation_path(workspace: Path, pipeline_key: str) -> Path:
    return workspace / "identity-validations" / f"{pipeline_key}.json"


def _load_identity_validation(workspace: Path, pipeline_key: str) -> dict[str, Any] | None:
    path = _identity_validation_path(workspace, pipeline_key)
    if not path.is_file():
        return None
    try:
        validation = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HotSwapIRError(f"identity validation is invalid JSON: {path}") from exc
    if validation.get("schema_version") != _SCHEMA_VERSION or validation.get("pipeline_key") != pipeline_key:
        raise HotSwapIRError(f"unsupported identity validation: {path}")
    return validation


def rebuild_candidate(
    workspace: str | Path,
    *,
    opt_path: str | Path,
    llc_path: str | Path,
    linker_path: str | Path,
    candidate_path: str | Path | None = None,
    llvm_as_path: str | Path | None = None,
    opt_level: int = 3,
    timeout_seconds: int = _DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Validate and compile the workspace's editable IR into a code object."""
    root = Path(workspace).expanduser().resolve()
    manifest = _load_manifest(root)
    if opt_level not in range(4):
        raise ValueError("opt_level must be between 0 and 3")
    artifacts = manifest.get("artifacts") or {}
    baseline_path = root / str(artifacts.get("baseline_ir") or "")
    editable_path = root / str(artifacts.get("editable_ir") or "")
    candidate = Path(candidate_path).expanduser().resolve() if candidate_path else editable_path
    baseline_object = root / str(artifacts.get("baseline_code_object") or "")
    for path in (baseline_path, candidate, baseline_object):
        if not path.is_file():
            raise HotSwapIRError(f"workspace artifact not found: {path}")
    if _sha256(baseline_path) != manifest.get("baseline_ir_sha256"):
        raise HotSwapIRError("baseline.ll was modified")
    if _sha256(baseline_object) != (manifest.get("input") or {}).get("sha256"):
        raise HotSwapIRError("baseline.co was modified")

    baseline_ir = baseline_path.read_text(encoding="utf-8")
    candidate_ir = candidate.read_text(encoding="utf-8")
    abi = _validate_candidate(baseline_ir, candidate_ir, str(manifest["kernel"]))
    candidate_digest = _sha256(candidate)
    configured_llvm_as = llvm_as_path or (manifest.get("tools") or {}).get("llvm_as", {}).get("path", "")
    llvm_as = _resolve_executable(configured_llvm_as, "llvm-as")
    opt = _resolve_executable(opt_path, "opt")
    llc = _resolve_executable(llc_path, "llc")
    linker = _resolve_executable(linker_path, "ld.lld")
    identities = {
        "llvm_as": _tool_identity(llvm_as, timeout_seconds=timeout_seconds),
        "opt": _tool_identity(opt, timeout_seconds=timeout_seconds),
        "llc": _tool_identity(llc, timeout_seconds=timeout_seconds),
        "linker": _tool_identity(linker, timeout_seconds=timeout_seconds),
    }
    toolchain_major = _check_toolchain(list(identities.values()))
    pipeline = {
        "baseline_code_object_sha256": (manifest.get("input") or {}).get("sha256"),
        "baseline_ir_sha256": manifest["baseline_ir_sha256"],
        "source_isa": manifest["source_isa"],
        "opt_level": opt_level,
        "tools": identities,
    }
    pipeline_key = _json_digest(pipeline)
    build_request = {
        "candidate_ir_sha256": candidate_digest,
        "pipeline_key": pipeline_key,
    }
    build_key = _json_digest(build_request)
    identity_validation = _load_identity_validation(root, pipeline_key)
    identity_validation_status = str(identity_validation.get("status")) if identity_validation else "not_run"
    optimization_eligible = bool(identity_validation and identity_validation.get("status") == "identity_validated")
    build_dir = root / "builds" / build_key
    result_path = build_dir / "build.json"
    if result_path.is_file():
        cached = _load_build(root, build_key)
        cached["identity_validation_status"] = identity_validation_status
        cached["optimization_eligible"] = optimization_eligible
        cached["cached"] = True
        return cached

    build_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{candidate_digest}.", dir=build_dir.parent))
    try:
        bitcode = temporary / "candidate.bc"
        optimized_bitcode = temporary / "candidate.opt.bc"
        relocatable = temporary / "candidate.o"
        code_object = temporary / "candidate.co"
        commands = [
            [str(llvm_as), "candidate.ll", "-o", "candidate.bc"],
            [
                str(opt),
                f"-O{opt_level}",
                f"-mcpu={manifest['source_isa']}",
                "candidate.bc",
                "-o",
                "candidate.opt.bc",
            ],
            [
                str(llc),
                "-march=amdgcn",
                f"-mcpu={manifest['source_isa']}",
                "-filetype=obj",
                f"-O{opt_level}",
                "candidate.opt.bc",
                "-o",
                "candidate.o",
            ],
            [str(linker), "-shared", "--threads=1", "candidate.o", "-o", "candidate.co"],
        ]
        _run(
            [str(llvm_as), str(candidate), "-o", str(bitcode)],
            timeout_seconds=timeout_seconds,
            env=_tool_environment(llvm_as),
        )
        _run(
            [
                str(opt),
                f"-O{opt_level}",
                f"-mcpu={manifest['source_isa']}",
                str(bitcode),
                "-o",
                str(optimized_bitcode),
            ],
            timeout_seconds=timeout_seconds,
            env=_tool_environment(opt),
        )
        _run(
            [
                str(llc),
                "-march=amdgcn",
                f"-mcpu={manifest['source_isa']}",
                "-filetype=obj",
                f"-O{opt_level}",
                str(optimized_bitcode),
                "-o",
                str(relocatable),
            ],
            timeout_seconds=timeout_seconds,
            env=_tool_environment(llc),
        )
        _run(
            [str(linker), "-shared", "--threads=1", str(relocatable), "-o", str(code_object)],
            timeout_seconds=timeout_seconds,
            env=_tool_environment(linker),
        )
        contents = code_object.read_bytes()
        if not contents.startswith(b"\x7fELF") or str(manifest["kernel"]).encode() not in contents:
            raise HotSwapIRError("linker output is not an ELF code object containing the kernel symbol")
        shutil.copyfile(candidate, temporary / "candidate.ll")
        result = {
            "schema_version": _SCHEMA_VERSION,
            "status": "rebuilt",
            "optimization_route": "hotswap_ir",
            "artifact_kind": "amdgpu_code_object",
            "artifact_path": str(build_dir / "candidate.co"),
            "candidate_ir_path": str(candidate),
            "candidate_ir_archive": str(build_dir / "candidate.ll"),
            "candidate_ir_sha256": candidate_digest,
            "build_key": build_key,
            "pipeline_key": pipeline_key,
            "code_object_sha256": _sha256(code_object),
            "kernel": manifest["kernel"],
            "source_isa": manifest["source_isa"],
            "opt_level": opt_level,
            "abi": abi,
            "is_identity_build": candidate_digest == manifest["baseline_ir_sha256"],
            "toolchain_major": toolchain_major,
            "tools": identities,
            "commands": commands,
            "cached": False,
        }
        _atomic_write_json(temporary / "build.json", result)
        _publish(temporary, build_dir)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        **result,
        "identity_validation_status": identity_validation_status,
        "optimization_eligible": optimization_eligible,
    }


def record_identity_validation(
    workspace: str | Path,
    *,
    build_key: str,
    passed: bool,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    """Record Hyperloom's numerical verdict for an unchanged IR round trip."""
    root = Path(workspace).expanduser().resolve()
    manifest = _load_manifest(root)
    build = _load_build(root, build_key)
    is_identity_build = build.get("candidate_ir_sha256") == manifest.get("baseline_ir_sha256")
    if build.get("status") != "rebuilt" or not is_identity_build or not build.get("is_identity_build"):
        raise HotSwapIRError("identity validation requires a rebuild of unchanged baseline IR")
    if not isinstance(evidence, dict) or not evidence:
        raise ValueError("identity validation evidence must be a non-empty JSON object")
    try:
        json.dumps(evidence, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("identity validation evidence must be JSON-serializable") from exc

    pipeline_key = str(build["pipeline_key"])
    validation = {
        "schema_version": _SCHEMA_VERSION,
        "status": "identity_validated" if passed else "identity_rejected",
        "optimization_route": "hotswap_ir",
        "pipeline_key": pipeline_key,
        "identity_build_key": build_key,
        "identity_code_object_sha256": build["code_object_sha256"],
        "evidence": evidence,
    }
    destination = _identity_validation_path(root, pipeline_key)
    existing = _load_identity_validation(root, pipeline_key)
    if existing is not None:
        if existing != validation:
            raise HotSwapIRError(f"identity validation already recorded: {destination}")
        return {**existing, "validation_path": str(destination), "cached": True}
    _atomic_write_json(destination, validation)
    return {**validation, "validation_path": str(destination), "cached": False}


def optimization_handoff(workspace: str | Path, *, identity_build_key: str) -> dict[str, Any]:
    """Return editable IR only after its exact rebuild pipeline passes identity."""
    root = Path(workspace).expanduser().resolve()
    manifest = _load_manifest(root)
    build = _load_build(root, identity_build_key)
    is_identity_build = build.get("candidate_ir_sha256") == manifest.get("baseline_ir_sha256")
    if build.get("status") != "rebuilt" or not is_identity_build or not build.get("is_identity_build"):
        raise HotSwapIRIneligibleError("the selected build is not an unchanged IR identity rebuild")
    validation = _load_identity_validation(root, str(build["pipeline_key"]))
    if validation is None:
        raise HotSwapIRIneligibleError("identity validation has not been recorded")
    if validation.get("status") != "identity_validated":
        raise HotSwapIRIneligibleError("the unchanged IR round trip failed identity validation")

    artifacts = manifest.get("artifacts") or {}
    baseline_path = root / str(artifacts.get("baseline_ir") or "")
    candidate_path = root / str(artifacts.get("editable_ir") or "")
    if _sha256(baseline_path) != manifest.get("baseline_ir_sha256"):
        raise HotSwapIRError("baseline.ll was modified")
    if _sha256(candidate_path) != manifest.get("baseline_ir_sha256"):
        raise HotSwapIRIneligibleError("candidate.ll must be unchanged when the optimization handoff is created")
    return {
        "schema_version": _SCHEMA_VERSION,
        "status": "identity_validated",
        "optimization_route": "hotswap_ir",
        "optimization_eligible": True,
        "kernel": manifest["kernel"],
        "source_isa": manifest["source_isa"],
        "abi": manifest["abi"],
        "baseline_ir_path": str(baseline_path),
        "editable_ir_path": str(candidate_path),
        "identity_code_object_path": build["artifact_path"],
        "identity_build_key": identity_build_key,
        "pipeline_key": build["pipeline_key"],
        "identity_validation_path": str(_identity_validation_path(root, str(build["pipeline_key"]))),
    }


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("input")
    prepare.add_argument("workspace")
    prepare.add_argument("--kernel", required=True)
    prepare.add_argument("--source-isa", required=True)
    prepare.add_argument("--raiser", required=True)
    prepare.add_argument("--llvm-as", required=True)
    prepare.add_argument("--timeout-seconds", type=int, default=_DEFAULT_TIMEOUT_SECONDS)
    rebuild = subparsers.add_parser("rebuild")
    rebuild.add_argument("workspace")
    rebuild.add_argument("--llvm-as", default="")
    rebuild.add_argument("--opt", required=True)
    rebuild.add_argument("--llc", required=True)
    rebuild.add_argument("--linker", required=True)
    rebuild.add_argument("--candidate", default="")
    rebuild.add_argument("--opt-level", type=int, default=3)
    rebuild.add_argument("--timeout-seconds", type=int, default=_DEFAULT_TIMEOUT_SECONDS)
    record = subparsers.add_parser("record-identity")
    record.add_argument("workspace")
    record.add_argument("--build-key", required=True)
    record.add_argument("--result", required=True, choices=("passed", "failed"))
    record.add_argument("--evidence-json", required=True)
    handoff = subparsers.add_parser("handoff")
    handoff.add_argument("workspace")
    handoff.add_argument("--identity-build-key", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_workspace(
                args.input,
                workspace=args.workspace,
                kernel=args.kernel,
                source_isa=args.source_isa,
                raiser_path=args.raiser,
                llvm_as_path=args.llvm_as,
                timeout_seconds=args.timeout_seconds,
            )
        elif args.command == "rebuild":
            result = rebuild_candidate(
                args.workspace,
                llvm_as_path=args.llvm_as or None,
                opt_path=args.opt,
                llc_path=args.llc,
                linker_path=args.linker,
                candidate_path=args.candidate or None,
                opt_level=args.opt_level,
                timeout_seconds=args.timeout_seconds,
            )
        elif args.command == "record-identity":
            evidence = json.loads(Path(args.evidence_json).read_text(encoding="utf-8"))
            result = record_identity_validation(
                args.workspace,
                build_key=args.build_key,
                passed=args.result == "passed",
                evidence=evidence,
            )
        else:
            result = optimization_handoff(args.workspace, identity_build_key=args.identity_build_key)
    except (FileNotFoundError, json.JSONDecodeError, HotSwapIRError, ValueError) as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__, "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
