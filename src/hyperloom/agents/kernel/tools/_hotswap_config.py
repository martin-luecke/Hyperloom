# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolve the operator-facing HotSwap IR configuration."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Mapping

DEFAULT_MAX_ATTEMPTS = 3
MAX_ATTEMPTS = 8
DEFAULT_MAX_TURNS = 8
MAX_TURNS = 64


def bounded_int(
    name: str,
    *,
    default: int,
    maximum: int,
    env: Mapping[str, str] | None = None,
) -> int:
    """Read a positive bounded integer from the environment."""
    source = os.environ if env is None else env
    raw = str(source.get(name, str(default))).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if value < 1 or value > maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}")
    return value


def resolve_toolchain(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Resolve the HotSwap raiser and matching LLVM command-line tools."""
    source = os.environ if env is None else env
    raiser = str(source.get("HYPERLOOM_HOTSWAP_RAISER", "")).strip()
    inferred_bin: Path | None = None
    if raiser:
        raiser_path = Path(raiser).expanduser()
        if len(raiser_path.parents) > 3:
            candidate = raiser_path.parents[3] / "bin"
            if candidate.is_dir():
                inferred_bin = candidate

    def tool(env_name: str, command: str) -> str:
        configured = str(source.get(env_name, "")).strip()
        if configured:
            return configured
        inferred = inferred_bin / command if inferred_bin is not None else None
        return str(inferred) if inferred is not None and inferred.exists() else command

    return {
        "raiser": raiser,
        "llvm_as": tool("HYPERLOOM_HOTSWAP_LLVM_AS", "llvm-as"),
        "opt": tool("HYPERLOOM_HOTSWAP_OPT", "opt"),
        "llc": tool("HYPERLOOM_HOTSWAP_LLC", "llc"),
        "linker": tool("HYPERLOOM_HOTSWAP_LINKER", "ld.lld"),
    }


def resolve_executable(value: str, label: str) -> Path:
    """Resolve one configured tool without invoking it."""
    candidate = Path(value).expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate.resolve()
    resolved = shutil.which(value) if value else None
    if resolved:
        return Path(resolved).resolve()
    raise FileNotFoundError(f"{label} is not executable: {value or '<unset>'}")
