# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate HotSwap IR configuration without raising or running a model."""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any

try:
    from ._hotswap_config import (
        DEFAULT_MAX_ATTEMPTS,
        DEFAULT_MAX_TURNS,
        MAX_ATTEMPTS,
        MAX_TURNS,
        bounded_int,
        resolve_executable,
        resolve_toolchain,
    )
    from ._hotswap_registry import REGISTRY_ENV, load_registry
except ImportError:  # pragma: no cover - supports direct execution beside the tools
    from _hotswap_config import (  # type: ignore[no-redef]
        DEFAULT_MAX_ATTEMPTS,
        DEFAULT_MAX_TURNS,
        MAX_ATTEMPTS,
        MAX_TURNS,
        bounded_int,
        resolve_executable,
        resolve_toolchain,
    )
    from _hotswap_registry import REGISTRY_ENV, load_registry  # type: ignore[no-redef]


def run_preflight() -> dict[str, Any]:
    """Return a non-secret summary or raise for an unusable configuration."""
    registry_path = os.environ.get(REGISTRY_ENV, "").strip()
    if not registry_path:
        raise ValueError(f"{REGISTRY_ENV} is not set")
    entries = load_registry(registry_path)
    if not entries:
        raise ValueError("HotSwap registry contains no kernels")

    resolved_tools = {
        name: str(resolve_executable(value, "HotSwap raiser" if name == "raiser" else name))
        for name, value in resolve_toolchain().items()
    }
    if importlib.util.find_spec("claude_agent_sdk") is None:
        raise RuntimeError("claude_agent_sdk is not installed")
    if not (os.environ.get("ANTHROPIC_API_KEY", "").strip() or os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()):
        raise ValueError("ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN is required; OAuth is not used by this setup")

    attempts = bounded_int(
        "HYPERLOOM_HOTSWAP_MAX_ATTEMPTS",
        default=DEFAULT_MAX_ATTEMPTS,
        maximum=MAX_ATTEMPTS,
    )
    turns = bounded_int(
        "HYPERLOOM_HOTSWAP_MAX_TURNS",
        default=DEFAULT_MAX_TURNS,
        maximum=MAX_TURNS,
    )
    model = (
        os.environ.get("HYPERLOOM_HOTSWAP_MODEL")
        or os.environ.get("GEAK_CLAUDE_MODEL")
        or os.environ.get("CLAUDE_MODEL")
        or "claude-opus-5"
    ).strip()
    return {
        "registry": registry_path,
        "kernel_count": len(entries),
        "tools": resolved_tools,
        "model": model,
        "max_attempts": attempts,
        "max_turns": turns,
        "anthropic_base_url_configured": bool(os.environ.get("ANTHROPIC_BASE_URL", "").strip()),
        "anthropic_custom_headers_configured": bool(os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "").strip()),
    }


def main() -> int:
    """Run the command-line preflight."""
    try:
        result = run_preflight()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"HotSwap IR preflight: FAIL: {exc}", file=sys.stderr)
        return 2

    print("HotSwap IR preflight: PASS")
    print(f"  registry: {result['registry']} ({result['kernel_count']} kernel(s))")
    for name, path in result["tools"].items():
        print(f"  {name}: {path}")
    print(f"  model: {result['model']}")
    print(f"  attempts/turns: {result['max_attempts']}/{result['max_turns']}")
    print(
        "  gateway: API key present; base URL "
        f"{'configured' if result['anthropic_base_url_configured'] else 'not configured'}; custom headers "
        f"{'configured' if result['anthropic_custom_headers_configured'] else 'not configured'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
