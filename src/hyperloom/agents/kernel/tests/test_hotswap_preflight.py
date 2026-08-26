# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from hyperloom.agents.kernel.tools import hotswap_preflight


def _executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _configure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    artifact = tmp_path / "kernel.co"
    artifact.write_bytes(b"\x7fELF")
    evaluator = _executable(tmp_path / "evaluate")
    registry = tmp_path / "registry.json"
    registry.write_text(
        json.dumps(
            {
                "kernels": [
                    {
                        "trace_name": "kernel",
                        "binary_artifact": str(artifact),
                        "kernel_symbol": "kernel",
                        "source_isa": "gfx950",
                        "evaluator_argv": [str(evaluator)],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    tools = {
        "HYPERLOOM_HOTSWAP_RAISER": _executable(tmp_path / "raise_cli"),
        "HYPERLOOM_HOTSWAP_LLVM_AS": _executable(tmp_path / "llvm-as"),
        "HYPERLOOM_HOTSWAP_OPT": _executable(tmp_path / "opt"),
        "HYPERLOOM_HOTSWAP_LLC": _executable(tmp_path / "llc"),
        "HYPERLOOM_HOTSWAP_LINKER": _executable(tmp_path / "ld.lld"),
    }
    monkeypatch.setenv("HYPERLOOM_HOTSWAP_KERNEL_REGISTRY", str(registry))
    for name, path in tools.items():
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "configured")
    monkeypatch.setenv("HYPERLOOM_HOTSWAP_MAX_TURNS", "16")
    monkeypatch.setattr(hotswap_preflight.importlib.util, "find_spec", lambda _name: object())


def test_preflight_validates_complete_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, tmp_path)

    result = hotswap_preflight.run_preflight()

    assert result["kernel_count"] == 1
    assert result["max_attempts"] == 3
    assert result["max_turns"] == 16
    assert result["model"] == "claude-opus-5"


def test_preflight_requires_api_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _configure(monkeypatch, tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)

    with pytest.raises(ValueError, match="OAuth is not used"):
        hotswap_preflight.run_preflight()
