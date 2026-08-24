---
myst:
    html_meta:
        "description": "Configure the experimental Hyperloom HotSwap IR backend for optimizing opaque AMDGPU code objects."
        "keywords": "Hyperloom, HotSwap, AMDGPU, LLVM IR, code object, kernel optimization"
---
# Optimize an AMDGPU binary with HotSwap IR

The experimental `hotswap_ir` route lets Hyperloom optimize a traced AMDGPU
kernel that has no reusable source. HotSwap raises the existing code object to
LLVM IR; Hyperloom asks Claude to edit that IR, rebuilds it, evaluates it, and
only proposes the rebuilt code object when it is correct and faster than the
original binary.

HotSwap owns raising and recompilation. Hyperloom owns candidate selection, the
model edit, measurement, full-workload validation, installation, and rollback.

## Register a binary kernel

Create a JSON registry and match the exact kernel name emitted by TraceLens:

```json
{
  "kernels": [
    {
      "trace_name": "exact profiler kernel name",
      "binary_artifact": "/path/to/original.co",
      "kernel_symbol": "exact_code_object_symbol",
      "source_isa": "gfx950",
      "evaluator_argv": ["/path/to/evaluate_three_way"],
      "install_target": "/path/to/live/kernel.co"
    }
  ]
}
```

`device_kernel_name` may be used instead of `trace_name`. Matching is exact;
ambiguous matches are rejected. Relative paths are resolved from the registry
file's directory.

The evaluator receives three paths appended to `evaluator_argv`: the original
code object, the unchanged HotSwap-raised baseline, and the edited candidate. It must
launch the same kernel symbol with the original raw kernarg buffer and print a
JSON object as its final JSON line:

```json
{
  "correctness_passed": true,
  "engagement_passed": true,
  "original_us": 10.0,
  "raised_us": 10.2,
  "candidate_us": 9.5
}
```

## Configure the route

```bash
export HYPERLOOM_HOTSWAP_KERNEL_REGISTRY=/path/to/registry.json
export HYPERLOOM_HOTSWAP_RAISER=/path/to/raise_cli
```

Hyperloom looks for `llvm-as`, `opt`, `llc`, and `ld.lld` beside the raiser's
LLVM build when possible. Override them when needed:

```bash
export HYPERLOOM_HOTSWAP_LLVM_AS=/path/to/llvm-as
export HYPERLOOM_HOTSWAP_OPT=/path/to/opt
export HYPERLOOM_HOTSWAP_LLC=/path/to/llc
export HYPERLOOM_HOTSWAP_LINKER=/path/to/ld.lld
```

The editor uses `HYPERLOOM_HOTSWAP_MODEL` when set, otherwise the normal
Hyperloom Claude model configuration. It can only read and edit the isolated
`candidate.ll`; it cannot run commands or modify the source checkout.

`HYPERLOOM_HOTSWAP_MAX_ATTEMPTS` controls the number of fresh model turns and
defaults to `3` (maximum `8`). After each turn, Hyperloom compiles and evaluates
the candidate, then gives the next turn the TraceLens context, correctness
result, evaluator metrics, and original/raised/candidate timings. The next turn
starts from the fastest correct IR found so far.

Run Hyperloom normally. A registered binary is added to the routable kernel set
without being mislabeled as reusable source. It uses a separate serial
`hotswap_ir` lane even when GEAK owns the normal source-kernel phase.

## Validation and current limits

The route first requires the unchanged raised IR to rebuild and pass the
external evaluator. An edited candidate is promotable only when it passes
correctness, proves that the candidate artifact was engaged, and beats the
original code object. A proposed binary still goes through Hyperloom's strict
full-model accuracy and end-to-end performance validation before KEEP; any
non-KEEP result restores the original file.

This prototype supports a single node and changes kernel code only. It does not
tune launch parameters or infer a source-level implementation. Each registered
kernel currently needs a kernel-specific evaluator that can reproduce its
original launch and inputs.
