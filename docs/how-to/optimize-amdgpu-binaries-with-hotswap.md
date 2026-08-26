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

This route is wired into the normal Hyperloom kernel phase. It is still a
prototype: the orchestration and rollback path are present, but each binary
kernel needs an evaluator and production AITER coverage is limited by what
HotSwap can currently raise and recompile correctly.

## Run it through Hyperloom

Use the HotSwap branch of the Hyperloom fork and the normal Hyperloom runtime
environment. The company gateway uses an API key; this workflow does not need
or expect an OAuth login.

```bash
git clone --branch prototype/hotswap-ir-backend \
  https://github.com/martin-luecke/Hyperloom.git Hyperloom-hotswap-ir

export REPO_ROOT=/path/to/Hyperloom-hotswap-ir
export USER_DATA_PATH=/path/to/hyperloom-workspace
export MODEL_PATH=/path/to/model

cd "$REPO_ROOT"
set -a
. /path/to/your/configured/Hyperloom/.env
set +a
bash "$REPO_ROOT/src/hyperloom/inference_optimizer/assets/install.sh"
. "${KERNEL_AGENT_ENV:-$USER_DATA_PATH/runtime/kernel-agent.env.sh}"
```

If the normal Hyperloom installation already exists for this workspace, the
installer step is just a consistency refresh.

Then configure the binary route, run its non-destructive preflight, and launch
Hyperloom normally:

```bash
export HYPERLOOM_HOTSWAP_KERNEL_REGISTRY=/path/to/hotswap-kernels.json
export HYPERLOOM_HOTSWAP_RAISER=/path/to/raise_cli
export HYPERLOOM_HOTSWAP_MODEL=claude-opus-5
export HYPERLOOM_HOTSWAP_MAX_ATTEMPTS=3
export HYPERLOOM_HOTSWAP_MAX_TURNS=16

python3 -m hyperloom.agents.kernel.tools.hotswap_preflight

python3 -m hyperloom.inference_optimizer.cli --verbose optimize \
  --model "$MODEL_PATH" \
  --framework vllm \
  --tp 1 \
  --max-hours 1
```

The normal command does not need a HotSwap-specific flag. A registry entry is
activated only when TraceLens emits its exact `trace_name` or
`device_kernel_name`; all other kernels follow Hyperloom's existing routes.
Do not pass `--no-kernel`.

For a detached run, use the normal launch procedure in
`src/hyperloom/inference_optimizer/references/operations.md`. The HotSwap
variables above are forwarded to kernel-agent Ray workers. Registry artifacts,
evaluators, the raiser, LLVM tools, and installation targets therefore need to
exist at the same absolute paths on the worker that runs the kernel task.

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

The evaluator is the kernel-specific part of the prototype. It should use the
real symbol, launch geometry, kernarg bytes, and representative inputs. It must
test both the untouched raised object and the candidate, and it must make
`engagement_passed` mean that the candidate object was actually loaded and
executed. Hyperloom does not infer those details from the binary.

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

`HYPERLOOM_HOTSWAP_MAX_TURNS` controls how many Read/Edit tool turns Opus may
use inside each attempt. It defaults to `8` and accepts up to `64`. Use `16` for
larger raised functions; this is separate from the number of measured attempts.

Run Hyperloom normally. A registered binary is added to the routable kernel set
without being mislabeled as reusable source. It uses a separate serial
`hotswap_ir` lane even when GEAK owns the normal source-kernel phase.

## What to inspect

For a session at `$SESSION_DIR`, the useful files are under:

```text
$SESSION_DIR/kernel-agent/runs/$SESSION_ID/
  kernel_candidates.json
  optimization_attempts.jsonl
  logs/kernel_optimization/
  results/<kernel-id>.json
  verification/<kernel-id>.json
  hotswap_ir/<attempt-id>/
    baseline.ll
    candidate.ll
    attempts/opus-edit-*/
    builds/
```

First check that `kernel_candidates.json` contains
`"optimization_route": "hotswap_ir"`. If it does not, the exact registry name
did not match the trace. A successful micro result records the original,
untouched-raised, and edited timings in `optimization_attempts.jsonl`.

For full-model validation Hyperloom copies the candidate code object over the
registry's `install_target` using a byte-exact backup. It then runs the normal
throughput and strict accuracy gates. `KEEP` finalizes the replacement;
`REVERT`, `NEEDS_REVIEW`, or an integration failure restores the original code
object from the backup.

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
original launch and inputs. Shape-specific rewrites are not yet represented as
machine-enforced dispatch guards, so an evaluator must cover the full contract
accepted by the live installation target. Until structured guards are added,
do not deploy a candidate whose correctness depends on a narrower shape than
the target can receive.

## Interpreting common failures

- Preflight fails on the registry: fix paths, executable permissions, or the
  JSON schema before launching a model run.
- No candidate gets `hotswap_ir`: copy the exact TraceLens name from
  `kernel_candidates.json` into the registry.
- The raised-baseline gate fails: this is a HotSwap coverage or round-trip
  correctness problem; Opus is not run.
- Opus finishes without a candidate: increase
  `HYPERLOOM_HOTSWAP_MAX_TURNS` to `16` before increasing measured attempts.
- A candidate is correct but not promotable: it did not beat the original
  binary, even if it beat the slower raised baseline.
- Microbenchmark passes but Hyperloom reverts: the full-model throughput or
  accuracy gate rejected the installed artifact, which is the intended safety
  behavior.
