# PRIME

PRIME is the **Performance Regression and IR Measurement Engine**: an experimental,
compiler-grounded tool for explaining layout-related regressions in Triton kernels.

Its first release answers a deliberately narrow question:

> What layout facts changed between two compiler artifacts, where did they change, and which
> measured metrics moved with them?

PRIME preserves this evidence in a versioned capture rather than attempting to replace Triton,
Proton, Nsight Compute, CUPTI, or ROCprofiler.

## Current capabilities

- Extract layout conversions and related memory, dot, and reduction facts from reduced TTIR/TTGIR.
- Serialize immutable, validated captures to deterministic JSON.
- Compare baseline and candidate captures structurally.
- Report added, removed, and changed facts alongside numeric metric deltas.
- Run the portable analysis path without a GPU or third-party Python packages.
- Optionally collect authoritative facts through an out-of-tree C++ Triton/MLIR pass.

The MLIR text extractor is intentionally conservative. It supports offline work and testing; the
native observer is the authoritative path for live compiler integration.

## Quick start

PRIME requires Python 3.9 or newer.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
prime-obs --help
```

To exercise the repository without installing it:

```bash
make check
make demo
```

`make demo` extracts the paired reduced TTGIR fixtures, attaches example kernel durations, and
prints the baseline/candidate diagnosis. Generated captures are written under `artifacts/demo/`.

The equivalent workflow for your own artifacts is:

```bash
prime-obs extract baseline.ttgir -o baseline.prime.json \
  --compiler-version 3.7.0 --target cuda:80 --kernel my_kernel \
  --metric kernel.duration_ns=1000:ns
prime-obs extract candidate.ttgir -o candidate.prime.json \
  --compiler-version 3.7.0 --target cuda:80 --kernel my_kernel \
  --metric kernel.duration_ns=1250:ns
prime-obs validate baseline.prime.json
prime-obs diff baseline.prime.json candidate.prime.json
```

`diff` returns status 1 when a difference is found; pass `--exit-zero` when generating a report
without using differences as a CI gate. See each subcommand's `--help` for all metadata fields and
JSON output modes.

## Project structure

```text
src/prime_obs/      Portable domain, extraction, comparison, and CLI
cpp/                Optional Triton/MLIR observer plugin
tests/              GPU-free tests and reduced compiler fixtures
docs/               Architecture, research, decisions, and experiment protocol
```

## Engineering position

PRIME separates low-overhead activity tracing from deep counter profiling because detailed hardware
counters can serialize or replay work. It reports correlations as evidence; a causal performance
claim still requires a controlled, correctness-checked experiment.

Read [the architecture](docs/architecture.md), [the research landscape](docs/research-landscape.md),
[the experiment protocol](docs/experiment-protocol.md), and [the ordered todo list](docs/todo.md) before
extending collectors or adding automatic recommendations.

## Status

This is an alpha research project. The capture schema is versioned, but native plugin compatibility
is tied to explicit Triton and LLVM revisions.
