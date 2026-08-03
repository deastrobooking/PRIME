# PRIME architecture

PRIME is the **Performance Regression and IR Measurement Engine**. Its first vertical
slice diagnoses layout-related performance regressions in Triton-generated MLIR.

## Design goals

- Preserve provenance from compiler stage to measured metric.
- Keep capture, comparison, and presentation as separate components.
- Make captures deterministic and reviewable without a GPU.
- Treat profiler output as evidence with known perturbation, not ground truth without context.
- Keep vendor- and compiler-specific code behind adapters.
- Prefer analysis before mutation: PRIME recommends or rewrites only after a hypothesis has
  survived correctness and performance validation.

## Data flow

```text
TTIR / TTGIR / native plugin
            |
            v
      normalized Capture  <--- imported profiler metrics
            |
            v
 baseline/candidate comparison
            |
            v
 deterministic diagnosis report
```

The normalized capture is the architectural boundary. A capture contains immutable metadata,
layout facts, and optional numeric metrics. Extractors may evolve independently as long as they
produce a supported capture version.

## Components

### Python core

The Python package owns the versioned domain model, canonical JSON serialization, an intentionally
conservative MLIR text extractor, differential analysis, and the command-line interface. It has no
runtime dependencies outside the Python standard library.

The text extractor exists for fixtures, offline investigation, and environments where native MLIR
libraries are unavailable. It is not intended to become a complete MLIR parser.

### Native observer

The optional C++ observer is an out-of-tree Triton/MLIR pass. It uses MLIR's parsed operation and
type model instead of reconstructing semantics from text. Native compilation is isolated from the
Python package because Triton pins LLVM and does not promise a stable plugin ABI.

### Profiler adapters

Profiler adapters enrich a capture with measurements. Activity/timeline collection and deep
counter collection must remain distinct modes: detailed performance counters can serialize or
replay kernels and materially perturb execution.

## Comparison model

PRIME performs structural comparison rather than relying on ephemeral MLIR object identities.
Facts receive deterministic fingerprints derived from semantic fields; capture-local IDs, SSA
names, artifact positions, and global traversal ordinals are retained as provenance but excluded
from semantic fingerprints. Raw type spellings and insignificant MLIR printer whitespace are also
normalized while the complete printed evidence remains in each capture. Exact fingerprints are
aligned before remaining same-source facts are
paired. Reports distinguish added, removed, and changed facts, then present metric deltas without
claiming that correlation proves causation. Compiler, target, kernel, and stage must match before a
comparison is allowed.

## Initial non-goals

- Replacing Nsight Compute, Nsight Systems, CUPTI, Proton, or ROCprofiler.
- Automatically rewriting arbitrary kernels.
- Operating a telemetry service or web interface.
- Supporting multi-node traces in the first release.
- Claiming that text extraction is equivalent to native MLIR inspection.

## Extension sequence

1. Validate layout facts against generated code and imported profiler measurements.
2. Add controlled compiler-version regression experiments.
3. Add one narrow, correctness-checked recommendation.
4. Add a ROCm adapter or distributed causal tracing, based on demonstrated demand.
