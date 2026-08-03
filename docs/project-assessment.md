# PRIME project assessment

**Date:** 2026-08-03  
**Scope:** Repository review of the Python core, optional C++ Triton observer, tests, and existing docs.  
**Intent:** Record strengths, gaps, and risks so future work stays aligned with PRIME’s wedge. This document is advisory; it does not change product behavior.

## Executive summary

PRIME is a well-scoped alpha research tool: **deterministic layout-fact capture + structural baseline/candidate comparison + evidence packaging**. The architecture is sound. The capture schema is a real product boundary. The Python core is portable and dependency-free. The native observer is correctly treated as authoritative and revision-pinned.

The main risk is **scope creep into generic profiling or auto-rewrite** before the capture contract, native/Python parity, and causal experiment loop are hardened. The highest-leverage next work is not new features in bulk; it is **closing the loop from live Triton artifacts → captures → controlled diffs → shareable regression bundles**, with clear limits on what PRIME claims.

## What is already strong

### Product positioning

- Narrow first question (layout facts changed, where, which metrics moved) is defensible against Nsight, CUPTI, Proton, and ROCprofiler.
- Explicit non-goals (no telemetry service, no automatic arbitrary rewrite, no multi-node v1) protect focus.
- Research landscape and experiment protocol correctly separate **correlation** from **causation**.

### Architecture

- Normalized `Capture` is the right boundary between collectors and analysis.
- Immutable domain objects, canonical JSON, strict unknown-field rejection, and versioned schema are production-minded for a research tool.
- Structural fact identity uses normalized semantic fields rather than ephemeral SSA names,
  artifact positions, or global ordinals; exact semantic matches are aligned before same-source
  occurrences are paired.
- Presentation (`report.py`), comparison (`analysis.py`), I/O (`serialization.py` / CLI), and extraction (`mlir.py` / C++) are separated cleanly.
- Profiler philosophy is correct: activity tracing vs deep counters must stay distinct modes.

### Engineering hygiene

- `make check` is GPU-free and stdlib-only.
- CLI exit codes are stable and documented in the parser epilog.
- Native plugin documents pinned Triton/LLVM revisions and ABI version 2.
- Conservative classification (`unknown` vs overconfident labels) is the right default for TTGIR-level evidence.
- Dev tooling (Ruff, mypy strict) is optional and configured without forcing it on `make check`.

### Documentation baseline

Existing docs already cover architecture, schema, development, experiment protocol, research context, and the language/boundary ADR. Future work should **extend** that set rather than replace it.

## Current capability map

| Layer | Status | Notes |
| --- | --- | --- |
| Domain model + schema 1.0.0 | Solid | Five fact kinds; metrics with optional `fact_id` |
| Canonical JSON I/O | Solid | Strict decode; deterministic fingerprints |
| Text MLIR extractor | Useful / limited | Offline + fixtures; not authoritative |
| Structural capture diff | Solid | Added / removed / changed facts + metric deltas |
| Text + JSON reports | Solid | Versioned report envelope |
| CLI (`extract`, `validate`, `diff`) | Solid | No `bundle` or profiler import yet |
| Native Triton plugin | Present / heavy setup | Authoritative path; Linux + pinned build |
| Profiler adapters | Documented intent only | Metrics today are CLI-attached or empty from native pass |
| Recommendations / rewrites | Explicit non-goal for now | Correct |
| Multi-target (ROCm, etc.) | Deferred | Demand-driven |

## Gaps (ordered by leverage)

### 1. Evidence packaging is manual

The experiment protocol describes a shareable regression bundle (captures, reproducer, correctness, timings, profiler export, environment manifest, PRIME report). There is no first-class `bundle` artifact, directory layout, or CLI to assemble/validate one. Closing this gap turns PRIME from “diff two JSONs” into “ship a regression case.”

### 2. Metric provenance is thin

Metrics can attach to facts, but there is little structure for:

- collection mode (`unprofiled`, `activity`, `counter_replay`)
- sampler / tool / export path
- perturbation flags (replayed, serialized)
- units catalog or semantic aliases

Without this, diffs can look authoritative while mixing incomparable runs.

### 3. Text extractor vs native observer parity is not yet verified in CI

Both emit schema 1.0.0, while classification strength and attribute richness differ by design. The
future-work guide now publishes the shared parity subset and the reporting policy. Still missing:

- CI fixture that round-trips the same reduced IR through both paths where native is available
- an additive `extractor_class` field so reports do not have to infer text vs native from `source`

### 4. Live integration path is documented but not productized

Native build requires Triton built with `TRITON_EXT_ENABLED=1`, exact LLVM, and careful path wiring. That is honest engineering. Still missing for adopters:

- a smoke script that fails with actionable errors
- a minimal “known-good” container or pinned recipe beyond prose
- capture of environment into metadata automatically when run from Python

### 5. Fact coverage will lag Triton

Op tables in Python and C++ are hand-maintained. New `tt` / `ttg` / `ttng` ops will silently be invisible. Need a process: dialect snapshot → expected op list → fixture per kind → dual-path update.

### 6. Diagnosis stops at structural + numeric deltas

Reports do not yet:

- rank likely layout bottlenecks
- group related fact changes (producer/consumer chains)
- flag conversion chains that grew between baseline and candidate
- attach experiment-protocol checklist status

That is fine for v0.1; it is the natural Phase 2 analysis layer **after** bundles and metric provenance.

### 7. Compatibility and release discipline

- Schema and report versions exist; there is no published compatibility matrix across `prime-obs`, plugin SO, and Triton pins.
- No changelog discipline is documented for capture-breaking vs report-breaking changes.
- Alpha status is stated; graduation criteria are not.

### 8. Platform and CI reality

- Default tests do not exercise the native plugin.
- macOS can build with dynamic lookup notes, but Triton officially targets Linux for the extension workflow.
- Python 3.9, 3.11, and 3.13 run in CI; there is no native-plugin CI tier yet.
- The intended merge policy for optional native and GPU checks is not documented yet.

## Risks to manage

1. **Causal overclaim** — pretty diffs invite “this layout caused the slowdown” without the experiment protocol.
2. **Parser creep** — expanding the text extractor toward a full MLIR parser duplicates the native path and burns calendar time.
3. **Profiler reimplementation** — building another Nsight/Kineto UI destroys the wedge.
4. **Auto-tune / rewrite too early** — recommendations before correctness-checked variants poison trust.
5. **Schema looseness under pressure** — accepting unknown fields or silent renames will break long-term bisectability.
6. **Pin drift** — plugin loaded into a different Triton/LLVM than it was built against.
7. **Fixture poverty** — one baseline/candidate pair cannot protect identity, classification, or multi-metric edge cases.

## Advice: principles for all future work

1. **Capture remains the product boundary.** New collectors normalize into schema; analysis never scrapes vendor APIs directly.
2. **Prefer adapters over core growth.** Proton, Nsight, ROCprofiler, and framework exporters belong behind import adapters.
3. **Authoritative facts come from parsed MLIR.** Text extraction stays a test/offline fallback.
4. **Every performance number carries mode + provenance.** Refuse to present replayed counters as wall-clock.
5. **Determinism beats convenience.** Canonical JSON, stable IDs, sorted keys, fixed fixtures.
6. **Claims stay weaker than evidence.** UI copy and report titles should say “associated” until a controlled variant exists.
7. **One narrow vertical at a time.** Layout regressions first; only then occupancy, pipeline, or communication.
8. **Stdlib-first core.** Optional deps for adapters and dev tools; never for `make check`.
9. **Document pins next to code.** Triton/LLVM/ABI in one place; fail builds on mismatch.
10. **Bundle the experiment, not just the diff.** Future users need replayable cases more than new chart types.

## Suggested reading order for contributors

1. [architecture.md](architecture.md)
2. [capture-schema.md](capture-schema.md)
3. [experiment-protocol.md](experiment-protocol.md)
4. [research-landscape.md](research-landscape.md)
5. [adr/0001-language-and-boundary.md](adr/0001-language-and-boundary.md)
6. This assessment
7. [roadmap.md](roadmap.md)
8. [future-work-guide.md](future-work-guide.md)
