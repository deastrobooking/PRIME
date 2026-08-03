# PRIME execution backlog

**Status:** active execution queue  
**Last updated:** 2026-08-03  
**Strategy:** [roadmap.md](roadmap.md)  
**Integration rationale:** [ecosystem-integrations.md](ecosystem-integrations.md)

This is the short operational list. The roadmap explains why phases exist; this file records the next
reviewable increments. Work is ordered by dependency, not excitement.

## Completed foundation

- [x] Define immutable schema `1.0.0` models and strict canonical JSON.
- [x] Build the bounded TTIR/TTGIR text extractor for layout, load/store, dot, and reduction fact kinds.
- [x] Build deterministic structural comparison, fact-scoped metric alignment, and text/JSON reports.
- [x] Ship `extract`, `validate`, and `diff` CLI commands with stable error handling.
- [x] Add the read-only C++ Triton plugin and pin its expected plugin ABI/toolchain boundary.
- [x] Align text/native tensor and memory-descriptor layout semantics, including aliases and descriptor
  memory-space/mutability/allocation-shape evidence.
- [x] Add GPU-free unit, contract, CLI, parser, and comparison tests.
- [x] Record the C++/Python language decision; defer Rust and Mojo until a measured boundary needs them.

The native plugin implementation is source-reviewed, but it is **not yet binary-verified** against the
pinned Triton/LLVM build on this macOS workspace. That is the first release gate below.

## Now — close Phase 0 and prove the live boundary

Complete these in order:

- [ ] **P0.1 — Native Linux verification:** build pinned Triton with extension support, compile
  `PrimeLayoutFacts`, and run the CTest fixture including tensor and `MemDescType` layout facts.
- [ ] **P0.2 — Native parity artifact:** check in an actual emitted capture, validate it with Python, and
  prove an A/B descriptor-layout change produces a structural diff.
- [x] **P0.3 — Fixture completeness:** add an explicit store fixture/test so every v1 fact kind is covered
  by a focused GPU-free unit test, not only corpus smoke testing.
- [ ] **P0.4 — Compatibility contract:** publish package/schema/report/Triton/plugin-ABI matrix and add a
  changelog policy.
- [ ] **P0.5 — Blessed native recipe:** add one documented command or script that checks pins, configures,
  builds, runs, and reports actionable failures.

### Phase 0 exit gate

- [ ] A clean Linux environment can follow one recipe and produce a schema-valid native capture.
- [ ] Python 3.9, 3.11, and 3.13 core CI remains GPU-free and dependency-free.
- [ ] Native and text paths agree on operation/kind and shaped-type semantic payloads for the shared fixture
  subset; native-only `prime.*` evidence remains explicitly allowed.

## Next — Phase 1 framework capture

- [ ] **P1.1 — Generic Triton dump adapter:** implement a dependency-free adapter that enumerates a fresh
  `TRITON_DUMP_DIR`, selects `.ttgir` artifacts, rejects ambiguity, hashes exact bytes, and emits one capture
  per dumped Triton kernel.
- [ ] **P1.2 — PyTorch/Inductor proof:** under `TRITON_ALWAYS_COMPILE=1`, `TRITON_KERNEL_DUMP=1`, and a fresh
  `TRITON_DUMP_DIR` plus isolated `TRITON_CACHE_DIR`, compile a tiny CUDA workload and pass the dumped TTGIR
  through the native observer when compatible or the explicitly labeled text fallback otherwise.
- [ ] **P1.3 — PyTorch recipe:** launch a user command in a subprocess with controlled dump variables; keep
  PyTorch out of core dependencies, record known external/CUTLASS/cuBLAS kernels as uncovered rather than
  silently treating them as Triton, and put run configuration plus extractor class in the future bundle
  manifest without overloading `CaptureMetadata.source`.
- [ ] **P1.4 — Production-shaped fixtures:** reduce and check in one attention kernel and one MoE/MXFP8-like
  kernel captured through the recipe. Fixture generation may use Transformers; installed PRIME must not.
- [ ] **P1.5 — `jax-triton` proof (demand-gated):** only after P1.1–P1.3, verify the external `jax-triton`
  path produces an artifact consumable by the same adapter. Do not target Pallas' deprecated Triton backend.
- [ ] **P1.6 — Optional native CI:** run the pinned plugin integration on Linux manually/nightly before
  making it a required check.

## Then — Phase 2 evidence bundles and metrics

- [ ] Version an offline regression-bundle manifest and implement `bundle validate` first.
- [ ] Add metric provenance (`collection_mode`, tool/version, perturbation status, raw export hash).
- [ ] Add explicit metric scope (`kernel`, `request`, `rollout`, `training_step`), aggregation, and workload
  identity so task-level token counts cannot be confused with kernel-level measurements.
- [ ] Import one profiler format used in real experiments: choose Proton or Nsight Compute from actual
  weekly use, not popularity.
- [ ] Implement bundle diff/pack only after validation semantics are frozen.
- [ ] Consider a thin FastAPI wrapper only when a real bundle consumer needs it; no persistence or telemetry
  service belongs in PRIME.

## Later — diagnosis before recommendation

- [ ] Cluster conversion chains and producer/consumer-local changes.
- [ ] Rank explainable hypotheses using structural evidence plus honestly comparable metrics.
- [ ] Record false-positive modes in fixtures.
- [ ] Add one correctness-gated recommendation class only after bundle and diagnosis exit criteria pass.
- [ ] Consider an optional LLM narrator only as a presentation layer over deterministic ranked evidence.

## Frontier-stack research lane

These tasks use the Grok/Composer-style stack as a workload source without expanding PRIME into a training
or serving platform:

- [ ] Capture and diff a reduced MoE/expert-routing kernel through the PyTorch recipe.
- [ ] Attach external serving measurements to a vLLM or Dynamo kernel bundle after metric provenance exists.
- [ ] Define multi-kernel correlation requirements from evidence before adding distributed facts or traces.
- [ ] Revisit an XLA/TritonIR producer only when a stable artifact-export path and real user case are both
  available.

Do **not** put an RL trainer, Ray scheduler, Firecracker manager, model-serving runtime, KV-cache service, or
expert-routing control plane in `prime-obs`. Those are workloads or sibling projects. Self-summarization is
a model-training experiment, not a PRIME feature.

## Language guardrail

- **C++:** compiler-native Triton/MLIR observation only.
- **Python:** schema, analysis, CLI, experiments, and framework adapters.
- **Rust:** a sibling runtime or future resident collector only after throughput/isolation measurements.
- **Mojo:** an observed workload only after its public compiler extension boundary is stable.

## Definition of done for every backlog item

An item is complete only when it has a bounded interface, deterministic fixture, failure-path test,
documentation, and verification command. GPU-dependent generation must leave behind a reduced GPU-free
fixture for the core suite.
