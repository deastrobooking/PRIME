# PRIME roadmap

**Status:** living plan (advisory)  
**Last updated:** 2026-08-03  
**Companion docs:** [project-assessment.md](project-assessment.md), [future-work-guide.md](future-work-guide.md)

This roadmap sequences work so PRIME deepens its compiler-grounded regression wedge before expanding surface area. Dates are not commitments; phases are exit-gated.

## North star

> A researcher or kernel engineer can freeze two compiler artifacts, attach honestly labeled measurements, obtain a deterministic layout-aware diff, and publish a self-contained regression bundle that another machine can validate without a GPU for the structural half of the claim.

PRIME does **not** aim to become a general GPU profiler, an autotuner, or a replacement for Triton/Proton/Nsight.

## Phase map

```text
Phase 0   Harden v0.1 contract          (now)
Phase 1   Live capture loop             (next)
Phase 2   Evidence bundles + metrics    (core product)
Phase 3   Diagnosis quality             (analysis depth)
Phase 4   Narrow recommendation         (optional, gated)
Phase 5   Second backend / scale        (demand-driven)
```

```mermaid
flowchart LR
  P0[Phase 0: Contract] --> P1[Phase 1: Live loop]
  P1 --> P2[Phase 2: Bundles]
  P2 --> P3[Phase 3: Diagnosis]
  P3 --> P4[Phase 4: Recommend]
  P2 --> P5[Phase 5: Backends]
  P3 --> P5
```

---

## Phase 0 — Harden the v0.1 contract

**Goal:** Make the current slice boringly reliable.

### Work

- Publish a short **compatibility matrix**: `prime-obs` version × schema version × report version × Triton pin × plugin ABI.
- Add a **CHANGELOG** policy (capture-breaking = major schema; report-only = report version; CLI exit codes frozen unless major package version).
- Continue expanding the GPU-free fixture set beyond the baseline/candidate workflow:
  - identity conversions
  - dynamic dims
  - multi-metric and fact-attached metrics
  - duplicate metric names with different `fact_id` / unit
  - unknown op noise (ensure ignored safely)
- Document text-vs-native **parity expectations** (see future-work guide).
- Keep `make check` stdlib-only; treat Ruff/mypy as required only in stricter contributor environments or optional CI.

### Exit criteria

- [ ] New contributor can explain capture vs report versioning in one paragraph.
- [ ] Fixture set covers each fact kind at least once.
- [ ] No open ambiguity about whether text extraction is authoritative (it is not).

---

## Phase 1 — Live capture loop

**Goal:** Authoritative facts flow from real Triton compiles into the same JSON the Python core already diffs.

### Work

- One **blessed integration recipe** (script or documented make target) that:
  - verifies Triton extension build flags
  - builds `PrimeLayoutFacts`
  - runs `triton-opt` fixture + optional tiny Python `pass_manager` path
  - fails with actionable errors on pin mismatch
- Auto-fill metadata from the integration (compiler version, target when known, artifact hash, stage).
- Preserve `source` as the concrete adapter/artifact label and surface it in diff summaries. Add a separate
  `extractor_class` field in an additive schema revision instead of overloading `source` with two meanings.
- Add a dependency-free **Triton dump-directory adapter** using Triton's documented kernel-dump controls.
- Prove the adapter with a PyTorch/Inductor launch recipe. Treat `jax-triton` as a later demand-gated proof;
  Pallas' built-in Triton backend is deprecated. Framework packages remain outside core dependencies.
- Optional CI job: native plugin on Linux only; allowed to be manual/nightly at first.

### Exit criteria

- [ ] Same reduced IR yields schema-valid captures from native path in the blessed recipe.
- [ ] Diff of two native captures works through existing `prime-obs diff`.
- [ ] README pointer exists to the recipe without requiring readers to reconstruct CMake flags from memory.

### Explicit non-goals this phase

- Full in-process profiler.
- Windows support.
- Automatic Triton upgrade tracking beyond documenting pins.

---

## Phase 2 — Evidence bundles and honest metrics

**Goal:** Turn the experiment protocol into an artifact format and import path.

### Work

#### 2a. Regression bundle layout

Define a versioned directory (or archive) convention, for example:

```text
bundle/
  manifest.json          # versions, hashes, mode flags
  environment.json       # frozen software/hardware inventory
  baseline.prime.json
  candidate.prime.json
  artifacts/             # reduced MLIR / reproducer
  correctness.json       # pass/fail, tolerances, seeds
  timings/               # unprofiled sample arrays
  profiler/              # raw exports + import notes
  reports/               # prime diff json/text
```

CLI shape (illustrative): `prime-obs bundle validate|pack|diff`.

#### 2b. Metric provenance (schema minor if additive)

Additive fields only, e.g.:

- `collection_mode`: `unprofiled` | `activity` | `counter` | `unknown`
- `tool`, `tool_version`, `export_path` or content hash
- `perturbed`: bool (replay/serialization)
- `scope`: `kernel` | `request` | `rollout` | `training_step`, plus aggregation/workload identity
- optional `semantic_name` alias **without** dropping raw vendor name

#### 2c. First profiler adapter

Pick **one** import path (recommend: Nsight Compute CSV/JSON **or** a Proton export—whichever the maintainers actually use weekly). Normalize into metrics with provenance; do not build a UI.

### Exit criteria

- [ ] A bundle can be validated offline without GPU for structural + manifest checks.
- [ ] Diff refuses or loudly warns when comparing incompatible collection modes for the same metric identity.
- [ ] Experiment protocol checklist maps 1:1 to bundle fields.

---

## Phase 3 — Diagnosis quality

**Goal:** Help humans find the first meaningful layout divergence faster—still without claiming causation by default.

### Work

- **Change clustering:** group fact diffs by location proximity, producer/consumer links, and conversion chains.
- **Chain growth detection:** baseline vs candidate count/bytes of `layout_conversion` between load/dot/store boundaries.
- **Ranking heuristics (explainable):** e.g., new shared-memory-classified edges + large `estimated_bytes` + correlated duration delta.
- **Report sections:** “Structural changes”, “Metric movements”, “Hypotheses to test” (checklist), never “Root cause” unless bundle contains a controlled variant result.
- Optional HTML/Markdown renderer that is still deterministic and diffable; JSON remains canonical.

### Exit criteria

- [ ] On the layout fixtures, the top hypothesis points at the added/changed conversion without manual JSON spelunking.
- [ ] Every heuristic has a fixture and a documented false-positive mode.
- [ ] Language in reports remains correlation-safe by default.

---

## Phase 4 — One narrow recommendation (gated)

**Goal:** Only after Phases 2–3, offer a **single** correctness-checked suggestion class.

### Candidate examples (pick one)

- “Candidate introduced an extra `ttg.convert_layout` on path X; test a variant that preserves layout Y.”
- “Shared-memory boundary moved relative to dot; compare a schedule that keeps layout Z.”

### Requirements before any recommendation ships

1. Hypothesis generated from capture diff.
2. User or harness produces a variant artifact.
3. Correctness gate passes.
4. Unprofiled timings show repeated effect.
5. PRIME records the variant linkage in the bundle.

### Exit criteria

- [ ] Recommendation module can be disabled; default report still useful.
- [ ] No recommendation without a stated validation status (`unvalidated` | `correctness_only` | `perf_supported`).
- [ ] Explicit refusal paths when evidence is insufficient.

### Hard no

- General autotuning search.
- Silent IR rewrite in the observer pass (observer stays read-only).
- LLM-only advice without structured evidence hooks.

---

## Phase 5 — Second backend and scale (demand-driven)

**Goal:** Extend only where users already produce artifacts.

### Possible tracks (priority by demonstrated demand)

| Track | When to start | Notes |
| --- | --- | --- |
| ROCm / ROCprofiler adapter | AMD users submitting bundles | Metrics adapter first; facts still from Triton MLIR if applicable |
| Distributed / multi-kernel | Single-kernel layout story is trusted | NCCL/Kineto correlation is a different product slice |
| Resident collector (maybe Rust) | Throughput/isolation measured | Same capture schema; see ADR 0001 and [ADR 0002](adr/0002-distributed-runtime-boundary.md) |
| Mojo or other DSLs | Public stable extension model | Observe only until then |
| Multi-node traces | Explicitly out of early scope | Do not sneak in via timeline viewers |

### Exit criteria for any track

- [ ] Adapter produces schema-valid captures or metric enrichment only.
- [ ] Pins and perturbation semantics documented.
- [ ] At least one real user workflow is faster than hand-diffing IR.

---

## Release and versioning roadmap

| Milestone | Package | Schema | Meaning |
| --- | --- | --- | --- |
| Current | `0.1.x` | `1.0.0` | Alpha; text path + optional native |
| Bundle-ready | `0.2.x` | `1.1.0` if additive metrics/manifest | Offline bundle validate + one adapter |
| Diagnosis | `0.3.x` | schema stable if possible | Ranked hypotheses |
| First recommendation | `0.4.x` or `1.0.0` | depends on claim strength | Only with validation gates |
| Multi-backend | `1.x` | adapters versioned independently | Core stays boring |

Graduation to **1.0.0** should require: stable schema policy, native pin story, bundle format, and documented experiment protocol enforcement—not feature count.

---

## Priority stack (if capacity is tiny)

If only a few weeks of effort exist:

1. Native binary verification + explicit store fixture (Phase 0)
2. Blessed native smoke recipe (Phase 1)
3. Generic Triton dump adapter + PyTorch proof (Phase 1)
4. Bundle manifest + validate (Phase 2a)
5. Metric `collection_mode` fields (Phase 2b)
6. Stop—resist rewrite and UI work

## Anti-roadmap (do not schedule soon)

- Web service / multi-tenant telemetry
- Replacing Nsight Compute UI
- Full MLIR text parser
- Unbounded fact kinds without schema review
- Training a model on captures before deterministic baselines exist
- Cross-vendor “AI performance copilot” positioning

## Related documents

- [architecture.md](architecture.md) — component boundaries
- [capture-schema.md](capture-schema.md) — schema compatibility policy
- [experiment-protocol.md](experiment-protocol.md) — causal claim bar
- [development.md](development.md) — local engineering rules
- [research-landscape.md](research-landscape.md) — why the wedge exists
- [project-assessment.md](project-assessment.md) — review findings
- [future-work-guide.md](future-work-guide.md) — how to implement roadmap items safely
- [todo.md](todo.md) — ordered execution queue and completion state
- [ecosystem-integrations.md](ecosystem-integrations.md) — framework/frontier-stack fit assessment
- [distributed-runtime-plan.md](distributed-runtime-plan.md) — the FORGE sibling runtime and what it needs from this roadmap
