# Future work guide

**Audience:** contributors extending PRIME  
**Last updated:** 2026-08-03  
**Use with:** [roadmap.md](roadmap.md), [project-assessment.md](project-assessment.md), [architecture.md](architecture.md)

This guide turns roadmap phases into concrete engineering practice. Prefer small, fixture-backed changes at the correct boundary.

## 1. Decision checklist before writing code

Answer these in the PR description:

1. **Which boundary moves?** extractor · schema · comparison · report · CLI · native plugin · profiler adapter · docs-only  
2. **Does this preserve capture immutability and canonical JSON?**  
3. **Can `make check` stay GPU-free and stdlib-only?**  
4. **Is the claim correlation-safe?**  
5. **What fixture proves it?**  
6. **What is explicitly out of scope for this change?**

If a change spans more than two boundaries, split the PR.

## 2. Working on the capture schema

### Rules

- Additive optional fields → minor schema version (`1.0.0` → `1.1.0`).
- Remove/rename/change meaning → major schema version.
- Readers must reject unsupported major versions (already the policy).
- Update in lockstep:
  - `src/prime_obs/models.py` (`SCHEMA_VERSION`, validators)
  - `src/prime_obs/serialization.py` (exact keys / optional keys policy)
  - `docs/capture-schema.md`
  - Python tests
  - `cpp/lib/LayoutFactsPass.cpp` (`kSchemaVersion` and JSON shape)
  - at least one dual-path fixture note

### Recommended near-term additive fields

Only when a real importer needs them:

| Field area | Examples | Why |
| --- | --- | --- |
| Metric provenance | `collection_mode`, `tool`, `perturbed` | Stop mixing wall-clock with replayed counters |
| Capture quality | `extractor_class`, `confidence` | Distinguish text vs native |
| Bundle linkage | `bundle_id`, `role=baseline\|candidate\|variant` | Evidence packaging |
| Environment ref | hash of environment manifest | Reproducibility |

Avoid inventing a large metrics ontology. Keep vendor names; attach aliases separately.

### Anti-patterns

- Silent acceptance of unknown JSON fields in strict mode.
- Renaming `kernel.duration_ns` to a “friendly” name in the core.
- Encoding presentation strings into the capture.

## 3. Working on extractors

### Text extractor (`src/prime_obs/mlir.py`)

**Role:** fixtures, offline triage, no-LLVM environments.

Do:

- Add ops only with a reduced fixture and kind mapping.
- Keep comments/string handling conservative.
- Prefer under-parse (skip) over wrong types.

Do not:

- Grow toward a general MLIR parser.
- Emit strong layout classifications you cannot prove from text.
- Diverge fact_id conventions from `models.deterministic_fact_id`.

### Native observer (`cpp/`)

**Role:** authoritative layout facts.

Do:

- Keep the pass read-only (`markAllAnalysesPreserved`, no mutation APIs).
- Pin Triton/LLVM; fail CMake on ABI mismatch.
- Preserve attribute determinism (sorted prints, stable ordinals).
- Document classification limits in pass comments and `cpp/README.md`.

Do not:

- Write metrics from guessed timings inside the pass.
- Depend on a GPU.
- Load against a different libtriton than you compiled with.

### Parity matrix (maintain this table as ops grow)

Copy into PRs when extractor behavior changes:

| Operation | Kind | Text extracts? | Native extracts? | Text classification | Native classification | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `ttg.convert_layout` | layout_conversion | yes | yes | unknown | unknown / refined when possible | primary wedge |
| `tt.trans` / reshape / … | layout_conversion | yes | yes | register_only | register_only | syntactic view operations |
| `tt.load` / stores / local_* | load/store | yes | yes | shared_memory for local_* | shared_memory for local_* | tensor memory remains unclassified |
| `tt.dot` / scaled / wgmma | dot | yes | yes | n/a | n/a | |
| `tt.reduce` / `tt.scan` | reduction | yes | yes | n/a | n/a | |
| everything else | — | no | no | — | — | must not crash |

**Policy:** analysis may compare captures from different sources, but causal write-ups must state extractor class. Prefer native vs native for compiler regressions.

Parity does not mean byte-identical facts or identical whole-fact fingerprints. It means the shared subset
agrees on operation/kind, shaped-type semantic payloads, supported classifications, and estimates when the
text syntax exposes enough type information. Native-only `prime.*` producer/consumer and IR-location
attributes are intentionally richer evidence.

## 4. Working on comparison and reports

### Comparison (`analysis.py`)

Keep pure: captures in → `CaptureDiff` out.

Safe extensions:

- Additional field-level paths already covered by semantic payload.
- Stable sort tweaks with golden tests.
- Optional comparison policies (e.g., ignore metrics with mismatched `collection_mode`) as **explicit flags**, defaulting to current strict behavior.

Unsafe extensions:

- I/O, profiling, or network calls.
- Heuristic ranking inside `compare_captures` (put ranking in a higher layer so structural diff stays auditable).

### Reports (`report.py`)

- JSON report remains the machine API; bump `REPORT_VERSION` on breaking report shape changes.
- Text output is for humans; do not let text become the only carrier of a new field.
- Prefer new sections over overloading “changed”.
- Default vocabulary: *added/removed/changed*, *delta*, *associated*, *hypothesis*—not *root cause*.

### Suggested later report features

1. Summary line including source classes and schema versions.  
2. “First structural divergence” pointer (ordinal/location).  
3. Conversion-chain count baseline → candidate.  
4. Experiment-protocol checklist stubs (filled when bundle present).  

## 5. Working on the CLI

Current commands: `extract`, `validate`, `diff`.

### Extension patterns

| Need | Prefer |
| --- | --- |
| New analysis view | `diff --format` or `report` subcommand consuming captures |
| Pack evidence | `bundle` subcommand family |
| Import profiler | `import-metrics` writing a new capture or side-car merge tool |
| Native drive | thin wrapper script outside core, or `collect` that shells to documented recipe |

Preserve exit codes:

| Code | Meaning |
| --- | --- |
| 0 | success / equal |
| 1 | different or invalid |
| 2 | usage |
| 3 | processing / I/O |

Do not reuse exit code 1 for “could not run profiler.”

## 6. Profiler adapters

### Design template

```text
vendor export → parse → Metric[] + provenance → merge into Capture copy → serialize
```

Rules from architecture:

- Activity/timeline vs deep counters are different modes.
- Never treat counter-replay wall times as ordinary runtime.
- Retain original metric names.
- Record tool versions in metadata or metric provenance.
- Adapter code may use optional dependencies; core install stays empty `dependencies = []`.

### First adapter selection criteria

1. Maintainer can run it weekly.  
2. Stable-enough export format.  
3. Maps cleanly to numeric metrics (not a full trace viewer).  
4. Can mark perturbation accurately.

### Merge semantics

Define whether import:

- **replaces** metrics,
- **appends** metrics,
- or creates a **child capture** linked by id.

Recommend append-only with duplicate identity detection (name + fact_id + unit + mode).

## 7. Regression bundles

Implement bundles as a **manifest + files** convention before any server.

### Minimum `manifest.json` ideas

- `bundle_version`
- `created_at`
- `prime_obs_version`
- `schema_version`
- `roles`: paths for baseline/candidate/variant captures
- `protocol_steps`: booleans or nested results for correctness, unprofiled timings, profiler mode
- content hashes for every payload file

### Validation levels

1. **Structural:** files exist, JSON decodes, hashes match.  
2. **Semantic:** captures validate; schema compatible; kernel/target warnings if mismatched.  
3. **Claim:** optional strict mode requiring correctness + unprofiled samples before allowing “perf_supported” labels.

GPU must not be required for levels 1–2.

## 8. Native plugin operations

### When adding an operation

1. Add to C++ `describeOperation`.  
2. Add to Python `_OPERATION_KINDS` if text should see it.  
3. Add reduced MLIR fixture snippets.  
4. Update parity matrix.  
5. Note classification confidence.

### Build/test discipline

- Never “just use system LLVM.”
- Keep the `triton-opt` lit-style/CTest path GPU-free.
- Record exact commits in `cpp/README.md` when bumping pins.
- Prefer one supported pin in CI; document experimental `main` separately.

### Python insertion path

Preserve dual support notes for Triton 3.7 `TRITON_PLUGIN_PATHS` vs newer `extend_with`, or deliberately drop 3.7 with a version bump and migration note.

## 9. Testing strategy

### Always (merge gate)

- `make check` (compileall + unittest)
- Fixtures under `tests/fixtures/`
- No network, no GPU, no third-party runtime deps

### Should add soon

- Serialization reject cases for each new field
- Diff tests for metric provenance mismatches
- Report golden snippets for JSON stability
- CLI tests for new subcommands

### Optional / nightly

- Native plugin CTest
- Pin-bump canary against Triton `main` (allowed to fail noisily)

### Integration (human or labeled job)

- Real kernel + correctness + timings per experiment protocol
- Store bundles as artifacts, not as required git blobs

## 10. Performance claims and UX copy

Before any user-facing string that implies cause:

1. Environment frozen and recorded.  
2. Correctness checked.  
3. Unprofiled timing distribution retained.  
4. Profiler mode labeled.  
5. Controlled variant or explicit “unvalidated hypothesis” tag.

Single-number profiles are insufficient (see `CONTRIBUTING.md`).

## 11. Documentation maintenance

| When you change… | Update… |
| --- | --- |
| Schema fields | `capture-schema.md`, models, serialization, C++ |
| Architecture boundary | `architecture.md` + maybe new ADR |
| Supported Triton pin | `cpp/README.md`, compatibility matrix |
| Experiment expectations | `experiment-protocol.md`, bundle docs |
| Roadmap reality | `roadmap.md` exit checkboxes / dates |
| A rejected alternative | new ADR under `docs/adr/` |

New ADRs should be numbered `0002-…` onward with status, context, decision, consequences.

## 12. Suggested first contribution themes

Good first issues:

1. Extra MLIR fixtures for each fact kind.  
2. Diff warning when `metadata.source` classes differ.  
3. `prime-obs diff` summary line with schema/report versions.  
4. Manifest schema draft + validate-only CLI.  
5. Documented shell script for native smoke build.  
6. Metric `--collection-mode` on extract (if schema additive change approved).

Poor first issues:

1. HTML dashboard.  
2. Autotuner.  
3. Full dialect coverage without fixtures.  
4. Replacing the text extractor with pybind of entire MLIR.

## 13. Long-range technical bets (revisit, do not pre-build)

| Bet | Revisit when |
| --- | --- |
| Rust resident collector | Measured overhead/isolation need; capture schema stable |
| Lowering-level correlation (TTGIR → LLVM/SASS) | Layout hypotheses wrong too often at TTGIR alone |
| Distributed causal tracing | Single-kernel story trusted; real multi-GPU users |
| Mojo observation | Public extension hooks exist |
| Learned ranking of diffs | Large labeled bundle corpus exists |

Until then, invest in **determinism, bundles, and one honest adapter**.

## 14. Definition of done for a feature PR

- [ ] Fixture or tests updated  
- [ ] `make check` passes  
- [ ] Schema/report versions bumped if needed  
- [ ] Docs touched for user-visible behavior  
- [ ] Native path updated or explicitly N/A  
- [ ] Claim language reviewed for overreach  
- [ ] CHANGELOG entry (once CHANGELOG exists)  

## 15. Quick reference: where code should go

| Idea | Home |
| --- | --- |
| New fact field | `models.py` + serialization + C++ + schema doc |
| New op name | `mlir.py` + `LayoutFactsPass.cpp` + fixture |
| New diff rule | `analysis.py` + tests; ranking in separate module later |
| Pretty output | `report.py` / CLI only |
| Nsight import | `prime_obs/adapters/nsight.py` (new) optional extra |
| Bundle format | `prime_obs/bundle.py` (new) + docs |
| Rewrite IR | **not in observer**; separate experimental tool only after Phase 4 gates |

---

PRIME’s advantage is not more data—it is **reviewable, versioned, compiler-grounded evidence**. Future work that weakens that property is a regression even if it adds features.
