# ADR 0002: Rust distributed runtime is a sibling project that consumes the capture schema

- Status: proposed
- Date: 2026-08-03
- Supersedes: nothing
- Amends: [ADR 0001](0001-language-and-boundary.md) (the "reconsider Rust" clause)

## Context

A proposal arrived to build a distributed AI worker network in Rust (Candle-based inference on
volunteer CPUs and consumer GPUs, a central orchestrator, redundant verification, dynamic weight
paging, WebAssembly distribution, and specialist model distillation) and to host it inside PRIME.

PRIME's stated product boundary is a versioned, deterministic **capture**: layout facts extracted
from Triton-generated MLIR, plus honestly labeled metrics, plus a structural diff. Its non-goals
(see [architecture.md](../architecture.md#initial-non-goals)) already exclude operating a service.
Its anti-roadmap already excludes multi-tenant telemetry and cross-vendor copilot positioning.

Building an inference network inside `prime-obs` would:

- put a network service, a scheduler, a ledger, and model weights behind a package whose core
  `dependencies` list is deliberately empty;
- make `make check` depend on things it currently refuses to depend on (network, GPU, third-party
  runtime packages);
- couple the capture schema's release cadence to a product with completely different compatibility
  pressures.

At the same time, ADR 0001 explicitly left a door open:

> Reconsider Rust for a resident collector only after throughput or isolation requirements are
> measured.

A heterogeneous worker fleet supplies exactly that measured requirement, and adds a second one that
ADR 0001 did not anticipate: **cross-backend numerical determinism has to be established before any
untrusted worker's output can be checked.** That is a compiler-provenance problem, which is PRIME's
actual competence.

## Decision

1. The distributed runtime is a **separate Rust workspace, a sibling of PRIME** under
   `ECOSYSTEM/`, alongside `Oneiroi` and `VIDEOCASTLE`. Working name: **FORGE**. It is not a
   subdirectory of PRIME and does not ship inside the `prime-obs` distribution.

2. The **capture remains the boundary**, unchanged in kind. FORGE consumes and produces PRIME
   captures; it never reaches into `models.py`, `analysis.py`, or the C++ observer.

3. PRIME gains one new *concept* — a **conformance capture**: a capture taken for a specific
   (model, kernel set, device class) triple that serves as the determinism contract a worker must
   satisfy. This is a usage convention plus additive metadata, not a new schema kind.

4. PRIME may take **additive schema 1.1.0 fields** to describe runtime provenance
   (`device_class`, `runtime_backend`, `determinism_class`, and the already-planned
   `collection_mode` / `extractor_class`). Additive-optional means minor version, per
   [future-work-guide.md](../future-work-guide.md#rules).

5. `prime-obs` acquires **no** dependency on FORGE, no network code, no scheduler, and no ledger.
   `make check` stays GPU-free, network-free, and stdlib-only.

6. FORGE's own verification claims inherit PRIME's evidence discipline: a worker result is
   "accepted" or "unverified," never "correct," unless a stated policy produced the acceptance.

## Consequences

- PRIME's wedge is unchanged and its roadmap Phases 0–3 stay the critical path. FORGE cannot use
  the determinism registry before PRIME's capture contract and bundle format are hardened, which is
  a feature: it enforces sequencing rather than allowing the network to ship on vibes.
- ADR 0001's C++-at-the-compiler-boundary decision stands. FORGE's Rust does not replace the Triton
  observer; it lives at the runtime/orchestration boundary, one layer above.
- A second consumer of the capture schema creates real compatibility pressure. That is desirable —
  it is the forcing function for the compatibility matrix that Phase 0 already owes.
- If FORGE is abandoned, PRIME loses nothing but a few optional metadata fields.
- Reversal cost is low while this ADR holds. It becomes high the moment runtime code lands inside
  `src/prime_obs/`, which is the specific outcome this ADR exists to prevent.

## Alternatives considered

**Build it inside PRIME.** Rejected: violates the stated non-goals, breaks the stdlib-only core,
and couples two incompatible release cadences.

**Build it with no relationship to PRIME.** Rejected: it would then have to solve cross-backend
result verification with output-similarity heuristics, which are gameable and which the original
proposal already identified as its hardest unsolved problem.

**Wait until PRIME reaches 1.0.0.** Rejected as too strict. FORGE Phases R0–R1 (single-node
inference, trusted-fleet orchestration) have no PRIME dependency at all and can proceed in
parallel. Only the verification tier (R2 onward) is gated on PRIME's contract work.
