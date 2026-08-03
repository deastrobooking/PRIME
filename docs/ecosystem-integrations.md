# Ecosystem integration: next steps

**Status:** advisory / proposal — no code changed by this document  
**Last updated:** 2026-08-03  
**Companion docs:** [roadmap.md](roadmap.md), [project-assessment.md](project-assessment.md), [future-work-guide.md](future-work-guide.md), [architecture.md](architecture.md)

## Why this document exists

A request came in to integrate PRIME with a broadly popular "frontier AI stack": PyTorch, TensorFlow, JAX,
scikit-learn, Hugging Face Transformers, LangChain/LlamaIndex, DSPy, Cursor, and FastAPI. That list is a
reasonable snapshot of what AI teams use in general, but PRIME is **not a general AI framework** — it is a
narrow compiler-provenance tool that captures layout facts from Triton-generated TTIR/TTGIR and diffs them
deterministically. Adopting a popular-tools list uncritically would violate the project's own stated
non-goals (see [architecture.md](architecture.md#initial-non-goals) and the anti-roadmap in
[roadmap.md](roadmap.md#anti-roadmap-do-not-schedule-soon)).

So this document does two things instead of just saying yes to everything:

1. **Fit-tests** each suggested tool against PRIME's actual boundary — does it produce or consume Triton/MLIR
   compiler artifacts, or does it sit at a layer where PRIME's "adapter, not core" rule applies?
2. Turns the tools that pass that test into **concrete, scoped, sequenced next steps**, and explicitly defers
   or rejects the ones that don't fit, with reasoning.

The evaluation principle, restated from [future-work-guide.md](future-work-guide.md#1-decision-checklist-before-writing-code):

> Capture remains the product boundary. New collectors normalize into schema; analysis never scrapes vendor
> APIs directly. Prefer adapters over core growth.

## Fit-test results at a glance

| Tool | Produces/consumes Triton MLIR? | Fit | Recommendation |
| --- | --- | --- | --- |
| **PyTorch** (`torch.compile` / Inductor) | Often — Inductor emits Triton kernels for supported GPU graphs | **High** | Build a controlled Triton-dump recipe first |
| **JAX** (`jax-triton`) | Potentially; Pallas' built-in Triton backend is deprecated | **Conditional** | Separate proof after PyTorch, not a near-term adapter |
| **Hugging Face Transformers** | Indirect — a corpus of real kernels/models to regression-test against | **Medium** | Use as fixture/benchmark source, not a runtime dependency |
| **FastAPI** | No — orchestration/serving layer | **Medium** (tooling, not core) | Thin optional CI/dashboard wrapper only |
| **LangChain / LlamaIndex** | No — LLM app orchestration | **Low-Medium** | Optional, gated "explain this report" adapter only, never a fact source |
| **DSPy** | No — prompt optimization | **Low** | Only relevant if/when the LangChain-style explainer ships; optimizes its prompts, not PRIME's facts |
| **Cursor** | No — IDE | **Low** (docs/workflow only) | Contributor-experience note, not a software integration |
| **TensorFlow / XLA** | Sometimes — XLA:GPU uses both native and TritonIR emitters | **Conditional** | Prove an artifact boundary in Phase 5; do not assume current compatibility |
| **scikit-learn** | No — classical ML, no GPU kernel compilation | **None** | No integration point exists; do not add |

The rest of this document expands each row into an actionable plan.

---

## Recommended integrations (do these)

### 1. PyTorch / `torch.compile` (Inductor) adapter — highest priority

**Why this is the single best fit of everything proposed:** `torch.compile`'s Inductor backend is a major
source of production Triton kernels. Triton's documented debugging interface can dump every compilation
stage into a caller-selected directory using `TRITON_KERNEL_DUMP=1` and `TRITON_DUMP_DIR`, while
`TRITON_ALWAYS_COMPILE=1` avoids a cache hit silently skipping the dump. That is a more stable capture
boundary than scraping an implementation-specific cache layout.

**Proposed shape:**

- First build a dependency-free `prime_obs.adapters.triton_dump` module that validates and enumerates a
  fresh dump directory, selects `.ttgir` artifacts explicitly, rejects ambiguous duplicates, and sends each
  artifact through the native observer when version-compatible or the labeled text fallback otherwise.
- Add a documented PyTorch launch recipe that creates a fresh directory, sets the three Triton variables,
  points `TRITON_CACHE_DIR` at an isolated cache, runs a user command in a subprocess, and labels captures
  with `source="torch-inductor"`.
- Use PyTorch's `TORCH_LOGS=output_code` or `TORCH_COMPILE_DEBUG=1` only for human correlation when a run
  emits multiple kernels; do not make PRIME parse generated Python as its fact source.
- Keep PyTorch, Inductor flags, toolkit versions, inputs, and framework configuration in the Phase 2 bundle
  manifest. Store text-vs-native collector class there too until an additive `extractor_class` field exists;
  `source` remains the concrete producer/adapter label. The strict v1 capture metadata does not have
  arbitrary framework fields.

**Why this is safe and on-strategy:** it is purely an adapter that produces standard captures; it adds zero
runtime dependency to the core package (the first recipe can launch a user's environment without importing
`torch`); and it turns PRIME into a regression tool for a major source of real Triton kernels. The target
workflow is verifying that a PyTorch/Inductor/Triton upgrade does not regress layouts for production
kernels.

**Concrete next steps:**

1. Spike: compile a tiny CUDA model under the controlled Triton dump variables and confirm a `.ttgir`
   artifact can be passed to `prime-obs extract` unchanged.
2. Write and unit-test the generic dump-directory adapter without importing PyTorch.
3. Add a PyTorch subprocess recipe and an opt-in GPU integration test. Add a `torch` extra only if a later
   in-process API demonstrably improves kernel-to-artifact correlation.
4. Check in the reduced `.ttgir` result as a GPU-free regression fixture.
5. Document the workflow in `docs/integrations/pytorch.md` once implemented.

**Sequencing:** this slots naturally into **Roadmap Phase 1 (live capture loop)** — it is another way of
getting authoritative IR into PRIME, alongside the native Triton plugin — and feeds **Phase 2 (bundles)**
metadata needs.

### 2. JAX / `jax-triton` — conditional proof, not second priority

JAX 0.11 deprecates Pallas' built-in Triton backend and directs Triton users to the official bindings and
`jax-triton`; Mosaic GPU is now the supported Pallas GPU direction. PRIME should therefore avoid building a
Pallas adapter around a disappearing internal custom-call boundary.

**Recommendation:** after the generic dump adapter and PyTorch recipe are stable, run a separate
`jax-triton` proof under the same controlled dump environment. Schedule an adapter only if it emits the
pinned artifact shape and a real workflow needs it. Do not add `jax` to PRIME merely for parity with
PyTorch.

**Sequencing:** unscheduled Phase 2/5 proof, demand-driven.

### 3. Hugging Face Transformers — as a fixture/benchmark corpus, not a dependency

Transformers models (attention, MoE routing, normalization kernels) are a rich, realistic source of the kinds
of layout conversions PRIME exists to catch — but Transformers itself is a model hub, not something PRIME
needs to link against. The correct integration is indirect:

- Use a small number of well-known Transformers model forward passes (compiled via the PyTorch/Inductor
  adapter above) as **regression corpus fixtures** — e.g., one attention block, one MLP block — to replace
  or supplement the current hand-written `tests/fixtures/layout_*.mlir` pair with something closer to
  production kernels.
- Track these as **integration-tier tests** (require `torch` + `transformers` extras), not part of
  `make check`.
- Do not add `transformers` as a runtime or even optional-extra dependency of `prime-obs` itself; it is a
  *test data source*, invoked only in a fixture-generation script kept outside the installed package (e.g.
  `scripts/generate_hf_fixtures.py`, run manually/periodically, with generated `.ttgir` checked into
  `tests/fixtures/` like any other fixture).

**Sequencing:** Phase 0/1 fixture expansion, dependent on the PyTorch adapter existing first.

### 4. FastAPI — thin optional serving wrapper, explicitly bounded

`prime-obs diff`/`extract`/`validate` are already a clean CLI with stable exit codes and JSON output. A
FastAPI wrapper is reasonable **only** as a thin optional layer for CI dashboards or regression-bot use
cases (e.g., "post a diff summary on every kernel PR"), not as a step toward the telemetry-service non-goal
already ruled out in `architecture.md`.

**Proposed shape (`prime_obs.service`, optional extra `prime-obs[serve]`):**

- A handful of endpoints that call the same pure functions the CLI uses (`compare_captures`,
  `capture_from_json`) — no new business logic in the web layer.
- No persistence, no auth model of its own, no multi-tenant telemetry — if a company wants that, it sits in
  their infrastructure, consuming PRIME's JSON reports as input.
- Ship this only after Phase 2 bundles exist, since a bundle is the natural unit a service would accept and
  return, not ad hoc file paths.

**Sequencing:** Phase 2/3, opportunistic — build only if a real CI/dashboard consumer is waiting.

---

## Conditionally recommended (gate carefully)

### 5. LangChain / LlamaIndex — optional natural-language report explainer, never a fact source

PRIME's deterministic JSON diff is the ground truth. An LLM orchestration layer could turn that JSON into a
readable narrative ("this candidate added a shared-memory layout conversion between the load and the dot"),
which is a legitimate developer-experience improvement — but it is also exactly the kind of feature the
project's own guardrails warn about:

> No recommendation without a stated validation status... no LLM-only advice without structured evidence
> hooks. ([future-work-guide.md](future-work-guide.md#6-hard-no))

**If built, it must:**

- Consume only the already-rendered `report.py` JSON as grounding context (RAG-style, not free generation).
- Never invent facts, metrics, or causal claims not present in the structural diff.
- Be clearly labeled as an optional presentation layer (`prime-obs explain`, a separate optional extra,
  e.g. `prime-obs[explain]`), off by default.
- Always print the underlying deterministic report alongside any generated narrative, never instead of it.
- Carry the same correlation-safe vocabulary already mandated for reports ("associated", "hypothesis," never
  "root cause") — this is a documentation/prompt-design requirement as much as a code requirement.

**Recommendation:** defer until Phase 3 (diagnosis quality) ships the clustering/ranking heuristics described
in `roadmap.md`. An LLM narrator is much more valuable once there's a ranked hypothesis to narrate instead of
a raw list of field-level diffs. Building it earlier just wraps noise in prose.

### 6. DSPy — only relevant as a component of item 5, not standalone

DSPy solves programmatic prompt optimization for LLM pipelines. PRIME has no LLM pipeline today. The only
place DSPy could plug in is tuning the prompts/templates of the optional explainer in item 5, once that
exists. There is no standalone integration to schedule.

**Recommendation:** do not schedule; revisit only as an implementation detail of item 5, and only if prompt
quality becomes a measured problem (e.g., explainer hallucinating or missing key diffs in eval).

---

## Explicitly deferred or rejected

### 7. TensorFlow / XLA — no stable v1 artifact boundary

TensorFlow's compiled path goes through XLA and HLO/StableHLO. XLA:GPU currently mixes native emitters and
TritonIR emitters, but PRIME has not established that XLA exposes the same pinned TTIR/TTGIR artifact
contract as standalone Triton. Forcing an integration now could therefore require a second HLO/StableHLO
extractor or version-specific XLA hooks, diluting focus before the Triton-side story is complete.

**Recommendation:** explicitly out of scope. If demand materializes later, treat it as a genuine **Phase 5
"second producer/backend"** decision (see `roadmap.md`), evaluated with the same bar as a ROCm adapter —
i.e., only after real users are submitting XLA regressions and the Triton-side product is mature. Current
XLA:GPU documentation explicitly shows a mixture of native emitters and TritonIR emitters, so neither
"TensorFlow never uses Triton" nor "all TensorFlow kernels are PRIME-compatible" is a safe assumption.

### 8. scikit-learn — no integration point exists

Scikit-learn is classical ML with no GPU kernel compilation step. There is nothing to capture, no compiler
artifact to diff, and no adapter role it could sensibly fill. Including it in an AI stack list makes sense
generally; it has no relationship to PRIME's problem domain.

**Recommendation:** no action. Do not add.

### 9. Cursor — contributor workflow note, not a software integration

Cursor is an IDE. PRIME cannot "integrate" with it the way it integrates with a framework; the only relevant
action is making the repository pleasant for AI-assisted contribution, which is a documentation/repo-hygiene
concern already served by `CONTRIBUTING.md`, `docs/development.md`, and this documentation set.

**Recommendation:** if desired, add editor-agnostic contributor guidance (e.g., pointing any AI coding
assistant at `docs/architecture.md`, `docs/future-work-guide.md`, and the decision checklist before making
changes). This is a docs task, not an integration, and is not sequenced on the roadmap.

---

## Fit of the Grok/Composer-style frontier stack

The attached frontier-stack research describes a training-and-serving platform, not a library list PRIME
should absorb. Official Composer material supports the broad observations that its stack uses PyTorch, Ray,
asynchronous RL, MoE/MXFP8 kernels, expert parallelism, and large numbers of Firecracker environments. The
self-summarization work is also real, but it is a learned agent behavior rather than a compiler-observability
feature. xAI's public Grok material supports MoE and asynchronous long-horizon RL, while leaving many serving
implementation details undisclosed.

| Frontier component | Relationship to PRIME | Action |
| --- | --- | --- |
| MoE, MXFP8, expert-parallel kernels | Excellent layout-regression workloads | Capture reduced kernels through the PyTorch/Triton dump path |
| vLLM or NVIDIA Dynamo serving | Possible source of Triton kernels and runtime metrics | Add only after the generic dump adapter and bundle format exist |
| Ray rollout orchestration | Run-level provenance and timing source | Keep outside core; import evidence through bundles later |
| Firecracker/microVM environments | Training infrastructure, not GPU IR | Out of scope for PRIME; a sibling runtime may consume captures |
| KV-cache and expert-routing systems | Multi-kernel/distributed research workloads | Defer until the single-kernel story is trusted |
| Self-summarization | Model-training behavior | Out of scope; benchmark token behavior in a model project, not PRIME |
| LLEP, R&Q, MoEShard, PiKV | Candidate research techniques, not required dependencies | Evaluate individually from primary papers and reproducible code before scheduling |

This keeps the useful systems insight: frontier stacks provide demanding kernels and measurements for PRIME
to observe. PRIME does not become the trainer, scheduler, sandbox manager, or inference server.

The word **efficiency** must remain scoped. MoE, low precision, and serving schedulers primarily affect
compute cost or latency/throughput per token. Reward shaping affects output tokens per completed task.
Self-summarization affects compaction tokens inside long trajectories. PRIME must store those as different
metric scopes and must not imply that a kernel fact caused a model-level token result.

### Primary evidence used for this assessment

- [Triton debugging and kernel-dump controls](https://github.com/triton-lang/triton#tips-for-hacking)
- [PyTorch compiler troubleshooting and debug artifacts](https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html)
- [JAX Pallas design and Triton lowering](https://docs.jax.dev/en/latest/pallas/design/design.html)
- [JAX Pallas changelog and Triton-backend deprecation](https://docs.jax.dev/en/latest/pallas/CHANGELOG.html)
- [OpenXLA GPU architecture and TritonIR emitters](https://openxla.org/xla/gpu_architecture)
- [Composer's PyTorch/Ray/MoE training overview](https://cursor.com/blog/composer)
- [Composer 2 technical report](https://cursor.com/resources/Composer2.pdf)
- [Composer self-summarization](https://cursor.com/blog/self-summarization)
- [Grok-1 open release](https://github.com/xai-org/grok-1)
- [Grok 4.5 training overview](https://x.ai/news/grok-4-5)

---

## How this maps onto the existing roadmap

The existing `roadmap.md` phases already have room for this work; nothing here requires new phases, only
concrete tasks within them:

| Roadmap phase | New tasks from this document |
| --- | --- |
| Phase 1 — Live capture loop | Generic Triton-dump adapter; PyTorch/Inductor capture recipe |
| Phase 2 — Bundles + metrics | Metric scope/provenance; HF fixture corpus; consumer-gated FastAPI wrapper |
| Phase 3 — Diagnosis quality | Prerequisite for gating the LangChain/LlamaIndex explainer (item 5) |
| Phase 5 — Second backend | XLA producer/backend spike, only if real demand appears |
| Anti-roadmap (no action) | scikit-learn; Cursor as a "software integration"; DSPy standalone |

## Guardrails carried forward

Every item above must still satisfy the decision checklist already established in
[future-work-guide.md](future-work-guide.md#1-decision-checklist-before-writing-code):

1. Which boundary moves — for everything here, the answer should be "a new optional adapter," never the
   core `models.py`/`analysis.py`/schema.
2. Core `dependencies = []` in `pyproject.toml` stays empty. A subprocess recipe needs no framework extra;
   any later in-process `torch`, `jax`, `fastapi`, or LLM integration belongs under a named optional extra.
3. `make check` stays GPU-free, network-free, and stdlib-only regardless of how many adapters exist.
4. Any narrative/LLM-facing feature stays correlation-safe and always shows the underlying deterministic
   report.
5. Each adapter gets its own fixture(s) before merging, per the existing testing strategy in
   `future-work-guide.md`.

## Summary recommendation

Build, in order: **generic Triton-dump adapter → PyTorch/Inductor recipe → Hugging Face fixture corpus →
evidence bundles**. Run `jax-triton` and FastAPI proofs only when real consumers justify them. Treat **LangChain/
LlamaIndex + DSPy** as a single gated "explain" feature to revisit after Phase 3 diagnosis ranking exists.
Do not integrate **scikit-learn**, do not assume **XLA** artifacts match PRIME without a proof, and treat
**Cursor-the-IDE** as a documentation/workflow note rather than a software integration. Treat Grok/Composer
training and serving components as workloads or sibling systems, not core dependencies.
