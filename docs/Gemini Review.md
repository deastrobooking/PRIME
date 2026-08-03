# PRIME Gemini Code Review & Audit

**Date:** 2026-08-03  
**Auditor:** Gemini 3.6 Flash (via GitHub Copilot)  
**Target:** Performance Regression and IR Measurement Engine (PRIME)  
**Scope:** Architecture, Python Core ([src/prime_obs/](src/prime_obs)), C++ Triton Plugin ([cpp/lib/ LayoutFactsPass.cpp](cpp/lib/LayoutFactsPass.cpp)), Test Coverage ([tests/](tests)), and Documentation ([docs/](docs))

---

## 1. Executive Summary

PRIME is an exceptionally well-designed alpha research tool. It targets a clear, underserved niche in compiler engineering and kernel optimization: **compiler-grounded, layout-aware performance regression diagnosis**.

### Key Strengths
- **Principled Wedge:** Focuses on layout conversions in Triton TTIR/TTGIR rather than attempting to build another generic profiler or automated kernel rewriter.
- **Architectural Isolation:** Clean separation between data models ([src/prime_obs/models.py](src/prime_obs/models.py)), serialization ([src/prime_obs/serialization.py](src/prime_obs/serialization.py)), MLIR extraction ([src/prime_obs/mlir.py](src/prime_obs/mlir.py)), structural comparison ([src/prime_obs/analysis.py](src/prime_obs/analysis.py)), and presentation ([src/prime_obs/report.py](src/prime_obs/report.py)).
- **Zero-Dependency Python Core:** The core analysis and extraction pipeline runs entirely on Python 3.9+ standard library, guaranteeing portable, GPU-free execution in CI environments.
- **Robust Determinism:** Strict canonical JSON formatting, frozen dataclasses, and deterministic 24-character hex fingerprints ensure exact reproducibility.

---

## 2. Component-by-Component Technical Audit

### 2.1 Python Domain & Models ([src/prime_obs/models.py](src/prime_obs/models.py))
- **Audit Findings:**
  - Excellent use of immutable `@dataclass(frozen=True)` across [SourceLocation](src/prime_obs/models.py#L125), [TensorType](src/prime_obs/models.py#L149), [Attribute](src/prime_obs/models.py#L204), and [LayoutFact](src/prime_obs/models.py#L243).
  - Fingerprinting ([stable_fingerprint](src/prime_obs/models.py#L80)) leverages standard SHA-256 over canonical JSON. Truncating to 24 hex characters provides $2^{96}$ collision resistance, which is more than sufficient for kernel IR scopes.
  - Type validations in `__post_init__` enforce non-empty strings, positive integers, and valid RFC 3339 timestamps.

### 2.2 Serialization Layer ([src/prime_obs/serialization.py](src/prime_obs/serialization.py))
- **Audit Findings:**
  - Strict schema validation in [serialization.py](src/prime_obs/serialization.py) correctly rejects unknown fields and unsupported major schema versions (`1.0.0`).
  - Custom JSON decoder handles duplicate key detection and non-finite number rejection (`NaN`, `Infinity`).

### 2.3 Bounded MLIR Text Parser ([src/prime_obs/mlir.py](src/prime_obs/mlir.py))
- **Audit Findings:**
  - Serves its intended purpose as a lightweight, offline fallback when LLVM/Triton C++ bindings are absent.
  - Smart comment stripper ([_remove_comments](src/prime_obs/mlir.py#L70)) preserves character offsets for line/column accuracy while stripping line (`//`) and block (`/* ... */`) comments safely without exponential regex backtracking.
  - **Limitation:** Ingesting multi-megabyte MLIR modules loads the entire text string into memory and performs line-by-line regex scanning. For extreme compiler dumps (e.g., unrolled fusion kernels > 50MB), memory allocation and GC overhead could be reduced by streaming chunked readers.

### 2.4 Structural Analysis & Diffing ([src/prime_obs/analysis.py](src/prime_obs/analysis.py))
- **Audit Findings:**
  - Comparison logic in [compare_captures](src/prime_obs/analysis.py#L420) pairs facts by semantic identity (`identity_key()`), distinguishing structural additions, removals, and field-level changes.
  - Distinguishes missing fields from `null` values via [FieldValue](src/prime_obs/analysis.py#L32).
  - Refuses comparison across incompatible capture origins or schema mismatches.

### 2.5 C++ Native Triton Observer ([cpp/lib/LayoutFactsPass.cpp](cpp/lib/LayoutFactsPass.cpp))
- **Audit Findings:**
  - Implements Triton's out-of-tree plugin ABI (version 2) cleanly via [Plugin.cpp](cpp/lib/Plugin.cpp).
  - Uses `llvm::json` to construct identical canonical JSON schemas as the Python model.
  - Calls `markAllAnalysesPreserved()` and performs zero IR mutations.
  - **Limitation:** Operation classification in [describeOperation](cpp/lib/LayoutFactsPass.cpp#L35) relies on C++ string comparison against string literals (e.g. `name == "ttg.convert_layout"`) rather than MLIR Dialect RTTI or OpTraits casting (`isa<triton::gpu::ConvertLayoutOp>(op)`). While string matching keeps header dependencies minimal, leveraging MLIR Op interfaces would enable richer layout classification.

---

## 3. High-Leverage Improvement Recommendations

```mermaid
flowchart TD
    A[PRIME Core Improvement Goals] --> B[1. Robustness & Scale]
    A --> C[2. Ecosystem Integrations]
    A --> D[3. Developer Experience]

    B --> B1[Stream-based MLIR text parsing]
    B --> B2[C++ MLIR Dialect Op Casting]
    
    C --> C1[PyTorch Inductor Cache Adapter]
    C --> C2[JAX Pallas Cache Adapter]
    C --> C3[Structured Regression Bundles]

    D --> D1[Automated Native Build Smoke Script]
    D --> D2[Diagnostic Hypothesis Ranking]
```

### Recommendation 1: PyTorch Inductor & Triton Cache Discovery Adapter
- **Context:** Most production Triton kernels are generated automatically via `torch.compile` (Inductor).
- **Action:** Create `prime_obs.adapters.torch_inductor` to inspect `TRITON_CACHE_DIR` (default `~/.triton/cache`). Inductor dumps `.ttgir` files directly into this cache directory.
- **Benefit:** Allows PRIME to capture live PyTorch model regressions automatically without requiring manual MLIR file extraction.

### Recommendation 2: C++ Native Pass Refinement via Dialect RTTI
- **Context:** [cpp/lib/LayoutFactsPass.cpp](cpp/lib/LayoutFactsPass.cpp#L35) checks operation names using string comparison.
- **Action:** When building against full Triton headers, conditionally enable `isa<triton::gpu::ConvertLayoutOp>` and inspect specific layout attributes (e.g., `BlockedEncodingAttr`, `SliceEncodingAttr`, `SharedEncodingAttr`).
- **Benefit:** Enables native passes to upgrade `layout_conversion` classification from `unknown` to `warp_shuffle`, `register_only`, or `shared_memory` authoritatively.

### Recommendation 3: First-Class Regression Bundle Packaging
- **Context:** The experiment protocol ([docs/experiment-protocol.md](docs/experiment-protocol.md)) specifies packaging evidence into a bundle, but no CLI tool exists for this.
- **Action:** Implement `prime-obs bundle create` and `prime-obs bundle validate` subcommands.
- **Bundle Format:**
  ```text
  regression_bundle/
    manifest.json
    baseline.prime.json
    candidate.prime.json
    reproducer.mlir
    timings.json
  ```
- **Benefit:** Enables one-command reproducibility and sharing across kernel development teams.

### Recommendation 4: Explanatory Hypothesis Ranking
- **Context:** [src/prime_obs/analysis.py](src/prime_obs/analysis.py) outputs raw added/removed/changed facts and metric deltas.
- **Action:** Add a lightweight ranking pass in [src/prime_obs/report.py](src/prime_obs/report.py) that flags high-impact conversion changes (e.g., conversions introducing shared memory transfers near `tt.dot` operations accompanied by latency increases).
- **Benefit:** Reduces manual report triage time for performance engineers.

---

## 4. Summary Matrix of Improvements

| Priority | Improvement Area | Target Location | Description |
| --- | --- | --- | --- |
| **P0** | Triton Cache Adapter | `src/prime_obs/adapters/triton_cache.py` | Automatically extract `.ttgir` from `TRITON_CACHE_DIR` for `torch.compile` runs. |
| **P0** | Native Dialect Casting | [cpp/lib/LayoutFactsPass.cpp](cpp/lib/LayoutFactsPass.cpp#L35) | Upgrade C++ pass to cast MLIR Ops to Triton GPU dialect types for stronger layout classification. |
| **P1** | Bundle CLI Tooling | `src/prime_obs/bundle.py` | Add CLI command to create and validate deterministic regression bundle directories. |
| **P1** | Memory-Efficient Parsing | [src/prime_obs/mlir.py](src/prime_obs/mlir.py#L100) | Stream large MLIR text files in line chunks to reduce memory overhead on >50MB compiler dumps. |
| **P2** | Diagnostic Hypothesis Ranking | [src/prime_obs/report.py](src/prime_obs/report.py) | Highlight layout changes located on critical data paths prior to `tt.dot` or `tt.reduce`. |

---

## 5. Conclusion

PRIME has a rock-solid foundation. Its strict adherence to canonical data models, GPU-free core testing, and evidence-grounded methodology make it an ideal engine for compiler regression tracking. Executing the recommended PyTorch cache adapter and regression bundle CLI will elevate PRIME from a clean research prototype into an essential tool in production AI kernel development pipelines.
