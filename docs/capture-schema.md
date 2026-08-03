# Capture schema 1.0.0

A PRIME capture is the stable boundary between compiler/profiler adapters and differential
analysis. JSON serialization is canonical so captures can be hashed, reviewed, and compared in CI.

## Top-level document

```json
{
  "schema_version": "1.0.0",
  "metadata": {},
  "facts": [],
  "metrics": []
}
```

Unknown schema versions are rejected rather than guessed.

## Metadata

Metadata identifies the artifact and environment:

- `capture_id`: caller-assigned identity for the capture.
- `timestamp`: capture time in an RFC 3339 representation with a UTC offset.
- `source`: adapter or artifact label that produced the capture.
- `compiler` and `compiler_version`: compiler identity.
- `target`: architecture or target description.
- `kernel`: kernel or module entry point.
- `stage`: compiler stage, such as `ttir` or `ttgir`.
- `artifact_hash`: SHA-256 of the observed compiler artifact.

## Layout facts

Each fact contains a deterministic, artifact-scoped `fact_id`, kind, operation name, traversal
ordinal, normalized source location, SSA operands/results, parsed input and result tensor types,
operation attributes, estimated bytes, and an optional classification. The location object is
required; its `file` field is nullable and its line and column are always positive. Collectors use
an artifact position or `1:1` when no source mapping exists.

Supported fact kinds in 1.0.0 are:

- `layout_conversion`
- `load`
- `store`
- `dot`
- `reduction`

The type records cover ranked tensors and Triton memory/tensor descriptors. Shapes may contain
dynamic dimensions, `raw` retains the complete syntax, and `encoding` retains all layout and memory
space parameters after the element type. The text collector recursively expands attribute aliases
in `encoding`, while `raw` preserves their original spelling. `estimated_bytes` is `null` when the size cannot be
computed safely from known dimensions and dtype width.

Classification is deliberately conservative: `register_only`, `warp_shuffle`, `shared_memory`,
`unknown`, or `null` when it does not apply or cannot be described safely. The native observer may
use parsed layout semantics to make a stronger classification, but tensor memory is not labeled as
shared memory.

## Metrics

A metric contains its original name, finite numeric value, optional unit, and optional `fact_id`.
The last field permits source-aware measurements while allowing kernel- or capture-level metrics.

PRIME does not silently rename vendor metrics. A future normalization adapter may attach semantic
aliases while retaining the raw name and provenance.

## Comparison preconditions

PRIME compares compiler versions but refuses captures whose `compiler`, `target`, `kernel`, or
`stage` differ. Facts are matched by source location and semantic fingerprint; multiple lowered
facts may legitimately share a source location. Capture-local SSA names, artifact-only line shifts,
and global ordinal shifts do not by themselves constitute semantic changes.

Fact-scoped metrics use the fact's semantic fingerprint plus an occurrence index. If a fact's
semantics change, its metric is conservatively reported as removed/added instead of being assigned
to a potentially unrelated fact.

## Compatibility policy

- Additive optional fields require a minor schema version.
- Removing fields or changing their meaning requires a major schema version.
- Readers reject unsupported major versions.
- Native plugins and Python releases must include a compatibility fixture in CI before claiming
  support for the same schema version.
