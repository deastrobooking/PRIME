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
- `timestamp`: capture time in an ISO-8601 representation.
- `source`: adapter that produced the capture, such as `mlir-text` or `triton-plugin`.
- `compiler` and `compiler_version`: compiler identity.
- `target`: architecture or target description.
- `kernel`: kernel or module entry point.
- `stage`: compiler stage, such as `ttir` or `ttgir`.
- `artifact_hash`: SHA-256 of the observed compiler artifact.

## Layout facts

Each fact contains a deterministic `fact_id`, kind, operation name, stable occurrence ordinal,
optional source location, SSA operands/results, parsed input and result tensor types, operation
attributes, estimated bytes, and an optional conversion classification.

Supported fact kinds in 1.0.0 are:

- `layout_conversion`
- `load`
- `store`
- `dot`
- `reduction`

Tensor shapes may contain dynamic dimensions. `estimated_bytes` is absent when the size cannot be
computed safely from known dimensions and dtype width.

Conversion classification is deliberately conservative: `register_only`, `warp_shuffle`,
`shared_memory`, `unknown`, or absent when it does not apply. A text extractor will ordinarily emit
`unknown`; the native observer may use parsed layout semantics to make a stronger classification.

## Metrics

A metric contains its original name, finite numeric value, optional unit, and optional `fact_id`.
The last field permits source-aware measurements while allowing kernel- or capture-level metrics.

PRIME does not silently rename vendor metrics. A future normalization adapter may attach semantic
aliases while retaining the raw name and provenance.

## Compatibility policy

- Additive optional fields require a minor schema version.
- Removing fields or changing their meaning requires a major schema version.
- Readers reject unsupported major versions.
- Native plugins and Python releases must include a compatibility fixture in CI before claiming
  support for the same schema version.

