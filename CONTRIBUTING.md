# Contributing

PRIME is currently an experimental research tool. Contributions should preserve reproducibility
and keep claims proportional to the evidence in captured artifacts.

## Workflow

1. Create or update a deterministic fixture for the behavior under study.
2. Implement the smallest change at the appropriate boundary.
3. Run `make check`.
4. Document schema or compatibility changes.
5. Include compiler, target, and profiler versions in performance evidence.

## Code organization

- `src/prime_obs/`: portable Python domain and analysis code.
- `cpp/`: optional native Triton/MLIR observer.
- `tests/`: GPU-free unit and command-line tests.
- `docs/`: architecture, decisions, schema, and experiment protocols.

Avoid coupling the core domain model to CLI formatting or vendor-specific metric names. New
collectors should normalize data at an adapter boundary while retaining the original metric name
and provenance.

## Performance claims

A performance change must include correctness checks, warmup policy, sample count, summary
statistics, exact software revisions, target hardware, and whether collection replayed or serialized
the workload. A single profiled timing is not sufficient evidence.

