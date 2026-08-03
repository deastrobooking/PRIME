# Experiment protocol

PRIME reports associations between compiler facts and measured performance. Use this protocol before
promoting an association to a causal diagnosis.

## 1. Freeze the environment

Record the kernel source hash, input shapes and dtypes, compiler revision, LLVM revision, framework
version, driver and runtime versions, target architecture, clocks policy, and relevant environment
variables.

## 2. Establish correctness

Compare baseline and candidate outputs against a trusted reference over representative inputs,
including boundary shapes. Record tolerances and random seeds.

## 3. Separate timing modes

- Measure normal execution without a deep profiler.
- Collect low-overhead activity traces in a separate run.
- Collect replayed or serialized hardware counters in a diagnostic run.

Do not use application wall-clock timings taken during deep counter collection as ordinary runtime
measurements.

## 4. Stabilize timing

- Warm compiler and runtime caches explicitly.
- Synchronize only at benchmark boundaries.
- Collect repeated samples and retain the full distribution.
- Report median and a robust spread such as median absolute deviation or percentiles.
- Randomize baseline/candidate order when thermal or clock drift may matter.

## 5. Attribute conservatively

Use the capture diff to locate changed compiler facts. A layout change becomes a supported cause
only when a controlled variant removes or introduces that change while holding other relevant inputs
constant and the performance effect repeats.

## 6. Package evidence

A shareable regression bundle should contain:

- Baseline and candidate captures.
- Reduced MLIR or source reproducer.
- Correctness result.
- Unprofiled timing samples.
- Raw profiler export and normalized metric names.
- Environment manifest.
- PRIME's deterministic comparison report.

