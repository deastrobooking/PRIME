# ADR 0001: Use C++ at compiler boundaries and Python for research orchestration

- Status: accepted
- Date: 2026-08-03

## Context

PRIME must inspect Triton/MLIR operations accurately while remaining easy to run in environments
without a GPU or native compiler toolchain. Triton and its pinned LLVM expose C++ APIs and an
out-of-tree plugin ABI. Benchmarking and framework integration are predominantly Python workflows.

Introducing Rust or Mojo into the first slice would add an additional foreign-function boundary
without removing the C++ boundary required by Triton.

## Decision

- Implement the native MLIR/Triton observer in C++.
- Define a versioned JSON capture as the boundary between native collection and analysis.
- Implement orchestration, offline extraction, comparison, and reporting in dependency-free Python.
- Reconsider Rust for a resident collector only after throughput or isolation requirements are
  measured.
- Treat Mojo as a future observed workload until its compiler extension model is public and stable.

## Consequences

- Native builds must pin Triton and LLVM together.
- Most development and all offline tests remain portable.
- Schema compatibility becomes a first-class contract.
- A later Rust collector can consume the same capture model without changing compiler plugins.

