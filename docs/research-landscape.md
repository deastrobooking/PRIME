# Research landscape

This document records why PRIME begins with differential compiler diagnosis instead of raw profiler
collection. It reflects the public landscape reviewed on 2026-08-03.

## Existing collection and analysis

- [CUPTI](https://docs.nvidia.com/cupti/) exposes activity tracing, callbacks, sampling, SASS
  metrics, and range profiling. Detailed counter sets can require replay.
- [Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightCompute/index.html) already
  provides kernel metrics, source correlation, comparison, and customizable analysis rules.
- [ROCprofiler-SDK](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/) provides the
  corresponding AMD tracing, sampling, counter, and thread-trace substrate.
- [Kineto](https://github.com/pytorch/kineto) correlates framework operators with CPU and GPU
  activity and exports standard trace formats.
- Triton's [Proton dialect](https://triton-lang.org/main/dialects/ProtonDialect.html) supports
  compiler-integrated performance instrumentation.
- NCCL has a supported [profiler plugin API and Inspector](https://github.com/NVIDIA/nccl/tree/master/plugins/profiler).

Raw event collection, a timeline viewer, or a basic recommendation such as “increase occupancy” is
therefore insufficient differentiation.

## Compiler infrastructure

MLIR already represents packed layouts and provides reusable packing, tiling, and fusion machinery.
The built-in [`-linalg-block-pack-matmul`](https://mlir.llvm.org/docs/Passes/#-linalg-block-pack-matmul)
pass means a hard-coded blocked-matmul rewrite is useful for learning but not a novel product.

Triton 3.7 introduced documented out-of-tree TTIR/TTGIR plugin hooks. This makes a read-only observer
possible without maintaining a permanent Triton fork, although plugins must remain pinned to
Triton's LLVM revision.

## Selected adjacent work

- [KPerfIR](https://www.usenix.org/system/files/osdi25-guan.pdf) integrates customizable profiling
  into a multilevel compiler workflow.
- [TritonForge](https://arxiv.org/abs/2512.09196) performs profiling-guided iterative Triton
  optimization.
- [Compiler-Grounded Hierarchical Diagnosis](https://arxiv.org/abs/2607.23089) connects profiling,
  IR evidence, compiler behavior, and source rewrites for Ascend NPUs.

These systems validate the importance of compiler-grounded evidence while making a generic
“AI profiler” positioning difficult to defend.

## PRIME's initial wedge

PRIME focuses on deterministic regression evidence:

> Given baseline and candidate compiler artifacts, locate the first meaningful layout divergence,
> correlate it with measured metric changes, and produce a reproducible diagnostic bundle.

The initial value is cross-version comparison and evidence packaging. Existing collectors remain
the measurement backends.

