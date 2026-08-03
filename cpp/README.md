# PRIME native Triton observer

`PrimeLayoutFacts` is an optional, read-only MLIR pass for capturing layout
facts from Triton TTIR/TTGIR. It does not rewrite operations, attach
attributes, or require a GPU. The shared library implements Triton's native
plugin ABI and writes the same strict JSON envelope as the PRIME Python
collector:

```text
{schema_version, metadata, facts, metrics}
```

The implementation is deliberately small:

- `include/prime_obs/LayoutFactsPass.h` is the pass boundary.
- `lib/LayoutFactsPass.cpp` owns traversal, conservative classification, and
  serialization.
- `lib/Plugin.cpp` is the only Triton plugin-ABI adapter.
- `tests/` contains a GPU-free `triton-opt` integration test.

## Version contract

The supported baseline is pinned, not inferred from whatever LLVM happens to
be installed:

| Component | Pinned revision |
| --- | --- |
| Triton | `v3.7.0`, `5f3f125e8f63c24613f1f73b937442864f263f94` |
| LLVM/MLIR used by Triton 3.7.0 | `ac5dc54d509169d387fcfd495d71853d81c46484` |
| Triton plugin ABI | `TRITON_PLUGIN_API_VERSION == 2` |

The code was also checked against Triton `main` at
`4b65f412cda233c3fe1f05e10b48e622b725d4b0` (2026-08-03), whose LLVM pin
was `850a2b1b975c061ae0fc982ba68064d305485cb2`. Rebuild the plugin against the
exact Triton/libtriton it will be loaded into; Triton's loader checks the
compiled Triton version in addition to ABI version 2.

The authoritative API references are:

- [Triton 3.7 plugin example](https://github.com/triton-lang/triton/tree/v3.7.0/examples/plugins)
- [Triton 3.7 `PluginUtils.h`](https://github.com/triton-lang/triton/blob/v3.7.0/include/triton/Tools/PluginUtils.h)
- [Current upstream plugin example](https://github.com/triton-lang/triton/tree/main/examples/plugins)
- [Official standalone extension build pattern](https://github.com/triton-lang/triton-ext)

There is one relevant post-3.7 Python API difference. Triton 3.7 loads paths
from `TRITON_PLUGIN_PATHS` during binding initialization and exposes
`PassInfo::name` directly. Current `main` calls
`passes.plugin.extend_with(path)` and adds an `add_` prefix. The plugin exports
a callback-only alias so `passes.plugin.add_layout_facts(...)` is available in
both versions; the textual MLIR pass is registered only once as
`--prime-layout-facts`.

## Build

Triton must itself be built with `TRITON_EXT_ENABLED=1`; otherwise libtriton
does not export the LLVM/MLIR symbols needed by an out-of-tree plugin. Triton
officially supports this workflow on Linux.

First build the pinned checkout:

```bash
git clone https://github.com/triton-lang/triton.git /path/to/triton
git -C /path/to/triton checkout 5f3f125e8f63c24613f1f73b937442864f263f94
python3 -m venv /path/to/triton-venv
source /path/to/triton-venv/bin/activate
python -m pip install -r /path/to/triton/python/requirements.txt
TRITON_EXT_ENABLED=1 MAX_JOBS=8 python -m pip install -e /path/to/triton
```

Locate the CMake build containing `include/triton/Version.h`, the LLVM install
downloaded by that build, `libtriton.so`, and `triton-opt`. Then configure this
directory independently:

```bash
cmake -S cpp -B build/native -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPRIME_TRITON_SOURCE_DIR=/path/to/triton \
  -DPRIME_TRITON_BUILD_DIR=/path/to/triton/build/cmake.linux-x86_64-cpython-3.12 \
  -DPRIME_LLVM_INSTALL_DIR=/path/to/llvm-install \
  -DPRIME_TRITON_LIBRARY=/path/to/triton/python/triton/_C/libtriton.so \
  -DPRIME_TRITON_OPT=/path/to/triton/build/cmake.linux-x86_64-cpython-3.12/bin/triton-opt
cmake --build build/native --target PrimeLayoutFacts
ctest --test-dir build/native --output-on-failure
```

The explicit paths prevent accidentally mixing headers, generated headers,
MLIR, and libtriton from different builds. CMake fails early if the discovered
plugin ABI is not version 2.

For a current Triton package that was built with extension headers included,
the shorter package mode is available:

```bash
cmake -S cpp -B build/native -G Ninja \
  -DPRIME_TRITON_PACKAGE_DIR=/path/to/site-packages/triton \
  -DPRIME_LLVM_INSTALL_DIR=/path/to/matching-llvm-install
cmake --build build/native
```

## Run with `triton-opt`

The integration test uses only the IR parser and pass manager:

```bash
LD_PRELOAD=/path/to/libtriton.so \
TRITON_PLUGIN_PATHS=/absolute/path/to/libPrimeLayoutFacts.so \
/path/to/triton-opt cpp/tests/layout_facts.mlir \
  --prime-layout-facts='output=/tmp/prime-layout.json stage=ttgir' \
  -o /tmp/prime-layout.output.mlir
```

`LD_PRELOAD` mirrors Triton's own plugin test on Linux and ensures the shared
libtriton symbols are visible before `triton-opt` loads the plugin. It is not
normally needed when the library is loaded from Triton's Python extension.

## Insert from Python

For Triton 3.7, set `TRITON_PLUGIN_PATHS` before importing Triton. For current
`main`, explicitly extend the pass namespace first:

```python
from triton._C.libtriton import ir, passes

library = "/absolute/path/to/libPrimeLayoutFacts.so"
if hasattr(passes.plugin, "extend_with"):
    passes.plugin.extend_with(library)  # current main

pm = ir.pass_manager(module.context)
passes.plugin.add_layout_facts(
    pm,
    [
        "output=/tmp/prime-layout.json",
        "stage=ttgir",
        "source=prime_triton_plugin",
    ],
)
pm.run(module, "prime_layout_facts")
```

The pass callback accepts `output`, `stage`, `source`, `target`, `kernel`,
`artifact_hash`, `capture_id`, and `timestamp` as `key=value` entries. An
artifact-hash override must be a 64-character lowercase SHA-256; capture-id
overrides must be nonempty and contain no whitespace. If omitted, the pass
hashes the input module and derives the same `capture-` plus 24-hex convention
used by the Python model. Fact IDs likewise use the Python model's `fact-` plus
24-hex convention and canonical identity fields. Timestamp overrides use the
conservative UTC RFC 3339 form `YYYY-MM-DDTHH:MM:SS[.fraction]Z`; invalid
dates, times, offsets, and arbitrary text are rejected before any report is
written. `output=-` writes to stdout and `output=stderr` writes to stderr;
production integrations should pass a unique file per compilation.

## Facts and guarantees

The observer emits the schema's five fact kinds:

- `layout_conversion` for `ttg.convert_layout` and explicit layout/shape views;
- `load` and `store` for global, descriptor, local, and tensor-memory access;
- `dot` for Triton dot operations;
- `reduction` for reduce and scan operations.

Each type records its raw MLIR spelling, shape, dtype, and encoding. For
`MemDescType`, the semantic encoding also includes memory space, mutability,
and a distinct allocation shape, matching the tail of Triton's type syntax.
Fact attributes retain the operation's deterministic printed attributes and add
`prime.source_encoding`, `prime.target_encoding`, and producer/consumer
context where available.

Classification is intentionally conservative. Identity conversions are
`register_only`, explicit shared-memory boundaries are `shared_memory`, and
tensor-memory operations remain unclassified while distributed layout changes
remain `unknown`. TTGIR alone cannot reliably prove
whether lowering will choose register moves, warp shuffles, shared memory, or
a mixture; that requires a later lowering/counter correlation layer.

The pass calls `markAllAnalysesPreserved()` and contains no mutating MLIR API
calls. Its only side effect is writing the requested report.
