# Development

## Requirements

- Python 3.9 or newer for the portable analysis core.
- CMake and a Triton-compatible LLVM/MLIR build for the optional native observer.
- Linux plus a supported GPU only for live Triton and profiler experiments.

## Local checks

```bash
make check
```

The default check intentionally uses only the Python standard library so it works on a clean
machine. Optional Ruff and mypy configuration lives in `pyproject.toml` for stricter development
environments.

For optional static checks:

```bash
python3 -m pip install -e '.[dev]'
make lint
```

## Engineering rules

- Domain objects are immutable.
- JSON output is canonical and versioned.
- Adapter failures use project-specific exceptions and preserve actionable context.
- Tests use fixed fixtures and never require a GPU unless explicitly marked as integration tests.
- Compiler, driver, target, and profiler versions belong in every externally collected artifact.
- Generated output belongs under `artifacts/` or `reports/`, which are ignored by Git.

## Native compatibility

Triton and LLVM revisions must be pinned together. Do not build the plugin against an arbitrary
system MLIR and load it into a different Triton build. The native component documents its exact
compatibility assumptions separately.
