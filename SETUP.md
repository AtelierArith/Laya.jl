# Setup

What each part of the repository needs:

| to … | needs |
|---|---|
| use `Laya` (CPU inference) | Julia ≥ 1.10 only. Checkpoints are downloaded on first use. |
| run the Aqua and CPU smoke tests | Julia ≥ 1.10 (see [Checks](#checks)) |
| run the reference tests or `reference/` | `extern/laya-mlx` with its venv, plus `LocalPreferences.toml` |
| use or test `LayaMLX` | the above, plus mlx-c built into `deps/usr` (Apple silicon only) |
| run `benchmark/` | everything above, plus the checkpoints in the Hugging Face cache |

`extern/laya-mlx` and `deps/mlx-c` are git submodules; `deps/usr/` (the mlx-c build) is
gitignored.

## 1. Clone

```bash
git clone --recursive https://github.com/AtelierArith/Laya.jl.git && cd Laya.jl
# or, in an existing clone:
git submodule update --init
```

`deps/mlx-c` is pinned at `ebc88f1`, the mlx-c `main` commit that supports MLX v0.32.2.
No mlx-c release supports it yet: v0.6.0 targets MLX v0.31.1.

## 2. extern/laya-mlx (the Python reference)

The upstream Python implementation. It is the ground truth for the tests and a backend for the
benchmarks. Its MLX is also the `libmlx.dylib` that LayaMLX links against. Requires
[uv](https://docs.astral.sh/uv/).

The submodule is pinned at `0a85951`, the upstream version the port follows. Create its
venv:

```bash
cd extern/laya-mlx
uv sync --extra dev --extra reference --default-index https://pypi.org/simple
cd ../..
```

- The `reference` extra brings torch and transformers. `tiny_checkpoint` and the reference
  trace use them.
- Upstream's `uv.lock` points at a PyPI mirror (tuna.tsinghua). With `--default-index`, uv
  resolves against PyPI instead, so `uv.lock` shows local changes. Leave them uncommitted
  (`.gitmodules` sets `ignore = dirty`, so they do not show up in this repository's status).
- Check that MLX is 0.32.x, because mlx-c is built for it:

  ```bash
  extern/laya-mlx/.venv/bin/python -c 'import mlx.core as mx; print(mx.__version__)'
  ```

## 3. Point PythonCall at the venv

The test environments use PythonCall with the venv above instead of CondaPkg. The
`LocalPreferences.toml` files are machine-specific and gitignored, so create them:

```bash
py="$PWD/extern/laya-mlx/.venv/bin/python"
for d in test reference reference/test LayaMLX/test; do
  printf '# Machine-specific: PythonCall uses the extern/laya-mlx venv (bypasses CondaPkg).\n[PythonCall]\nexe = "%s"\n' "$py" > "$d/LocalPreferences.toml"
done
```

## 4. deps/usr (mlx-c, for LayaMLX)

```bash
deps/build.sh          # CMake → deps/usr/{lib/libmlxc.dylib,include}
```

- mlx-c is built against the venv's MLX (`MLX_C_USE_SYSTEM_MLX=ON`).
- `libmlxc.dylib` finds `libmlx.dylib` through an absolute rpath into the venv. Re-run the
  script whenever the venv moves or its MLX version changes.
- After an mlx-c update, regenerate the bindings:
  `cd LayaMLX/gen && julia --project=. generator.jl`.

## 5. Julia environments

```bash
for p in . test reference reference/test LayaMLX LayaMLX/test LayaMLX/bench benchmark; do
  julia --project=$p -e 'using Pkg; Pkg.instantiate()'
done
```

## 6. Checkpoints (for tests and benchmarks)

`Laya.load` downloads missing repositories into its Scratch.jl space. The Python side,
`benchmark/run.sh` (which sets `HF_HUB_OFFLINE=1`) and the checkpoint tests read the Hugging
Face cache instead, so download there:

```bash
extern/laya-mlx/.venv/bin/hf download aac6fef/laya-mlx                 # 421M, English
extern/laya-mlx/.venv/bin/hf download aac6fef/laya-multilingual-mlx    # 322M
```

## Checks

To reproduce the CPU checks in CI, run the following from the repository root
with Julia 1.10 or newer. The `test/ci` environment uses the local checkout and
Aqua. It runs both tiny checkpoint tests without Python, GPU packages, submodules
or model downloads.

```bash
julia --project=test/ci -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
LAYA_TEST_GROUPS=aqua,smoke HF_HUB_OFFLINE=1 julia --project=test/ci --check-bounds=yes test/runtests.jl
```

For the reference and backend checks, follow the full setup above and run

```bash
julia --project=. -e 'using Pkg; Pkg.test()'                  # Laya vs reference
julia --project=LayaMLX/test LayaMLX/test/runtests.jl         # LayaMLX ops + tiny
ITERATIONS=3 WARMUP=1 WORKLOADS=short:1,short:10 benchmark/run.sh
```

- **Memory**: load one checkpoint per process and run the jobs one after another (see
  `LayaMLX/README.md` for the RSS of each run).
- **GPU timings**: they depend on the machine's thermal state. Compare GPU backends from a
  cool machine, or alternate their order (see `benchmark/README.md`).
