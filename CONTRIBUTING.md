# Contributing

Issues and pull requests are welcome.

## What a change brings

| Change | It brings |
|---|---|
| A performance claim | A number and its conditions: card, model, what else was running. The [benchmarks](https://github.com/loken-ai/benchmarks) repository holds the protocol and the harness. |
| A kernel or arithmetic change | A test that can fail, against a reference computed another way: a host reference, not a second GPU path. The test is seen to go red. |
| A tolerance in a test | A bound derived from the rounding steps where the 2 paths differ. A bound picked to make a test pass also passes when the code is wrong. |

A kernel without such a test has shipped wrong answers for 2 days.

## Find the code

[The code map](docs/dev/code-map.md) names the code behind each part of lokend.  
[Inside lokend](https://loken-ai.github.io/loken/map/) explains the same parts without the code.

## Packages

The repository is a Cargo workspace.
The sources stay under `src/` and `cuda/`, and each package names its files there.
A command at the root acts on every package.

| Package | Holds |
|---|---|
| `loken`, at the root | The library. |
| `crates/loken-base` | The CPU, GPU, time, energy and media-cap helpers the library builds on. |
| `crates/loken-tensor` | The tensors, the GPU runtimes, the kernels and their launchers. |
| `crates/loken-kernels` | The kernels nvcc and hipcc compile ahead of time. |
| `crates/loken-bin` | `lokend` and `loken`, with the build stamp. |

## Build

| Setup | Command |
|---|---|
| CUDA toolkit | `cargo build --release` |
| Neither | `cargo build --release --no-default-features --features cpu` |

Copy `config.toml.example` to `config.toml` before running the daemon.  
CUDA 13.3 is the tested toolkit.

## Test

A plain `cargo test` runs the fast set: the tests that need no card, no model and no long run.
The CI runs the fast set on the host build.
Run `cargo test --lib --profile gate` before opening a pull request.

Each other test belongs to a segment, and a Cargo feature adds it.

| Feature | Adds the tests that |
|---|---|
| `card-tests` | Open a card: CUDA, ROCm, OpenCL or Vulkan. |
| `model-tests` | Read what lives outside the repository: the model stores, a checkpoint or a dump. |
| `long-tests` | Run long on the host and need nothing else. |

A test in a segment carries `#[cfg_attr(not(feature = "card-tests"), ignore = "needs a card")]`, with its own segment and need.
A test that needs a card and a model names both features inside `all(...)`.

| Run | Command |
|---|---|
| The fast set | `cargo test` |
| One segment | `cargo test --features card-tests` |
| Every test, on a machine with cards | `cargo test --features card-tests,model-tests,long-tests -- --test-threads=1` |
| Every test, with the AMD cards too | `cargo test --features rocm,card-tests,model-tests,long-tests -- --test-threads=1` |

Some card tests fill card 0, so the run of every test takes 1 thread.
`config.test.toml.example` shows how to point the model tests at your weights.
The parity tests read the dumps of their reference implementation from `tests/references/<model>/`, which git ignores.
A missing dump fails its test with the path it expects.

## Style

- A comment says what the code does and what invariant it holds.
- A commit message has 2 paragraphs at most.
- A ported architecture comes from the architecture and the checkpoint's tensor names.
- Copied code is measured and listed in `NOTICE.md`.
  The goal is an empty table.

## Reporting a problem

Give the model, the prompt, the hardware and the expected output.  
For a wrong output, say whether it is wrong the same way each time.

## Hooks

The hooks of this repository chain to the conventions hooks.
After a clone, run `git config core.hooksPath scripts/hooks`.
The pre-commit refuses a model backend, a model family or a streaming client outside the hetero route.
`scripts/hetero_route.txt` lists them, and the debt there only shrinks.
The commit-msg hook checks the staged diff against the subject.
Only a commit with the scope `hetero` may add lines to a path of the debt list.

The CI also runs `cargo fmt --all --check`, clippy with warnings as errors, `cargo doc` with warnings as errors, `python3 scripts/check_docs.py` and `python3 scripts/check_hetero.py`.
Run the last 2 before committing a page or a model.
