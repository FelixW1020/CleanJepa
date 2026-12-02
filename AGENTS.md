# AGENTS.md — CleanJepa

Mission, scope, and engineering conventions for **CleanJepa**. Read §0 before proposing new work:
it decides what belongs in this repository and in which order.

## 0. Mission, Scope & Roadmap

**CleanJepa is the nanoGPT of JEPAs**: a small, readable, hackable base library that tracks the
mainstream JEPA paradigm and reproduces a published paper baseline end to end.

### The three pillars

1. **Lightweight package**: `pip install cleanjepa` pulls in only `torch`. Each module reads in
   minutes; a whole recipe reads top to bottom in one sitting. Prefer deleting code to adding options.
2. **Reusable building blocks**: encoders, predictors, regularizers, planners, and evaluation tools
   are importable on their own with documented tensor shapes and stable signatures. Recipes compose
   them; nothing in `cleanjepa/` depends on a recipe.
3. **Readable performance**: make the common path fast with optimizations a researcher can read and
   undo (see "Performance policy").

### Mainstream paradigm we track

- **Action-conditioned latent world models**: LeWM-style end-to-end JEPA with SIGReg, plus the
  closely related variants (residual/token predictors, DINO-WM-style frozen features, LpWM/RDMReg).
- **Representation JEPAs**: I-JEPA and V-JEPA as reference recipes.
- Add a new method only when it is mainstream (a recognized paper with official code) and fits
  the shared building blocks. Every method documents its differences from the official code.

### Reference benchmark (the north star)

- **Reproduce LeWM on PushT**: train with `recipes/train_wm.py` on the official
  `quentinll/lewm-pusht` data at the paper's configuration, evaluate closed-loop planning success
  with the official protocol (stable-worldmodel), report at least 3 seeds as mean ± 95% CI next to
  the paper's number.
- Until that row exists, the README must say the baseline is **not yet reproduced**. Other
  benchmarks come after this one, on the same harness.

### Performance policy

- **In scope**: PyTorch-native optimizations: SDPA/flash attention, `torch.compile`, AMP
  (bf16/fp16), fused optimizers, CUDA-graph-friendly shapes, vectorized or fused math in hot paths
  (e.g. the SIGReg/RDMReg statistics), avoiding redundant work (e.g. per-frame AdaLN), and GPU-side
  data preprocessing.
- **Custom kernels** (e.g. a small Triton kernel) only when all hold: one self-contained file, an
  automatic pure-PyTorch fallback, a numerical-equivalence test, and a measured speedup with
  `recipes/bench_speed.py` reported in the PR.
- **Out of scope**: serving/inference-engine infrastructure in the style of vLLM or SGLang (paged
  caches, request schedulers, custom runtimes), C++/CUDA extensions that need a build step, and
  kernel collections that the training recipes do not use.

### Scope that comes later, in order

Training infrastructure, environments and games, more methods, and a leaderboard all matter for the
project's growth. They are sequenced, not excluded: each builds on the one before it.

- **Small built-in environments and games** (e.g. Slingshot Courier, now on
  `feat/slingshot-courier`): fast, oracle-backed diagnostics for planners, probes, and surprise
  tests. Each needs a verified oracle near 100% success and an evaluation protocol that matches its
  success rule before its numbers count.
- **More methods**: new mainstream JEPAs on the shared building blocks and evaluated on the same
  harness, each with documented differences from the official code.
- **Experiment tooling and configuration**: paper presets, a light config layer, launch and sweep
  helpers. Recipes keep their explicit training loop: helpers are plain functions, never a trainer
  class that hides `loss.backward()` and `optimizer.step()`.
- **Leaderboard**: generated from `cleanjepa.result/v1` files; a row needs at least 3 seeds,
  provenance, and a reproducible command.

Still out of scope: serving/inference-engine infrastructure (see "Performance policy").

### Roadmap

Revisit this order at the end of every milestone and record any change here.

| Milestone | Goal | Depends on | Done when |
|---|---|---|---|
| M1 Foundations | Core modules, recipes, provenance, held-out validation, probes, DDP, CI on min/latest versions | — | Done |
| M2 Reference reproduction | LeWM on PushT, end to end; first paper preset and the PushT environment adapter | M1 | Closed-loop success, ≥3 seeds, mean ± 95% CI vs. the paper, exact commands in the README |
| M3 Readable performance | Faster training and planning on one GPU | M2 (a fixed baseline to measure against) | `bench_speed.py` tables before/after each optimization, with equivalence tests |
| M4 Built-in environments | Slingshot Courier and similar small games as fast diagnostics | M2 evaluation protocol | Oracle near 100%, stop-aware planning protocol, probe and surprise results with ≥3 seeds |
| M5 More methods | DINO-WM-style, LpWM, token predictors; I-JEPA/V-JEPA probes; new mainstream JEPAs | M2–M4 harness | Each with a documented, reproduced row on PushT and the built-in environments |
| M6 Experiment tooling | Paper presets, config layer, launch/sweep helpers | M5 (known shared settings) | Every reproduced row re-runs from one preset command; recipes keep explicit loops |
| M7 Leaderboard | Public results table across methods and environments | M5, M6 | Generated from result files in CI; every row reproducible |

Why this order: a reproduced reference baseline (M2) is what makes later numbers trustworthy;
speeding it up first (M3) benefits every later method; environments (M4) give cheap diagnostics
before methods multiply (M5); configuration (M6) is designed once the shared settings are known;
a leaderboard (M7) needs several reproduced methods.

Work outside the current milestone needs an explicit decision from the maintainer before it starts.

## 1. Design Philosophy

- **Thin composable building blocks (`cleanjepa/`) + standalone recipes (`recipes/`)**:
  - Core `cleanjepa/` depends **only on `torch`** (no Hydra, no Lightning, no heavy training frameworks).
  - Every module should be concise, self-contained, flat (avoid deep inheritance trees), and readable in minutes.
  - Every recipe in `recipes/` must have an explicit PyTorch training loop (`loss.backward()`, `optimizer.step()`) so researchers can inspect and hack any line directly.
- **Reproducibility & honesty**:
  - Never fabricate benchmark numbers or commit placeholder/mock results.
  - Every published benchmark row must state dataset, epochs, seeds, evaluation protocol, and the commit; use the `cleanjepa.result/v1` format and `recipes/summarize_results.py`.

## 2. Code Style & Standards

- **Python**: `>= 3.10`, `from __future__ import annotations` in all package modules.
- **Formatting & Linting**: `ruff` with `line-length = 100`. Keep imports sorted (`I`), no unused imports (`F`), clean modern syntax (`UP`).
- **Type hints**: Annotate all public function/method signatures (`torch.Tensor`, return types, optional args with `X | None`).
- **Tensor shape clarity**:
  - Always document expected input/output tensor shapes in docstrings and key reshape/permute lines using standard axes: `B` (batch), `T` (time/frames), `N` (spatial tokens), `D` (embedding dim), `K` (blocks), `S` (planner samples), `A` (action dim).
  - Use explicit `.reshape(...)` / `.permute(...)` / `.transpose(...)` in pure PyTorch (no `einops` dependency in core).
- **Numerical safety**:
  - Cast loss/regularizer statistics to `.float()` (FP32) under AMP/bf16.
  - Guard divisions and square roots with explicit `eps` or `.clamp_min(...)`.

## 3. Comment & Docstring Conventions

- **Language**: All code, docstrings, comments, README, and commit messages in **English** (open-source standard).
- **Docstrings**: Concise Google-style docstrings for every public class and function (`Args`, `Returns`, tensor shapes).
- **Explain *why*, not *what***: Comment non-obvious mathematical invariants, failure modes (e.g. why token SIGReg must never pool `B * N`), or paper references; skip trivial comments that restate the code.
- **Paper citations**: Reference papers concisely by name/venue in module docstrings (e.g., `LeJEPA / LeWM`, `I-JEPA`, `Rectified LpJEPA / LpWM`, `VICReg`).

## 4. Repository Hygiene (What NEVER Goes Into Git)

- **Never commit** internal discussion notes, chat transcripts, scratch markdown reports, draft brainstorming files, credentials/keys, checkpoints (`*.pt`, `*.ckpt`), datasets (`*.h5`), logs (`*.log`), videos (`*.mp4`), or `.DS_Store`.
- Keep `.gitignore` strict so `git status` stays clean.

## 5. Testing & Verification

- Every new model, regularizer, planner, or recipe must include a fast CPU test in `tests/` (one file per area, shared helpers in `tests/helpers.py`). Prefer known-answer tests (closed forms, exact dynamics) over shape checks.
- GPU-only paths (CUDA AMP, `torch.compile`, multi-GPU) need a short GPU smoke run before release; CI is CPU-only.
- Before committing any meaningful change, run:
  - `pytest` (or unit tests + recipe `--synthetic` smoke test)
  - `ruff check .` (when installed)
  - `git diff --check`

## 6. Git Commit & Auto-Push Workflow

- **Conventional Commits** (imperative English, subject ≤ 72 chars):
  - `feat(<scope>): ...` — new module, regularizer, planner, or recipe
  - `fix(<scope>): ...` — bug fix or numerical fix
  - `refactor(<scope>): ...` — code restructuring without behavior change
  - `docs: ...` — README, docstrings, guides
  - `test: ...` — unit or smoke tests
  - `ci: ...` — GitHub Actions / tooling config
  - `chore: ...` — packaging, `.gitignore`, metadata
- **Scopes**: `models`, `reg`, `planners`, `data`, `recipes`, `tests`, `repo`.
- **Auto-push policy**: After every meaningful, verified update (tests pass, `git diff --check` clean, no internal scratch files staged), commit with a clear Conventional Commit message and `git push origin main` immediately.
