# AGENTS.md — CleanJepa

Engineering, style, and release conventions for **CleanJepa** (`/Users/0xhacker/Desktop/research/CleanJepa`).

## 1. Design Philosophy

- **Thin composable building blocks (`cleanjepa/`) + standalone recipes (`recipes/`)**:
  - Core `cleanjepa/` depends **only on `torch`** (no Hydra, no Lightning, no heavy training frameworks).
  - Every module should be concise, self-contained, flat (avoid deep inheritance trees), and readable in minutes.
  - Every recipe in `recipes/` must have an explicit PyTorch training loop (`loss.backward()`, `optimizer.step()`) so researchers can inspect and hack any line directly.
- **Reproducibility & honesty**:
  - Never fabricate benchmark numbers or commit placeholder/mock results.
  - Every published benchmark row must state dataset, epochs, seed, and evaluation protocol.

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

- Every new model, regularizer, planner, or recipe must include a fast CPU smoke test in `tests/`.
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
