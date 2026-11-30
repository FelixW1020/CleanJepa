# Contributing to CleanJepa

Thanks for your interest in contributing to **CleanJepa**!

## Development Setup

```bash
git clone https://github.com/HappyFox001/CleanJepa.git
cd CleanJepa
pip install -e ".[dev]"
```

## Guidelines

1. **Keep core dependencies minimal**: `cleanjepa/` must stay pure PyTorch (`torch` only). Put dataset/logging extras in `pyproject.toml` optional dependencies.
2. **Keep recipes readable**: Files in `recipes/` should remain flat, explicit PyTorch training scripts without hidden Trainer abstractions.
3. **Add tests**: Every new module or regularizer should come with a fast CPU test in `tests/`.
4. **Lint & test before opening a PR**:
   ```bash
   ruff check .
   pytest -v
   ```
5. **Commit messages**: Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat(reg): add ...`, `fix(models): ...`, `docs: ...`).
