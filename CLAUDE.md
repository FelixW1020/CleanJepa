# CLAUDE.md — CleanJepa

@AGENTS.md

The project charter (§0 of AGENTS.md: mission, pillars, performance policy, roadmap) and the
conventions above apply to Claude in full. The notes below only add how Claude works here.

## Before starting work

- Check the request against AGENTS.md §0. If it does not advance the current milestone (M2: reproduce
  LeWM on PushT) or one of the three pillars, say so and ask before building it.
- Prefer making existing building blocks faster, smaller, or more reusable over adding new surface.

## Where code runs

- Do not run models (training, evaluation, model-based tests) on the maintainer's local machine.
  Local work is limited to editing, `ruff`, `git diff --check`, and pure-math or non-model checks.
- Run the test suite and any model code on Colab via the `colab` CLI (`--auth=adc`; CPU sessions for
  unit tests, a GPU session for short GPU smoke runs) or in CI. Stop every Colab session when done.
- Full training runs and dataset downloads need the maintainer's go-ahead first: state the source,
  size, and expected compute-unit cost.

## Branches

- `main` holds the library. Exploratory work (e.g. the Slingshot Courier game on
  `feat/slingshot-courier`) stays on its own branch and is not merged without an explicit decision.

## Reporting

- Report results with their protocol (data, epochs, seeds, commit) and say plainly what was not
  verified, such as GPU-only paths checked only on CPU.
