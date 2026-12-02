# CLAUDE.md — CleanJepa

@AGENTS.md

AGENTS.md holds the implementation rules and applies to Claude in full. Goals and milestones are
in [ROADMAP.md](ROADMAP.md). The notes below only add how Claude works in this repository.

## Before starting work

- Place the request on the roadmap. If it belongs to a later milestone than the current one (M2:
  the one-epoch PushT end-to-end check), say so and ask before building it. Later milestones are planned work,
  not rejected work.
- Prefer making existing building blocks faster, smaller, or more reusable over adding new surface.

## Where code runs

- Do not run models (training, evaluation, model-based tests) on the maintainer's local machine.
  Local work is limited to editing, `ruff`, `git diff --check`, and checks that run no model.
- Run the test suite and any model code on Colab via the `colab` CLI (`--auth=adc`; CPU sessions for
  unit tests, a GPU session for short GPU smoke runs) or in CI. Stop every Colab session when done.
- Full training runs and dataset downloads need the maintainer's go-ahead first: state the source,
  size, and expected compute-unit cost.

## Reporting

- Report results with their protocol (data, epochs, seeds used, commit) and say plainly what was not
  verified, such as GPU-only paths checked only on CPU. The number of seeds is the user's choice.
