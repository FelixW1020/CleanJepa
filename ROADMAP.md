# CleanJepa Roadmap

## Goal

CleanJepa aims to be the nanoGPT of JEPAs: a small, readable, hackable base library that follows
the mainstream JEPA approaches and runs a published benchmark end to end.

It is built on three principles:

1. **Lightweight**: `pip install cleanjepa` needs only PyTorch, and each recipe reads top to bottom
   in one sitting.
2. **Reusable**: encoders, predictors, regularizers, planners, and evaluation tools work on their
   own, outside the recipes.
3. **Fast but readable**: speedups come from PyTorch-native techniques that a researcher can read
   and undo, not from serving-engine infrastructure.

The mainstream approaches it follows are action-conditioned latent world models (LeWM with SIGReg,
and related variants such as DINO-WM-style frozen features and LpWM) and representation JEPAs
(I-JEPA, V-JEPA).

## Milestones

The order below reflects dependencies. It is reviewed at the end of every milestone.

| Milestone | Goal | Builds on | Done when |
|---|---|---|---|
| M1 Foundations | Core modules, recipes, run records, held-out validation, probes, multi-GPU training, CI on minimum and latest versions, and an end-to-end check (train, probe, plan) on the toy square world | — | Done |
| M2 Readable performance | Faster training and planning on one GPU | M1, with the toy-world pipeline as the baseline to measure against | Before/after timings from `recipes/bench_speed.py` and equivalence tests for each optimization |
| M3 Built-in environments | Small games such as Slingshot Courier (branch `feat/slingshot-courier`) as fast diagnostics | The M1 toy-world evaluation protocol | Oracle success near 100%, a planning protocol that matches each game's success rule, probe and surprise results |
| M4 More methods | DINO-WM-style, LpWM, token predictors, I-JEPA/V-JEPA probes, new mainstream JEPAs | The M1–M3 evaluation setup | Each method runs on the built-in environments, with its differences from the official code listed |
| M5 Experiment tooling | Paper presets, a light configuration layer, launch and sweep helpers | M4, once the shared settings are known | Each reported result re-runs from one preset command, and recipes keep their explicit training loops |
| M6 Leaderboard | A public results table across methods and environments | M4, M5 | Generated in CI from result files, with every row reproducible |

**Why this order:**

- **M2 first:** speeding up the M1 baseline helps every method added later.
- **Then M3:** small environments make diagnosis cheap before the number of methods grows.
- **Then M4 and M5:** the configuration layer is designed once the shared settings are known.
- **Last, M6:** a leaderboard needs several methods with recorded results.

Serving or inference-engine infrastructure, in the style of vLLM or SGLang, is out of scope.
