# Learning to optimize with linear convergence guarantees

Corrected PyTorch infrastructure for the numerical experiments associated with
the manuscript *Learning to Optimize with Guarantees: A Complete
Characterization of Linearly Convergent Algorithms*.

The active implementation uses:

- explicitly batched recurrent states with no cross-task leakage;
- genuine full-dataloader epochs and validation-based checkpoints;
- deterministic train, validation, and test task streams;
- memory-aware rollout recording modes;
- exact condensed state-reference tracking objectives;
- explicit time-varying reference windows for receding-horizon MPC;
- exact box feasibility for augmented projected-gradient MPC;
- paired-reference, initial-state, and disturbance closed-loop evaluation.

## Repository layout

```text
l2o/          reusable models, tasks, rollouts, training, and evaluation
experiments/  command-line training and evaluation entry points
tests/        unit and end-to-end regression tests
outputs/      generated local experiment artifacts (ignored by Git)
```

Confidential manuscript and review material is kept locally under the ignored
`review_materials/` directory.

## Commands

List the available experiment commands:

```bash
.venv/bin/python -m experiments.run list
```

Run the complete test suite:

```bash
.venv/bin/python -m experiments.run test
```

Inspect a pipeline without executing it:

```bash
.venv/bin/python -m experiments.run --dry-run mpc-smoke-all
```

See [experiments/README.md](experiments/README.md) for training, evaluation,
resume, and output-directory examples.

## Reproduce the paper figures

The repository includes a small frozen-results bundle for regenerating the
MNIST logistic-regression and MPC closed-loop-cost figures without rerunning
training:

```bash
python3 -m venv .venv-figures
.venv-figures/bin/python -m pip install -r reproducibility/requirements.txt
.venv-figures/bin/python reproducibility/reproduce_figures.py
```

The figures are written to `reproducibility/generated_figures/`. Add
`--usetex` to use a local LaTeX installation for manuscript-matching text.
See [reproducibility/README.md](reproducibility/README.md) for the provenance
of the frozen data, checksum verification, and the distinction between figure
reproduction and a complete retraining run.
