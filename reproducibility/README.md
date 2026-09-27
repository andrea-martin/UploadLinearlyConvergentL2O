# Reproducing the MNIST and MPC figures

This directory is the small, GitHub-friendly reproduction bundle for the two
main numerical comparisons. It contains the raw numerical results used by the
plotting code, rather than only the rendered figures.

There are two distinct levels of reproduction:

1. **Figure reproduction** regenerates the publication plots from the frozen
   test results in `data/`. It takes seconds and does not require PyTorch,
   MNIST, OSQP, a trained checkpoint, or a GPU.
2. **Full experiment reproduction** downloads or generates the datasets,
   retrains every model, evaluates the held-out tasks, and then aggregates the
   results. This is substantially slower and is documented in
   [`experiments/README.md`](../experiments/README.md).

## Quick figure reproduction

Run these commands from the repository root:

```bash
python3 -m venv .venv-figures
.venv-figures/bin/python -m pip install -r reproducibility/requirements.txt
.venv-figures/bin/python reproducibility/reproduce_figures.py
```

The script produces PDF and 300-dpi PNG copies of:

- `mnist_objective_gap`: mean normalized objective gap on held-out MNIST tasks;
- `mnist_guard_acceptance`: fraction of learned LGL2O proposals accepted;
- `mnist_validation_metaloss`: two-stage training curves for ExpL2O and
  NoConvL2O;
- `mpc_closed_loop_cost_linear`: normalized closed-loop cost versus the
  iteration budget;
- `mpc_closed_loop_cost_logy`: the same MPC comparison with a logarithmic
  vertical scale.

Outputs are saved to `reproducibility/generated_figures/`, which is ignored by
Git because it is fully generated. To match the manuscript's LaTeX typography,
use a machine with LaTeX installed and run:

```bash
.venv-figures/bin/python reproducibility/reproduce_figures.py --usetex
```

The default renderer deliberately works without LaTeX. Custom input and output
directories can be selected with `--data-dir` and `--output-dir`.

## Frozen-data provenance

### MNIST logistic regression

`data/mnist/test/` contains the saved test trajectories for model seeds
`93001`, `93011`, and `93021`. Each archive records all five methods for the
same 19 held-out five-versus-five MNIST classification tasks through 500
optimizer iterations. The plotting script first averages over the 19 tasks
within each seed, then reports the mean across the three independently trained
model seeds. The translucent learned-method bands show the range across those
three seeds. `data/mnist/training_logs/` contains the validation records from
the 20-epoch, horizon-100 stage and the five-epoch, horizon-160 fine-tuning
stage.

### Quadcopter MPC

`data/mpc/closed_loop_raw_metrics.npz` contains the paired held-out closed-loop
evaluation. It uses 64 test episodes, 30 control updates per episode, cold-starts
every QP from zero, and evaluates iteration budgets
`0, 5, 10, 20, 50, 100, 200`. Within each episode, all controllers use the same
sampled initial condition, yaw reference, and disturbance realization. Learned
curves average over the same three trained model seeds. The OSQP controller is
the high-accuracy normalization reference. `run_manifest.json` records the
dataset and checkpoint hashes, and `summary.json` contains the reported
aggregate values.

These files reproduce the reported figures exactly; they do **not** replace a
full independent rerun of training and test evaluation.

## Verify the archived results

From the repository root, verify that every frozen data file is unchanged:

```bash
shasum -a 256 -c reproducibility/SHA256SUMS
```

## Full retraining and evaluation

For the exact MNIST environment, dataset preparation, two-stage three-seed
training, frozen test protocol, and aggregation commands, see
[`Reproducing the frozen MNIST test experiment`](../experiments/README.md#reproducing-the-frozen-mnist-test-experiment).
MNIST is downloaded by the preparation command and is not stored in Git.

For MPC, follow these sections in order:

1. [`Larger rollout multiseed confirmation`](../experiments/README.md#larger-rollout-multiseed-confirmation)
   to generate the 256/64/64 OSQP-rollout dataset;
2. [`Training-horizon ablation: 20 versus 50 iterations`](../experiments/README.md#training-horizon-ablation-20-versus-50-iterations)
   to train the three horizon-50 ExpL2O models;
3. [`Matching nondecaying proposal for the MPC LGL2O comparison`](../experiments/README.md#matching-nondecaying-proposal-for-the-mpc-lgl2o-comparison)
   to train the matched NoConvL2O proposals and run the paired test comparison.

Use `requirements-logistic-lock.txt` for the frozen MNIST experiment and
`requirements-mpc.txt` for MPC. Training outputs are intentionally written
under the ignored `outputs/` directory.

## What belongs in Git

Commit the source and lightweight reproducibility material:

- `l2o/`, `experiments/`, and `tests/`;
- the root requirement files;
- this entire `reproducibility/` directory except `generated_figures/`;
- the root `README.md` and `.gitignore`.

Do not commit local environments, downloaded MNIST files, transient outputs,
or confidential review files: `.venv/`, `.venv-figures/`, `outputs/`, `tmp/`,
and `review_materials/` are ignored.

If checkpoint-only evaluation should also be available, publish the six final
MNIST checkpoints (about 33 MB total), the six MPC checkpoints (about 4 MB),
and the MPC rollout dataset (about 8 MB) as a versioned GitHub Release asset or
through Git LFS. Keep their hashes and a download location in the release
notes; they are not needed for the quick figure reproduction above.
