# Experiment commands

Run all commands from the repository root with the project environment:

```bash
.venv/bin/python -m experiments.run list
```

The launcher prints each underlying command before executing it. Use the global
`--dry-run` flag before the subcommand to inspect a pipeline without running it:

```bash
.venv/bin/python -m experiments.run --dry-run mpc-smoke-all
```

## Tests

```bash
.venv/bin/python -m experiments.run test
```

## Full-batch logistic gradient-cost diagnostic

Before training a learned optimizer on the new logistic-regression example,
check its essential cost premise:

```bash
.venv/bin/python -m experiments.run logistic-gradient-cost
```

The command downloads and checksum-verifies the two MNIST training IDX files
when needed, then constructs deterministic, L2-regularized even-versus-odd
binary problems with 785 parameters (784 pixels plus a regularized intercept).
It compares the CPU time for a fused full-batch objective and gradient against
the existing two-layer recurrent augmentation at sample counts from 1,000 to
60,000. Timings use one CPU thread, batch size one, warm-up calls, 30 repeated
measurements, and median/interquartile summaries. A short GD/NAG rollout checks
that the optimization task itself behaves correctly.

Artifacts are written to
`outputs/logistic/mnist_even_odd_gradient_cost/`: raw and aggregate timing CSVs,
`summary.json`, and `gradient_cost_comparison.png`. This is deliberately a
cost-premise diagnostic: the recurrent network is randomly initialized, so it
does not yet establish an optimization-performance benefit.

### Balanced digit-partition task family

Prepare the deterministic task family and high-accuracy held-out references:

```bash
.venv/bin/python -m experiments.run logistic-prepare-tasks
```

Every task assigns five MNIST digits label `+1` and the other five label `-1`.
Global label-reversed duplicates are removed by requiring digit zero in the
positive set, leaving 126 tasks. All tasks share one 60,000-by-785 feature
matrix in memory. The seeded split contains 88 training, 19 validation, and 19
test tasks; even-versus-odd is forced into test and therefore cannot influence
training or model selection.

The command computes the largest eigenvalue of the shared feature Gram matrix
directly. This supplies the global logistic constants
`mu = lambda` and `L = lambda + lambda_max(X.T X / N) / 4`, without using the
looser Frobenius/trace bound. SciPy L-BFGS-B solves every validation and test
task in float64. Reference quality is certified using strong convexity:
`f(x) - f* <= ||grad f(x)||^2 / (2 mu)`.

Artifacts are written under
`outputs/logistic/mnist_partition_benchmark/seed_92001/`: the complete split
manifest and curvature constants in `summary.json`, reference parameters and
objectives in `oracles.pt`, a per-task CSV, and an oracle diagnostic plot.

### Regularization difficulty diagnostic

Before changing or retraining the learned optimizer, profile whether weaker
regularization produces a more informative NAG benchmark:

```bash
.venv/bin/python -m experiments.run logistic-regularization-sweep
```

The default sweep uses only the first 16 tasks in the fixed training split and
tests `lambda` in `{1e-2, 3e-3, 1e-3, 3e-4}` at NAG budgets from 0 through 500.
It computes a new high-accuracy reference for every task and regularization,
then plots normalized objective gaps. Validation and test tasks are never
loaded into the diagnostic. A predeclared rule recommends the largest
regularization for which the mean gap is at least `1e-1` after 40 iterations
but at most `1e-3` after 500 iterations. This selects problem difficulty before
learning and avoids tuning the task definition on learned validation results.

Artifacts are written to
`outputs/logistic/mnist_regularization_sweep/seed_92001/`: `summary.json`,
reference and trajectory CSVs, serialized oracle solutions, and
`regularization_sweep.png`.

Prepare the selected `lambda = 3e-3` benchmark without replacing the original:

```bash
.venv/bin/python -m experiments.run logistic-prepare-tasks \
  --l2-regularization 3e-3 \
  --output-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001
```

Prepare high-accuracy references for the fixed 24-task training prefix before
using an objective-gap meta-loss:

```bash
.venv/bin/python -m experiments.run logistic-prepare-training-oracles \
  --benchmark-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001 \
  --training-tasks 24
```

These references are computed only for training tasks. They do not expose
validation or test performance, and their gradient norms and strong-convexity
error certificates are saved alongside the solutions.

### Learned perturbation over logistic NAG

Run the initial full-data training and validation diagnostic with:

```bash
.venv/bin/python -m experiments.run logistic-smoke-all
```

The smoke configuration uses 24 training tasks, 8 model-selection tasks, two
tasks per meta-update, ten epochs, and 40 unrolled NAG iterations. Each task gradient
still processes all 60,000 images. The recurrent update has a degree-zero
envelope `c * gamma**t` with fixed `gamma = 0.9` and a learned positive `c`.
Its componentwise magnitude therefore converges geometrically to zero. The
validation evaluator uses all 19 validation tasks and exact reference
objectives; the test split remains untouched.

The evaluator unrolls 200 iterations and reports both the first iteration at
which learned NAG becomes worse in mean and the iterations required to reach
fixed normalized-gap tolerances. This long rollout is essential: a learned
short-horizon improvement can displace NAG's momentum state and produce a
later transient penalty even though the learned forcing eventually vanishes.

The publication-oriented horizon-100 configuration uses normalized objective
gaps instead of raw relative objectives. It averages
`(f_t - f*) / (f_0 - f*)` over the rollout and adds one copy of the terminal
normalized gap, preventing the irreducible value `f*` and numerous early
iterations from dominating the training signal:

```bash
.venv/bin/python -m experiments.run logistic-smoke-all \
  --benchmark-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001 \
  --run-dir outputs/logistic/mnist_partition_learning_smoke/lambda_3e-3_horizon100_gap_terminal1_seed_93001 \
  --training-horizon 100 \
  --evaluation-horizon 500 \
  --epochs 20 \
  --loss-mode normalized-gap-terminal \
  --training-oracles outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/training_oracles_24 \
  --terminal-gap-weight 1
```

To fine-tune that selected model specifically over the late-accuracy regime,
use a fresh optimizer, extend the differentiable rollout to 160 iterations,
and average trajectory losses only from iterations 100 through 160:

```bash
.venv/bin/python -m experiments.run logistic-smoke-all \
  --benchmark-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001 \
  --run-dir outputs/logistic/mnist_partition_learning_smoke/lambda_3e-3_horizon160_late100_ft_lr1e-3_seed_93001 \
  --training-horizon 160 \
  --evaluation-horizon 500 \
  --epochs 5 \
  --initialize-from outputs/logistic/mnist_partition_learning_smoke/lambda_3e-3_horizon100_gap_terminal1_seed_93001/best.pt \
  --learning-rate 1e-3 \
  --loss-mode normalized-gap-terminal \
  --training-oracles outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/training_oracles_24 \
  --terminal-gap-weight 1 \
  --loss-start-iteration 100
```

`--initialize-from` transfers only model parameters; optimizer and random
states start afresh and the source run is never modified. In contrast,
`--resume` restores the complete interrupted training state. The two options
are mutually exclusive.

To diagnose whether late rollout iterations supply a useful learning signal,
differentiate selected per-iteration objectives with respect to the learned
optimizer parameters:

```bash
.venv/bin/python -m experiments.run logistic-temporal-gradient-diagnostic \
  --checkpoint outputs/logistic/mnist_partition_learning_smoke/lambda_3e-3_horizon100_seed_93001/best.pt \
  --iterations 1,5,10,20,40,60,80,100
```

Confirm the selected `lambda = 3e-3` configuration across independent model
and dataloader seeds with:

```bash
.venv/bin/python -m experiments.run logistic-multiseed
```

The default protocol uses model seeds 93001, 93011, and 93021; each dataloader
seed is the corresponding model seed plus one. All other training choices are
held fixed. Completed compatible runs and 500-step validation evaluations are
reused, incomplete runs are resumed, and test performance is never read. The
aggregate reports per-seed crossover iterations, iterations to fixed objective
gap tolerances, cross-seed variation, and paired performance on the same 19
validation tasks.

Once the two-stage protocol is frozen, run its provenance-audited confirmation
with one command:

```bash
.venv/bin/python -m experiments.run logistic-confirm
```

This re-trains the previously contaminated seed 93001 under a separate
confirmation root, reuses only the audited seed 93011 and 93021 histories,
checks for exactly one validation record per epoch, hashes the selected
checkpoints, aggregates all three seeds, and applies the predeclared validation
gate. It does not read the test split. After the comparator set and reporting
rules are frozen, the same command can perform the one-time test evaluation:

```bash
.venv/bin/python -m experiments.run logistic-confirm --evaluate-test
```

The test flag is rejected whenever the validation gate fails.

### Faithful deterministic Loss-Guarded L2O comparator

Train and validate the LGL2O comparator with:

```bash
.venv/bin/python -m experiments.run logistic-lgl2o-all
```

The base learned optimizer is trained without a guard, following the setup of
Prémont-Schwarz, Vítků, and Feyereisl (2022): it is a coordinatewise optimizer
with shared parameters, two LSTM layers of 20 cells, a linear scalar update,
the log/sign gradient preprocessing of Andrychowicz et al. (2016), and a
100-step meta-training rollout. It has neither a hand-designed base step nor a
decay envelope.

At evaluation, deterministic LGL2O computes one proposal from that frozen
learned optimizer and one full-batch gradient-descent proposal with step
`1/L`. It evaluates the exact objective at both candidates and accepts the
lower-loss point independently for each task. Exact losses are used instead of
the paper's stochastic mini-batch approximation, preserving the deterministic
guard guarantee. The validation plot reports GD, NAG, unguarded L2O, LGL2O,
and the fraction of tasks for which the learned proposal is selected.

Training and evaluation can also be invoked separately:

```bash
.venv/bin/python -m experiments.run logistic-lgl2o-train
.venv/bin/python -m experiments.run logistic-lgl2o-evaluate
```

Test evaluation remains explicit and should not be used until the method and
comparison protocol are frozen:

```bash
.venv/bin/python -m experiments.run logistic-lgl2o-evaluate --split test
```

For the controlled comparison used in this manuscript, run the same full-vector
LSTM and the same two-stage protocol as the decaying learned-NAG method, but
replace `c * gamma**t` by the constant learned magnitude `c` and protect the
resulting nondecaying proposal with deterministic LGL2O:

```bash
.venv/bin/python -m experiments.run logistic-lgl2o-same-lstm
```

The default pairs model seed 93001 with the clean, confirmed decaying seed
93001 checkpoint. Architecture, features, initialization seed, training tasks,
batching, Stage-1 horizon 100/20 epochs, and Stage-2 late-window horizon 160/5
epochs are unchanged. Validation reports GD, NAG, the unguarded nondecaying
learned-NAG trajectory, its exact GD-guarded LGL2O trajectory, and the confirmed
decaying learned-NAG trajectory on the same 19 tasks. This is the primary
controlled ablation: vanishing convergence mechanism versus loss guarding.

### Reproducing the frozen MNIST test experiment

This section records the exact local protocol used for the manuscript result.
Run every command from the repository root. The reference environment was
Python 3.11.5 on macOS 15.7.7 (x86-64), with PyTorch 2.2.2, NumPy 1.26.4,
SciPy 1.17.1, and Matplotlib 3.11.1. Create an equivalent environment with:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-logistic-lock.txt
```

The experiment uses the 60,000 MNIST training images. Each image is flattened,
scaled to `[0,1]`, and augmented with a fixed feature equal to one for the
intercept. Every one of the 785 classifier parameters, including the intercept,
is L2 regularized. The 126 five-versus-five digit partitions are split once,
with seed 92001, into 88 training, 19 validation, and 19 test tasks. Meta-training
uses the fixed first 24 tasks of the training split, while checkpoint selection
uses the fixed first eight validation tasks. Final reporting uses all 19 test
tasks. No examples or labels are subsampled within a task.

Prepare the task family, high-accuracy references, and training-only feature
scales:

```bash
.venv/bin/python -m experiments.logistic.prepare_mnist_partition_benchmark \
  --data-dir outputs/datasets/mnist \
  --output-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001 \
  --sample-count 60000 --l2-regularization 0.003 --split-seed 92001 \
  --train-tasks 88 --validation-tasks 19 --test-tasks 19 \
  --oracle-splits validation,test --oracle-max-iterations 500 \
  --oracle-gradient-tolerance 1e-9 --threads 4 --download

.venv/bin/python -m experiments.logistic.prepare_training_oracles \
  --benchmark-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001 \
  --data-dir outputs/datasets/mnist \
  --output-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/training_oracles_24 \
  --training-tasks 24 --oracle-max-iterations 1000 \
  --oracle-gradient-tolerance 1e-9 --threads 4

.venv/bin/python -m experiments.logistic.prepare_feature_scales \
  --benchmark-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001 \
  --data-dir outputs/datasets/mnist \
  --output outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/feature_scales_train24_h160_q95.json \
  --train-task-limit 24 --horizon 160 --quantile 0.95 --threads 4
```

Train the exponentially decaying method for the three predeclared model seeds.
Stage 1 uses 20 epochs and a 100-step meta-training horizon. Stage 2 starts from
the selected Stage-1 checkpoint, resets the optimizer, and trains for five
epochs with a 160-step rollout and a loss window covering iterations 100--160:

```bash
.venv/bin/python -m experiments.logistic.run_two_stage_multiseed \
  --output-root outputs/logistic/mnist_partition_learning_fixed_features \
  --benchmark-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001 \
  --data-dir outputs/datasets/mnist \
  --training-oracles outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/training_oracles_24 \
  --feature-scales outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/feature_scales_train24_h160_q95.json \
  --model-seeds 93001,93011,93021 \
  --stage1-epochs 20 --stage1-horizon 100 --stage1-learning-rate 0.003 \
  --stage2-epochs 5 --stage2-horizon 160 --stage2-loss-start 100 \
  --stage2-learning-rate 0.001 --terminal-gap-weight 1 \
  --evaluation-horizon 500 --batch-size 2 --train-task-limit 24 \
  --validation-task-limit 8 --hidden-size 32 --gamma 0.9 \
  --initial-envelope 0.02 --threads 4 --reuse-existing
```

Train the otherwise identical nondecaying proposal and evaluate it both without
and with the deterministic exact-loss LGL2O guard. The command pairs each seed
with the matching decaying checkpoint:

```bash
.venv/bin/python -m experiments.logistic.run_same_lstm_lgl2o \
  --output-root outputs/logistic/lgl2o_same_lstm_fixed_features \
  --benchmark-dir outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001 \
  --data-dir outputs/datasets/mnist \
  --training-oracles outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/training_oracles_24 \
  --feature-scales outputs/logistic/mnist_partition_benchmark/lambda_3e-3_seed_92001/feature_scales_train24_h160_q95.json \
  --decaying-root outputs/logistic/mnist_partition_learning_fixed_features \
  --model-seeds 93001,93011,93021 \
  --stage1-epochs 20 --stage1-horizon 100 --stage1-learning-rate 0.003 \
  --stage2-epochs 5 --stage2-horizon 160 --stage2-loss-start 100 \
  --stage2-learning-rate 0.001 --terminal-gap-weight 1 \
  --evaluation-horizon 500 --batch-size 2 --train-task-limit 24 \
  --validation-task-limit 8 --hidden-size 32 --initial-envelope 0.02 \
  --threads 4 --reuse-existing
```

Create the validation figure and table, then freeze the one-time test protocol:

```bash
.venv/bin/python -m experiments.run logistic-lgl2o-aggregate \
  --run-root outputs/logistic/lgl2o_same_lstm_fixed_features \
  --split validation

.venv/bin/python -m experiments.run logistic-freeze-test-protocol
.venv/bin/python -m experiments.run logistic-freeze-test-protocol --validate-only
```

The frozen manifest is
`outputs/logistic/frozen_protocols/logistic_same_lstm_lgl2o_test_v1.json`.
It records all three exact test commands, task identities, hyperparameters,
checkpoint metadata, and SHA-256 hashes. Execute the three `test_command`
arrays from that file exactly once. Each evaluation saves `summary.json` and
`trajectories.npz`; these raw files are sufficient to regenerate every final
curve and table without repeating training or evaluation.

Recreate the final figure and table from those saved test trajectories:

```bash
.venv/bin/python -m experiments.run logistic-aggregate-frozen-test
```

The original frozen aggregator compared baseline arrays from separate
multithreaded CPU processes at an unnecessarily strict `1e-12` relative
tolerance. On the reference machine, harmless floating-point differences were
at most `2.89e-9` for GD and `1.69e-6` for NAG, although every frozen threshold
crossing was identical. The post-freeze command above does not alter any raw
trajectory or scientific choice. It requires identical threshold crossings,
bounds the maximum absolute discrepancy by `1e-5`, and stores the raw-file
hashes and repair rationale in the aggregate `summary.json`.

Final publication artifacts are written under
`outputs/logistic/lgl2o_same_lstm_fixed_features/lambda_3e-3_same_lstm_lgl2o/publication_test/`.
The objective-gap and guard-selection plots are exported as separate PDF/PNG
figures using LaTeX typography. The CSV/LaTeX threshold table, aggregate curve
CSV, and JSON summary are generated from the same saved `.npz` trajectories.
The `outputs/` tree is intentionally ignored by Git, so archive the frozen
manifest, checkpoints, raw test trajectories, and publication directory
alongside the paper before public release.

## NAG smoke experiment

Train:

```bash
.venv/bin/python -m experiments.run nag-smoke-train
```

Evaluate the best checkpoint on fixed unseen tasks:

```bash
.venv/bin/python -m experiments.run nag-smoke-evaluate
```

Train and evaluate sequentially:

```bash
.venv/bin/python -m experiments.run nag-smoke-all
```

The default run directory is `outputs/nag_smoke/seed_101`. Choose another with
`--run-dir`. Resume to a larger target epoch count with:

```bash
.venv/bin/python -m experiments.run nag-smoke-train \
  --run-dir outputs/nag_smoke/seed_101 \
  --epochs 30 \
  --resume
```

## MPC smoke experiment

Train:

```bash
.venv/bin/python -m experiments.run mpc-smoke-train
```

Open-loop evaluation:

```bash
.venv/bin/python -m experiments.run mpc-open-loop
```

Paired-disturbance closed-loop evaluation:

```bash
.venv/bin/python -m experiments.run mpc-closed-loop
```

Train and run both evaluations:

```bash
.venv/bin/python -m experiments.run mpc-smoke-all
```

The default run directory is `outputs/mpc_smoke/seed_201`. Closed-loop budgets,
trial count, and control horizon can be changed:

```bash
.venv/bin/python -m experiments.run mpc-closed-loop \
  --budgets 0,1,2,5,10,20,50 \
  --trials 200 \
  --control-horizon 30
```

## Quadcopter MPC baseline validation

Install the optional conventional QP solver once:

```bash
.venv/bin/python -m pip install -r requirements-mpc.txt
```

Then solve the 12-state, 4-input reference-tracking benchmark with projected
gradient descent, FISTA, and high-accuracy OSQP:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-baselines
```

This diagnostic does not use a learned optimizer. It writes a convergence and
predicted-trajectory plot, a JSON summary, and compressed raw arrays under
`outputs/mpc_quadcopter/baseline_validation/`.

The FISTA baseline is the standard accelerated proximal-gradient recursion
with step size `1 / L`; for the input-box indicator, its proximal operation is
the same exact clipping projection used by PGD.

### Fixed task distributions and budget profile

Create independently seeded train, validation, and test tasks and profile PGD
and FISTA on validation tasks:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-profile
```

The default spread is `0.5` for every split. Spread scales all base task
standard deviations and is saved with the generated tasks and summary. For
example, an in-distribution profile with a wider untouched test split is:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-profile \
  --train-spread 0.5 \
  --validation-spread 0.5 \
  --test-spread 1.0 \
  --evaluation-split validation
```

Only the selected split is evaluated. Validation is the default so optimizer
horizons can be selected without inspecting test performance.

### Learned perturbations over quadcopter PGD

Run the complete smoke training and validation evaluation:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-learn-all
```

Training uses a 20-iteration normalized objective-gap loss on the fixed
spread-`0.5` training tasks. Evaluation compares PGD, FISTA, and learned PGD
through 200 iterations on validation tasks and checks box feasibility and the
geometric perturbation envelope. The test split remains untouched unless
`--evaluation-split test` is explicitly requested.

### Time-varying quadcopter tracking

Evaluate the medium cold-start checkpoint on bounded smooth position/yaw
trajectories:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-trajectory-closed-loop
```

The default comparison uses cold-start PGD, FISTA, and learned PGD at 5, 10,
and 20 iterations per MPC step. A converged OSQP controller supplies the
closed-loop reference result. Initial states, full reference trajectories, and
process disturbances are paired exactly across all methods.

The evaluation writes `summary.json`, compressed raw trajectories, a
budget-performance plot, and a representative tracking plot under
`RUN_DIR/trajectory_closed_loop/`. A small diagnostic run can be launched with:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-trajectory-closed-loop \
  --budgets 2,5 \
  --trials 3 \
  --control-horizon 6
```

Add `--warm-start` only when intentionally testing the shifted previous-plan
initialization; cold start remains the default for this comparison.

Before training on trajectories, isolate reference-distribution shift with the
paired two-by-two ablation:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-reference-ablation
```

The four modes cross constant versus smooth references with yaw-only versus
full-pose targets. Every mode shares terminal targets, initial states,
disturbances, and iteration budgets. Smooth modes complete one cubic transition
and then hold the same terminal target. Results are written under
`RUN_DIR/reference_ablation/`.

### Constant-yaw OSQP rollout dataset

Generate the episode-disjoint pilot dataset representing the QPs that actually
occur during regulation:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-generate-rollout-data
```

The default pilot contains 64 training, 16 validation, and 16 test episodes,
with 30 QPs per episode. One quarter of the complete episodes are noise-free;
the others use seeded state-specific process disturbances. Targets,
disturbances, and noise-free episode masks use independent fixed seeds in each
split.

Each `.pt` split stores every QP state, constant yaw reference, disturbance,
full converged OSQP plan, oracle objective and residual, zero-start difficulty
statistics, applied action, and complete state/cost history. Episodes are never
split across datasets. The generator refuses to overwrite existing artifacts
and writes a JSON distribution summary and rollout profile plot beside the
three split files.

### Scale-aware rollout learning smoke test

Train on the QPs from the rollout dataset and evaluate on complete held-out
validation episodes:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-rollout-smoke-all
```

The trainer estimates one iterate, objective, and gradient scale from the
training split only. Those fixed scales preserve relative task magnitudes and
are serialized in every checkpoint. The evaluation reports normalized
objective gaps separately for initial, transient, and regulation QPs, then
replays the same held-out initial states, references, and disturbances for
PGD, FISTA, learned PGD, and OSQP in a cold-start closed loop.

The default command uses budgets 0, 5, 10, and 20. Budget zero evaluates the
shared cold start before any optimizer update, so the plots explicitly verify
that all first-order methods begin from the same objective. The test split is
left untouched. Training and evaluation can also be run separately:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-rollout-smoke-train
.venv/bin/python -m experiments.run \
  mpc-quadcopter-rollout-smoke-evaluate
```

### Larger rollout multiseed confirmation

Generate the 256/64/64-episode confirmation dataset without changing the task
distribution:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-generate-rollout-data \
  --output-dir \
  outputs/mpc_quadcopter/constant_yaw_rollout_confirm/seed_83001 \
  --train-episodes 256 \
  --validation-episodes 64 \
  --test-episodes 64
```

Train three independent model/dataloader seeds for 20 epochs and evaluate all
of them on the same 64 validation episodes:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-rollout-multiseed
```

The confirmation runner selects each seed's checkpoint by validation
metaloss, evaluates budgets 0, 5, 10, 20, 50, 100, and 200, and aggregates
paired closed-loop cost ratios and phase-wise open-loop objective gaps. Budget
zero is the computed common cold start. It reports the sample standard
deviation and full seed range. The test split is generated but never loaded by
this command.

### Training-horizon ablation: 20 versus 50 iterations

The default multiseed run above trains through 20 optimizer iterations. To
change **only** this unroll length to 50, keep the 256/64/64 dataset and run a
fresh, separate three-seed experiment:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-rollout-multiseed \
  --optimizer-horizon 50 --epochs 20 --train-only \
  --output-root outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256
```

This retains the same model/dataloader seeds, two-layer LSTM, exponential
factor `0.95`, optimizer settings, feature scaling, and training dataset. The
command trains or safely resumes each seed and saves `training_summary.json`.
It does not touch the previous 20-step checkpoints or use the test split.
Running the same command again reuses completed checkpoints after verifying
their saved configurations.

When ready for the same **validation-only** open-loop and closed-loop protocol
as the 20-step run, omit `--train-only`:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-rollout-multiseed \
  --optimizer-horizon 50 --epochs 20 \
  --output-root outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256
```

This reuses the three checkpoints and evaluates budgets 0, 5, 10, 20, 50,
100, and 200 on the same 64 validation episodes as the old run.

### Matching nondecaying proposal for the MPC LGL2O comparison

From the repository root, train the nondecaying proposal on the same saved
OSQP-rollout QPs as the 50-step decaying PGD model:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-nondecaying-train \
  --optimizer-horizon 50 --epochs 20 --seed-indices 0,1,2
```

This saves independent best and latest checkpoints, metrics, and the fixed
feature scales under
`outputs/mpc_quadcopter/constant_yaw_rollout_h50_nondecaying_multiseed_256/seed_8600{1,2,3}/`.
It automatically reuses completed runs or resumes incomplete runs after
checking the saved task, model, training, and seed configurations. It never
loads the test split. Training uses the identical normalized objective-gap
loss, Adam settings, 50-step unroll, and two-layer LSTM; only the learned
magnitude is constant rather than exponentially decaying. The LGL2O guard is
*not* part of training. At evaluation, `rollout_mpc_lgl2o` compares the exact
QP objective of the learned proposal against a projected-gradient fallback
from the same current point and accepts the better point (ties use fallback).
This guard has extra objective-evaluation cost, so runtime comparisons must
include it. No guarantee of pathwise dominance over an independent PGD
trajectory or improved closed-loop cost follows from the per-step guard.

Once the three nondecaying seeds have trained, run a short paired validation
check first (one episode, two MPC steps, and budgets up to two):

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-lgl2o-compare \
  --mode both --episodes 1 --control-horizon 2 \
  --qp-budgets 0,1,2 --closed-loop-budgets 0,1,2 \
  --output-dir outputs/mpc_quadcopter/lgl2o_validation_smoke
```

For full validation, use a separate directory. The open-loop diagnostic and
closed-loop run can be split so that the latter can resume safely:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-lgl2o-compare \
  --mode qp
.venv/bin/python -m experiments.run mpc-quadcopter-lgl2o-compare \
  --mode closed-loop --resume
```

The default is the 64-episode **validation** split, not test. Every method
starts each QP from zero. In closed loop, all four methods receive the same
saved initial state, constant-yaw reference, and disturbance sequence for
each episode, although their subsequent states differ because their actions
differ. The new figures add AugL2O and LGL2O to PGD and the decaying learned
PGD in separate objective-gap and closed-loop-cost plots (PNG and PDF). Raw
per-seed QP gaps, per-episode costs, solver times, guard acceptance decisions,
and checkpoint/dataset hashes are saved alongside the figures. The safeguard
uses the exact QP objective at each iteration; its extra evaluations are
included in recorded solver times.

To redraw log-scale closed-loop plots from the saved metrics without rerunning
any QPs or controllers:

```bash
.venv/bin/python -m experiments.mpc.evaluate_quadcopter_lgl2o_comparison \
  --plot-only
```

This saves linear- and log-scale positive-budget views, the full logarithmic
normalized-cost plot, and a log-scale relative excess-cost plot
(`C/C_OSQP - 1`) as PNG and PDF files.

For the paired **test** closed-loop comparison (64 episodes and 30 MPC steps),
run locally after fixing the validation choices:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-lgl2o-compare \
  --split test --mode closed-loop
```

This uses the same frozen three-seed checkpoints, cold starts, iteration
budgets, sampled episode initial states, references, and disturbances for PGD,
ExpL2O, AugL2O, and LGL2O. It saves results under
`outputs/mpc_quadcopter/constant_yaw_rollout_h50_lgl2o_test/`; if interrupted,
rerun the command with `--resume`. Legend labels and colors match the MNIST
comparison, with PGD taking the blue baseline slot and no NAG curve: PGD blue,
ExpL2O green, AugL2O red, LGL2O purple. The existing MPC test split was used
in earlier exploratory comparisons, so describe it transparently rather than
calling it never inspected.

For the same full-QP objective-gap diagnostic used in the recent plot, now on
the validation split and with the 50-step checkpoints, run after training:

```bash
.venv/bin/python -m experiments.mpc.evaluate_quadcopter_test_qp_gap \
  --split validation \
  --checkpoints \
    outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256/seed_86001/best.pt \
    outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256/seed_86002/best.pt \
    outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256/seed_86003/best.pt \
  --output-dir outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256/validation_qp_gap
```

Because the 50-step hypothesis arose after inspecting the earlier test plot,
this is an exploratory ablation. Select the horizon on validation; a final
publication estimate should use a genuinely untouched holdout.

To replace the three phase-specific QP panels with one pooled curve from the
**already saved** 50-step validation evaluations, run:

```bash
.venv/bin/python -m experiments.mpc.plot_quadcopter_pooled_qp_gap
```

This only reads the existing per-QP `raw_metrics.npz` files. It checks that all
seeds used the same 1,920 validation QPs, averages each QP's normalized
objective gap at every saved iteration budget, and plots PGD against the
three-seed learned-PGD mean and seed range. The PNG, vector SVG, and JSON
summary are saved under `constant_yaw_rollout_h50_multiseed_256/`.

For a compact two-panel figure combining that pooled QP diagnostic with the
paired closed-loop cost, again using only saved validation data, run:

```bash
.venv/bin/python -m experiments.mpc.plot_quadcopter_paper_validation
```

This writes `validation_qp_and_closed_loop.png`,
`validation_closed_loop_cost.png`, and vector SVGs in the same folder. Both
panels show the three-seed mean and light min--max seed band;
the band and the dashed OSQP reference are deliberately omitted from the
legend.

To evaluate the frozen 50-step checkpoints on all 64 saved **test** episodes,
use the same budgets and evaluator as for validation. This is a long run;
execute it locally, once per seed:

```bash
cd "/path/to/LinearlyConvergentL2O"
for seed in 86001 86002 86003; do
  .venv/bin/python -m experiments.mpc.evaluate_quadcopter_rollout_smoke \
    --checkpoint "outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256/seed_${seed}/best.pt" \
    --evaluation-split test --budgets 0,5,10,20,50,100,200 \
    --output-dir "outputs/mpc_quadcopter/constant_yaw_rollout_h50_multiseed_256/seed_${seed}/test_rollout_evaluation" || break
done
```

After all three complete, create the pooled QP and paired closed-loop figures
from their saved raw metrics and summaries, without rerunning the solvers:

```bash
.venv/bin/python -m experiments.mpc.plot_quadcopter_paper_validation --split test
```

The plotter checks that the split, episodes, baseline QPs, and iteration
budgets match across seeds. It saves `test_qp_and_closed_loop.png`,
`test_pooled_qp_gap.png`, and `test_closed_loop_cost.png` plus vector SVGs under
the horizon-50 run directory. All paper-comparison x axes span 0--200
iterations.
Because the horizon-50 ablation was chosen after viewing an earlier test plot,
this test-split result is informative but not a genuinely untouched final
holdout; a newly generated independent holdout is needed for that claim.

### Per-iteration learned correction to standard FISTA

This separate experiment keeps the existing PGD and standard FISTA baselines
unchanged. At each FISTA step, a two-layer LSTM reads the extrapolated point,
its objective, and gradient; its output is bounded by a learned positive
coefficient times `gamma**iteration` (default `gamma=0.90`). The correction is added to FISTA's
projected step, projected again onto the input box, and fed into the next
momentum update. A zero correction reproduces standard FISTA exactly.

Train on the same 256/64 episode-disjoint OSQP rollout dataset as learned PGD:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-fista-train \
  --run-dir outputs/mpc_quadcopter/learned_fista/seed_86001 \
  --training-horizon 100 --gamma 0.90 --epochs 20
```

This is a longer local run. For a quick pipeline check, use a new run directory
with `--epochs 2 --training-horizon 20 --train-episodes 8
--validation-episodes 4 --batch-size 32`. The default training loss averages
normalized objective gap over the differentiable rollout. An optional
`--late-stage-weight` adds a training-only penalty if the terminal objective
exceeds unmodified FISTA's; it defaults to zero because an initial small
ablation found it suppressed useful early corrections. The pilot also favored
`gamma=0.90` over `0.95` for retaining late-stage quality; both are exploratory
choices, not final hyperparameter claims. No objective check or
safeguard is used at inference. All settings and fixed training-only feature
scales are saved in the checkpoint.

Evaluate on paired validation episodes at both early and late budgets:

```bash
.venv/bin/python -m experiments.run mpc-quadcopter-fista-evaluate \
  --run-dir outputs/mpc_quadcopter/learned_fista/seed_86001 \
  --budgets 0,5,10,20,50,100,200
```

The evaluator saves `comparison.png`, `relative_to_fista.png`,
`summary.json`, and `paired_results.npz` under the run's `validation/`
directory. The first plot shows
closed-loop cost and initial/transient/regulation QP gaps, with iteration zero
included. `relative_to_fista.png` makes early gains and late regressions
explicit: values below one favor the learned method. Inspect the
50--200-iteration region separately: a decaying
correction does **not** by itself guarantee that every finite-horizon FISTA
iterate beats standard FISTA. The test split remains unopened.

### Closed-loop rollout distribution-shift diagnostic

Measure whether finite-budget controllers visit QPs that are poorly covered
by the OSQP rollout training set:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-rollout-shift
```

The diagnostic calibrates all feature scales, phase-matched nearest-neighbor
references, and empirical 0.5%--99.5% envelopes using `train.pt` only. It then
replays the same validation initial states, constant-yaw references, and
disturbances with OSQP, PGD, FISTA, and every selected learned-PGD checkpoint.
For approximate-controller states, OSQP is called after the trajectory has
been generated to provide objective-gap labels without altering that
trajectory. Outputs include `occupancy_shift.png`,
`shift_vs_performance.png`, per-episode CSV metrics, raw NumPy arrays, and a
JSON summary. The default command does not load the test split.

Quantify whether the measured shift is statistically associated with solver
and controller degradation without rerunning any trajectories:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-rollout-shift-association
```

QP-level Spearman associations rank episodes separately at every matched
control time before averaging, which controls for common temporal evolution.
Closed-loop associations compare paired episode ratios relative to OSQP.
Confidence intervals resample complete episodes, never individual correlated
QPs. Absolute and normalized objective gaps are reported separately because
the normalized gap can be distorted when the zero-start gap is small. The
analysis writes a forest plot, paired-episode scatter plot, CSV table, and JSON
summary beside the original shift artifacts.

### Multiseed training audit

Inspect the complete recorded train/validation histories and verify that each
`best.pt` checkpoint matches the minimum validation metaloss:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-rollout-training-audit
```

The audit plots metaloss, terminal normalized gap, projected-gradient
residual, pre-clipping gradient norm, augmentation magnitude, and the
difference between validation and online training metrics. It records selected
checkpoint epochs and provides a conservative recommendation about extending
training. Because only `best.pt` and `latest.pt` were retained in the current
runs, historical closed-loop performance cannot be reconstructed; future
extensions should retain periodic checkpoints if performance by training
epoch is required. The audit is read-only and does not load any dataset split.

### Paired 3D trajectory visualization

Render spatial trajectories and tracking-error histories directly from the
saved distribution-shift traces:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-trajectory-visualize
```

The default figure compares budgets 5, 10, and 20 for OSQP, PGD, FISTA, and
learned-PGD seed 86001. Episodes are selected without consulting learned
outcomes: one has OSQP cost closest to the validation median, and one has the
maximum PGD/FISTA cost ratio closest to its empirical 90th percentile at
budget 5. A JSON artifact records these rules and all displayed episode
metrics. The visualization is qualitative; aggregate paired statistics remain
the primary evidence.

### Batch-size-one online timing diagnostic

Test whether the short-iteration learned advantage survives a measured CPU
time comparison:

```bash
.venv/bin/python -m experiments.run \
  mpc-quadcopter-online-timing
```

This validation-only diagnostic compares PGD, diagonally preconditioned PGD,
FISTA, learned PGD, and a cached OSQP workspace under both zero and
shifted-plan initialization. Timing uses one CPU thread, batch size one,
discarded warm-up calls, repeated measurements, and raw per-QP records. The
constant condensed matrices and state-dependent QP assembly are outside the
timed region for all methods. OSQP workspace setup and factorization are also
excluded from online time and reported separately; its timed region includes
the linear-term update, explicit initialization, and solve.

Matched-time closed-loop rows use the learned method's median time at budgets
5, 10, and 20 as targets. Each analytic first-order method receives the
largest measured iteration budget that fits the same target. The solve-level
warm-start comparison uses a common shifted oracle plan, while closed-loop
controllers shift their own preceding plan. The command writes raw timing
records, a JSON summary, and an objective-gap-versus-time plot without loading
the test split.

### Paired test closed-loop cost versus actual solve time

The final PGD-versus-learned-PGD evaluation runs each controller on the same
held-out initial states, constant-yaw references, and process disturbances.
Each controller evolves its own states and solves its own receding-horizon QPs.
The default uses all 64 test episodes, all 30 control steps, the three frozen
rollout-trained checkpoints, and iteration budgets 5, 10, 20, 50, 100, and
200. Do not adjust budgets or checkpoints based on test results.

First verify the command with a short **validation-only** run:

```bash
cd "/path/to/LinearlyConvergentL2O"
.venv/bin/python -m experiments.run mpc-quadcopter-test-runtime \
  --split validation --episodes 2 --control-horizon 3 \
  --budgets 5,10 \
  --output-dir outputs/mpc_quadcopter/validation_closed_loop_runtime_smoke
```

Then run the frozen test comparison locally:

```bash
cd "/path/to/LinearlyConvergentL2O"
.venv/bin/python -m experiments.run mpc-quadcopter-test-runtime
```

The run prints progress after each budget and saves `raw_metrics.npz`,
`summary.json`, and `closed_loop_cost_vs_iterations.png` under
`outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256/`
`test_closed_loop_runtime_pgd_vs_learned/`. Existing results are not replaced
unless `--overwrite` is passed. The plot shows mean closed-loop cost relative
to the saved high-accuracy OSQP controller against iteration count. The green
line is the mean over three training seeds and the light band is their range;
individual-seed dots and the timing panel are omitted. The raw arrays retain
every episode cost and every individual control-step timing.
To redraw only this figure from the existing summary (without rerunning MPC):

```bash
.venv/bin/python -m experiments.mpc.evaluate_quadcopter_test_closed_loop_runtime --plot-only
```

To compare QP solution quality on the *same* held-out OSQP-rollout QPs, run:

```bash
.venv/bin/python -m experiments.mpc.evaluate_quadcopter_test_qp_gap
```

This second command does no training or closed-loop simulation. It saves raw
per-QP normalized objective gaps, a summary, and
`qp_normalized_gap_vs_iterations.png` under
`outputs/mpc_quadcopter/constant_yaw_rollout_multiseed_256/`
`test_qp_gap_pgd_vs_learned/`. The plotted gap is
`max(0, (f(U_k)-f_OSQP)/(f(U_0)-f_OSQP))`; all methods start at one at
iteration zero. The QPs are those encountered by the OSQP reference controller,
not the different QPs subsequently visited by each approximate controller in
the closed-loop comparison. For a quick preflight, pass `--episodes 2
--output-dir outputs/mpc_quadcopter/test_qp_gap_smoke`.
Pass `--plot-only` to redraw this figure from its saved `raw_metrics.npz`
without recomputing the QP trajectories.
An atomic `progress.npz` is also saved every eight episodes and at each
budget boundary. If interrupted, rerun the same command with `--resume`;
its manifest verifies that the dataset, checkpoints, budgets, and timing
configuration match before reusing completed episodes.

Timing uses one CPU thread, cold starts, and two discarded warm-up calls per
method. `solver_seconds` includes initialization, PGD steps, and all learned
feature/network computation; `online_seconds` additionally includes
state-dependent condensed-QP assembly. Both exclude plant simulation and
cost accounting. The learned-PGD inference kernel matches training: it
projects the PGD proposal, adds the decaying correction, and projects again.
The earlier validation timing diagnostic now uses this same faithful kernel.
Its previously saved timing figures were produced by the older projection
ordering and should be regenerated before citing them.

## Soft-constrained truncated-OSQP residual experiment

The separate `experiments/mpc_osqp_residual/` track asks whether a one-shot
learned correction can improve the control plan returned by OSQP before ADMM
has converged. It augments the quadcopter QP with soft bounds on all future
states and keeps the earlier MPC experiment and artifacts unchanged.

Run its train/validation smoke test with:

```bash
.venv/bin/python -m experiments.run mpc-osqp-residual-smoke
```

OSQP is cold-started independently on every QP and stopped after 10 iterations
by default. The model corrects only the control sequence; rotor-input bounds
are clipped exactly and the minimum feasible soft-state slack is reconstructed
analytically. The comparison uses a separately solved high-accuracy OSQP
solution only as an oracle. Results are written under
`outputs/mpc_osqp_residual/`. See
`experiments/mpc_osqp_residual/README.md` for the file-level design and direct
module command.

After the fixed-budget smoke test, train a single exponentially decaying
correction across several OSQP budgets with:

```bash
.venv/bin/python -m experiments.run mpc-osqp-residual-multibudget
```

This evaluates trained and held-out iteration counts and writes both
iteration-count and measured-time comparisons under
`outputs/mpc_osqp_residual/multibudget_seed_97001/`.

An explicitly unprojected diagnostic is also available:

```bash
.venv/bin/python -m experiments.run mpc-osqp-raw-primal-smoke
```

It perturbs OSQP's complete raw primal vector and measures whether the learned
vanishing correction reduces both Hessian-energy error and constraint
violation without clipping, slack reconstruction, projection, or a safeguard.

## Complete smoke pipeline

```bash
.venv/bin/python -m experiments.run smoke-all
```

This runs NAG training and evaluation followed by MPC training, open-loop
evaluation, and paired-disturbance closed-loop evaluation.

Training entry points refuse to append to an existing metrics file unless
`--resume` is explicitly supplied. The launcher never deletes or overwrites a
run directory.

## Output layout

Each training run produces:

```text
RUN_DIR/
├── metrics.jsonl
├── best.pt
└── latest.pt
```

NAG evaluation adds `evaluation/`. MPC evaluation adds
`open_loop_evaluation/` and `closed_loop_evaluation/`. Evaluation directories
contain plots, JSON summaries, and compressed raw trajectory arrays.
