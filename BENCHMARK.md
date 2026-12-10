# Running the benchmark

## Two different questions

`--mode paper` replays the registered eight primary classification outcomes and the selected extended evaluations. The registry includes 20 recorded local TabNet, TabPFN and ensemble follow-ups, including two supplementary observed-only anxiety comparisons. Extended methods were originally selective; they were not applied to every combination for the paper.

`--mode factorial` crosses the registered primary outcome/predictor/prompt/demographic/cohort combinations with `core`, `wider`, `tabnet`, `tabpfn` and `ensemble`. This is a **new extension** wherever an extended method was not previously run. It means all the specified combinations and candidate settings, not every imaginable model or hyperparameter. It does not add new clinical cutoffs, continuous targets or external participant datasets.

Repeated specifications with identical inputs, outcome and participants are deduplicated in factorial mode. Constant baselines run once, rather than acquiring meaningless neural/ensemble variants. Missing transcript embeddings create explicit `unavailable` entries; they are never silently replaced by different predictors.

## What each method does

| Method | Search or model selection inside training data |
|---|---|
| `core` | Four settings for each of logistic regression, RBF SVM, Extra-Trees, XGBoost and CatBoost. Reports each model type and the internally selected winner. |
| `wider` | The original frozen 100-setting search: 20 per core type. |
| `tabnet` | The original six width/step/learning-rate/epoch configurations. Epochs are fixed during a fit; outer test data are never used for early stopping. |
| `tabpfn` | The original 4/8/16 estimator settings, using a licensed local checkpoint. |
| `ensemble` | Equal probability averaging, learned nonnegative weights, regularized logistic stacking, and majority voting across the five core types. Base models are reselected inside training-only meta-folds. |

The original PCA alternatives for transcript embeddings are retained in the source methods. They are inapplicable to the shared non-text inputs; the runner uses the same non-text candidate restriction as the original neural evaluations. It does not treat duplicate PCA settings as additional substantive models.

All methods keep a participant's data together. The original five outer test groups are rotated and repeated three times. Four inner groups choose settings; training-only cross-fitting calibrates scores and chooses thresholds. Ensemble weights and stacking also use training data only. In a complete run, every participant has one held-out prediction per repetition. The same stored splits are used across model types for an analysis.

## A small first run

```sh
python setup_data.py --training
python benchmark.py plan --mode factorial --analyses A0894 --methods core,wider --run results/small
python benchmark.py work --run results/small --workers 1 --max-jobs 1
```

The last command completes at most one outer fold per worker. Run it again without `--max-jobs` to continue. Add `--core-models linear` when planning if only that core type is wanted. Ensembles require all five base types.

`--one-fold` creates an incomplete evaluation for an installation check. `--smoke` additionally reduces candidate settings and neural epochs. Both are explicitly labelled; neither can produce a final scientific estimate.

## TabNet

Use a separate environment if you wish to keep the core installation small:

```sh
python -m pip install -r requirements-tabnet.txt
python benchmark.py work --run results/factorial --methods tabnet --workers 1
```

Plans default to CPU. For a compatible NVIDIA GPU, specify `--device cuda` when planning and install the matching PyTorch build. The archived runs used PyTorch 2.5.1 with CUDA 12.1. One neural worker is the sensible starting point; additional processes share GPU memory.

## TabPFN

Use a **separate Python 3.10 environment** with `requirements-tabpfn.txt`: the recorded TabPFN runs used different SciPy/scikit-learn versions. Obtain a local checkpoint under its provider's license. No API key, cloud prediction or participant-data upload is used by this runner.

```sh
python -m pip install -r requirements-tabpfn.txt
python benchmark.py work --run results/factorial --methods tabpfn --checkpoint /path/to/model.ckpt --workers 1 --retry-failed
```

The original TabPFN 3 checkpoint SHA-256 is:

```text
d0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988
```

The original package version was `tabpfn==9.2.0`. Checkpoint choice and runtime package version are separate. We do not distribute the checkpoint. For a different checkpoint, provide `--checkpoint PATH` when creating a **factorial** plan; its hash is then frozen. Results with another checkpoint are new analyses, not exact historical reproductions. Python network connections are disabled during local TabPFN inference.

## Resuming, progress and outputs

- `queue.sqlite` tracks every outer fold, including unavailable, blocked or failed jobs. Workers claim jobs transactionally and do not duplicate completed folds.
- `events.jsonl` records progress and errors; inner-validation events are labelled separately from outer testing.
- `progress.json` gives current counts. Put a file named `PAUSE` in the run directory to stop between folds; remove it before resuming.
- `folds/` stores predictions, selected settings, test metrics and preprocessing audits, with checksums. Ensembles also save intermediate training stages.
- `python benchmark.py report --run results/factorial` writes `dashboard.html`, `model_results.csv` and separate `inner_selection.csv` diagnostics. Final estimates require all 15 outer folds; partial/smoke runs have no final score.

After resolving a missing dependency or checkpoint, use `work --retry-failed` for the relevant `--methods`. Dead workers on the same machine are recovered when work resumes; live workers are left alone. Changes to code, inputs or settings require a new run folder. Dependency versions are recorded per method and cannot change midway through that method's run.

Balanced accuracy is pooled across held-out people within each repetition and then averaged. Sensitivity and specificity follow the same procedure. Confidence intervals resample participants with all their repeated predictions 1,000 times. ROC AUC and average precision average outer-fold metrics. These intervals condition on saved predictions; they do not repeat training or correct for selecting the best result across the exploration.

## Scope of reproducibility

The original model implementations, settings and splits are provided. The compact report covers the paper's main classification results and selected supplementary summaries. It is not a copy of every historical continuous-outcome, exploratory-cutoff or external acquisition pipeline. External method modules and links are supplied, but the factorial runner operates on **our** separately shared participant table.

See `analysis/settings.json` for the input/outcome registry and `analysis/extensions.json` for recorded follow-up configurations and original dependency versions. Participant membership and split arrays are exclusively in `data/splits.json.gz`, outside this Git repository.
