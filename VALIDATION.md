# What has been checked

Checked locally on 10 December 2026. These checks establish the release's
reproduction behaviour; they are not independent clinical validation.

## Shared data and reported results

The earlier full release passed 22,192 structural, linkage, privacy and integrity
checks. Its seven CSVs contain 1,213 participants and 354 participant columns.
All eight files (the seven CSVs and `splits.json.gz`) downloaded without signing
in from the linked Drive folder and matched the verified release byte for byte.
The split file is 8,283,777 bytes and has SHA-256
`1b67e40263873c363e7fba0314d96a2460dc9077e50178247499b0f4d4d1e754`.

Using this repository's separate code/data layout, a clean Python 3.10 installation
successfully rebuilt the report and checked:

- Questionnaire items, totals and branching labels.
- Eight internal-consistency estimates and eight headline uncertainty intervals.
- 276 displayed local estimates, using 268 distinct saved prediction sets.
- 84 disorder-co-occurrence comparisons and 23 clinical-reference calculations.

No external participant datasets are in the shared participant table or data
archive. External comparisons are retained as aggregate results; a fresh refit
of those comparisons requires data from the original providers.

## Fresh training

A previous full refit of **A0894, logistic regression: card sorting + demographics
predicting CAPE-P15 ≥1.47**, used 773 participants and all 15 outer folds.
All 2,319 repeated test predictions and probabilities matched the archived run
exactly in its original environment.

The new queue runner was then tested in a clean installation with the published
requirements. Its first test fold reproduced all 155 classifications. The
largest probability difference from the original environment was approximately
1.7 × 10⁻¹⁴, consistent with numerical rounding.

The wider search also completed a one-fold check. TabNet, local TabPFN 3 and
all four ensemble approaches completed reduced smoke evaluations. These confirm
that the execution paths work; their reduced settings and incomplete folds are
not scientific results. Neural checks used the existing licensed local checkpoint
and neural environments. No checkpoint or credential is distributed.

The fresh installation exposed an old thread-control library incompatibility;
the release uses `threadpoolctl==3.6.0`. Core and ensemble checks passed again
with that update. Historical dependency versions remain in the extension registry.

## Split preservation and runner checks

- All 2,612 original primary analysis definitions and 184 cohort plans are
  unchanged after separating code settings from participant split data.
- Two recorded supplementary ensemble definitions add one more split plan;
  the release has 185 plans in `splits.json.gz`.
- All shared plans were checked for disjoint training/test participants and
  complete rotating test coverage in every repetition.
- Preprocessing audits from the executed core, neural and ensemble checks used
  only outer-training participants.
- Two concurrent workers completed different jobs. Resuming completed queues
  left their prediction files and completion events unchanged.
- Seven focused tests passed, covering corrupt downloads, safe ZIP import,
  factorial coverage, preserved follow-ups, unavailable inputs, participant
  splits, and report completeness/integrity. A synthetic complete evaluation
  also checked final metric aggregation; partial evaluations had no final score.

Run the checks with `python -m unittest discover -s tests -v`. Data-dependent
checks are skipped if the separately shared data have not been installed.

The full factorial plan was enumerated but **not retrained for packaging**.
The non-speech plan contains 2,864 analysis/procedure pairs and 42,960 outer-fold
jobs; these are queue counts, not claims that all those new evaluations appeared
in the paper. Historical extended models were selective.

## Limits

This is not a fresh refit of every archived model. Language models require
withheld embeddings, speech feature extraction requires withheld audio, and
external participant datasets remain with their providers. Exact numerical
identity is not guaranteed across hardware or software versions. The original
split file is required for retraining; the seven CSV files suffice to rebuild
the report. Integrity checks do not replace review of participant consent or
third-party data terms.
