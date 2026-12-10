# Data and interpretation

Start with `data/participants.csv` and `data/codebook.csv`. There is one row per
participant. Empty cells are not zero. The 1,213 rows are the cleaned analysis
sample retained after identity checks; earlier recruitment counts are aggregate
entries in `paper_tables.csv`.

The table includes numerical questionnaire responses, totals, branching status,
demographics, emotion recognition, card sorting, Trail Making, and 88 acoustic
measurements per speech prompt. Acoustic measurements such as pitch and loudness
are numerical summaries, not learned language embeddings. Raw task event logs,
audio, transcripts, embeddings and face images are not distributed here.

New random IDs link the shared files. Original survey/recruitment IDs, names,
dates, free text, private paths and the linkage key are excluded. Demographics
are retained as analysed, including age in years; removing direct identifiers
does not guarantee that every possible re-identification risk is eliminated.

## Outcomes and predictors

The primary classification registry contains:

| Outcome | Positive label |
|---|---|
| Anxiety, GAD-7 | Total ≥10; confirmed negative prescreen skips are negative |
| Depression, self-report HAM-D6 adaptation | Total ≥7; confirmed negative prescreen skips are negative |
| ADHD symptoms, ASRS-6 | Total ≥14 |
| Psychotic experiences, CAPE-P15 | Mean frequency ≥1.47 |
| Mania symptoms, ASRM | Total ≥6 |
| OCD symptoms, OCI-R | Total ≥21 |
| Insomnia, ISI | Total ≥15 |
| Social anxiety, Mini-SPIN | Total ≥6 |

These are questionnaire classifications, not confirmed diagnoses. The HAM-D6
self-report adaptation and exploratory CAPE cutoff need the qualifications in
the manuscript. Published questionnaire-versus-interview performance is context,
not a direct diagnostic comparison with the biomarker models. The reference
evidence and arithmetic are retained in `paper_tables.csv` and the rebuilt report.

Only confirmed negative prescreen skips become negative labels for the specified
binary outcomes. Unknown skips, missing totals and missing items remain missing.
Supplementary observed-only anxiety comparisons are separately labelled.
Self-reported diagnoses are excluded because the response question lacked a
“none” option.

Task predictors summarize accuracy, correct-response timing and relevant task
subdivisions. Demographics and acoustic features are separate predictor blocks.
The exact column lists and combinations are in `analysis/settings.json`; clinical
items and target scores are never used as task/speech predictors. Speech prompts
and cohort restrictions remain explicit even when two comparisons use the same
model type. `run.py --list` identifies analyses that have the required shared inputs.

## Evaluation

Five outer test groups rotate through the data, repeated three times. Each
participant is tested once per repetition, with all their recordings kept
together. Four inner groups select settings using only training participants.
Missing-value handling, scaling, projections, calibration and decision-threshold
selection are fitted using training data. Ensembles also learn their weights
inside the training data. The stored splits belong in `data/splits.json.gz`.

The original fitting implementations are included unchanged. The new resumable
runner is described in [BENCHMARK.md](BENCHMARK.md). Core, wider, neural and ensemble
procedures retain their separate configurations and uncertainty labels.

Selecting the best result from many evaluations can be optimistic. Confidence
intervals resample participants with their saved repeated test predictions;
they do not retrain models or correct for choosing a winner. Repetitions are
not additional independent participants.

## Reproduction scope

- **Shared participant data:** questionnaire scores, missingness, reliability,
  co-occurrence and fresh fitting of registered task/acoustic/demographic models.
- **Saved test predictions:** local displayed performance, including language
  analyses whose embeddings are excluded. This checks evaluation, not feature extraction.
- **Aggregate comparison results:** external dataset comparisons and explicitly
  labelled aggregate-only estimates. These are our summary results, not external
  participant records.

`run.py` rebuilds compact result plots, not the exact manuscript page layout.
`figure_points.csv` identifies each displayed point and its verification level.
`model_results.csv` retains alternatives to the selected winners for the eight
primary outcomes. `paper_tables.csv` stores table/row/column/value entries for
demographics, recruitment and reference evidence.

The paper's 12,120 core model evaluations belong to a larger programme. This
compact release covers the primary classification registry and recorded local
extensions; it is not every historical continuous-outcome or alternative-cutoff
experiment. Factorial mode extends all registered primary comparisons to the
requested model procedures without claiming those new runs were in the paper.

## External datasets

External participant data are not in the data package or GitHub repository.
Obtain them from their providers under their original terms:

- [EMU](https://emutivo.wpi.edu/datasets/): speech and PHQ-9/GAD-7.
- [UCLA CNP](https://openneuro.org/datasets/ds000030): cognition and clinical/questionnaire data.
- [NHANES](https://wwwn.cdc.gov/nchs/nhanes/): 2011–2012 and 2013–2014 cognition, PHQ-9 and demographics.
- [LEMON](https://doi.org/10.1038/sdata.2018.308): cognition, demographics and STAI trait anxiety; the cutoff is exploratory.
- [Kintsugi released scores](https://huggingface.co/datasets/KintsugiHealth/dam-dataset)
  and [DAM model](https://huggingface.co/KintsugiHealth/dam): developer-test scores
  and a separately released model. Calculating performance from those scores
  differs from applying DAM 3.1 to our own recordings. Original developer audio
  is not supplied here.

Optional `python analysis/fetch_external.py --output external_sources` downloads
pinned source tables and checks hashes. It does not upload data or refit every
external protocol. The included external method modules document column
allowlists and procedures; these are outside the new factorial runner.

Acoustic feature reference: Eyben et al. (2016), *The Geneva Minimalistic Acoustic
Parameter Set (GeMAPS) for Voice Research and Affective Computing*,
[doi:10.1109/TAFFC.2015.2457417](https://doi.org/10.1109/TAFFC.2015.2457417).

## Terms

Code is MIT-licensed. Separately shared study responses and our aggregate outputs
retain the release's CC BY 4.0 terms. Third-party datasets, instruments, software
and checkpoints retain their own licenses. Numeric responses do not include
questionnaire item wording. Cite the associated manuscript and this repository.
