# Behavioural marker review

Code for **Speech and behavioral tasks show limited agreement with mental health questionnaires**.

This repository contains code, settings and instructions. **Study data are kept separately in [this Google Drive folder](https://drive.google.com/drive/folders/1hrXHkLrwTHDT8QB0VW7CV80bpPE5MunK?usp=drive_link).**

## Get started

Download this repository using **Code → Download ZIP**, then unzip it. Install **Python 3.10** and open a terminal in the unzipped folder:

```sh
python -m venv .venv
```

Activate with `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS/Linux. Then:

```sh
python -m pip install -r requirements.txt
python setup_data.py
python run.py
```

Open **results/report.html** in a browser. This checks questionnaire scores, missingness, reliability, co-occurrence and saved test predictions, and rebuilds result summaries and plots. It does not retrain every model.

If automatic downloading fails, download the files from Drive and run `python setup_data.py --from PATH_TO_DOWNLOADED_FOLDER`. Each file is checked against its recorded checksum. Nothing is uploaded.

## Retrain one analysis

Fresh training also needs **splits.json.gz** in the data folder. It records the original participant groups and test splits; it belongs with the data, not in GitHub. It cannot be replaced by a new random split if the aim is exact reproduction.

If the downloader reports that this file is missing from Drive, obtain it from the maintainer. The seven CSV files are enough to rebuild the report, but fresh training must wait for the original split file.

```sh
python setup_data.py --training
python run.py --list --non-speech
python run.py --refit A0894 --model linear
```

The example repeats card sorting + demographics predicting CAPE-P15 classifications. Use `--model all` for all configured core model types, or `--one-fold` for an incomplete installation check.

## Run the broader exploration

The runner includes logistic regression, support vector machines, Extra-Trees, XGBoost, CatBoost, wider searches, **TabNet, TabPFN**, and four ensemble approaches. Start by creating a plan; this does not train anything.

```sh
python benchmark.py plan --mode paper --non-speech --run results/paper
python benchmark.py work --run results/paper --methods core,wider,ensemble --workers 2
python benchmark.py report --run results/paper
```

**Paper mode** uses the registered primary comparisons and recorded follow-ups. **Factorial mode** applies every requested method to every registered primary outcome/predictor/cohort combination, including combinations of extended models that were not run for the paper:

```sh
python benchmark.py plan --mode factorial --non-speech --run results/factorial
```

Plans show their size and unavailable inputs. Completed folds are saved; rerunning `work` resumes them. The full exploration is computationally substantial. Use `--analyses A0894`, `--outcomes cape_mean_ge1_47` or `--methods core,tabnet` to limit a plan. See **[BENCHMARK.md](BENCHMARK.md)** for neural-model installation, checkpoints, all ensemble methods and progress logs.

## What is shared?

- **Our study:** 1,213 participants, one row each, with questionnaire items/scores, branching status, demographics, task summaries and numerical acoustic features. `data/codebook.csv` explains every column.
- **No raw speech or language embeddings:** audio, transcripts and embeddings are excluded. Language models cannot be retrained from this release, but their saved test predictions can be checked. Acoustic models can use the supplied numerical summaries; raw feature extraction cannot be repeated.
- **No external participant datasets:** EMU, UCLA CNP, NHANES, LEMON and Kintsugi records are not redistributed. The shared tables retain our **aggregate comparison results**, not those datasets. Obtain external data from the [original providers](METHODS.md#external-datasets).

Only confirmed negative prescreen skips become negative binary labels for the specified GAD-7/HAM-D6 outcomes. Other missing values remain missing. These are questionnaire cutoffs, not confirmed diagnoses. Selecting the best result from many evaluations can be optimistic.

**[METHODS.md](METHODS.md)** explains the scope and interpretation. **[VALIDATION.md](VALIDATION.md)** records what has actually been checked. Code is MIT-licensed; our separately shared data have their own terms. This public account identifies a contributor and is not an anonymous review link.
