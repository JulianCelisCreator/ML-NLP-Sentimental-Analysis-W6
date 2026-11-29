# Workshop 6 — Medical domain adaptation: sentiment towards change in counselling dialogues

Team 4 — Machine Learning 2026-III, Universidad Distrital Francisco José de Caldas (Prof. Carlos A. Sierra).
Xiomara Salome Arias Arias, Julian David Celis Giraldo, Alejandro Gomez Moyano.

Workshops 1–5 classified the sentiment of 42,632 Disneyland reviews. Workshop 6 transfers that work to a clinical
psychology setting. In **motivational interviewing (MI)** sessions, the task is to classify each client utterance by its
attitude towards behaviour change. The labels come from MI experts in the AnnoMI dataset:

| AnnoMI talk type | Meaning                            | Sentiment class | Share |
|------------------|------------------------------------|-----------------|------:|
| sustain          | argues for the status quo          | negative (0)    | 11.2% |
| neutral          | no stance                          | neutral (1)     | 64.4% |
| change           | argues for change                  | positive (2)    | 24.4% |

The class order matches the Workshop 2 RoBERTa head, so the Disneyland model can be evaluated zero-shot and fine-tuned directly.

**Intended use:** feedback for therapist training and MI-fidelity monitoring. **It is not** a diagnostic tool.

## Results (test set, mean ± std over 3 seeds; every choice made on validation)

| Model | Test macro-F1 | Sustain sensitivity | Train time (GPU) |
|---|---:|---:|---:|
| **roberta-base, full fine-tune, no context (selected)** | **0.595 ± 0.008** | 0.42 | 104 s |
| roberta-base, full fine-tune, previous therapist turn as context | 0.576 ± 0.005 | 0.43 | 104 s |
| W2 Disneyland RoBERTa, full fine-tune (context) | 0.568 ± 0.007 | 0.46 | 97 s |
| W2 RoBERTa, top-4 layers fine-tuned | 0.567 ± 0.012 | 0.48 | 42 s |
| W2 RoBERTa, frozen encoder + new head | 0.546 ± 0.017 | 0.36 | 2 s (+25 s features) |
| TF-IDF + logistic regression (from scratch) | 0.541 | 0.37 | 13 s (CPU) |
| BiGRU (from scratch) | 0.508 ± 0.013 | 0.29 | 82 s (CPU) |
| W2 Disneyland RoBERTa, zero-shot | 0.334–0.354 | 0.11 | — |
| *Human expert vs the majority of 9 other experts* | *0.719* | | |

**What we found**
- **Generic pre-training transfers; the Disneyland fine-tuning does not add value.** The difference is −0.015
  macro-F1 (95% CI −0.06 to 0.04).
- **Zero-shot transfer fails**, because the label prior shifts from 80% positive to 64% neutral.
- **Dialogue context did not help.** Integrated Gradients shows the context model puts 64% of its attribution on the
  therapist turn when it predicts *neutral*, and leans on context more when it is wrong.
- **Class weights are the best imbalance strategy.** The Workshop 5 conditional WGAN-GP raises sustain sensitivity
  from 0.22 to 0.46 on frozen features, but it is not better than class weights (+0.005, n.s.) and costs 228 s against 2 s.
- **Generalisation:** the selected (no-context) model is stable on topics unseen in training (macro-F1 0.61 against
  0.60 on seen topics), while the context model drops from 0.60 to 0.53 because the therapist's wording carries topic
  shortcuts. Low-quality MI sessions are under-represented (38 test utterances, macro-F1 0.54).
- **Clinical use:** aggregated per session, the model's change-talk ratio tracks the experts' estimate (Spearman 0.56), so
  the intended use is session-level feedback for MI training and supervision, not decisions about individual patients.

**Report:** [`report/workshop_6/group4_medical_final_report.pdf`](report/workshop_6/group4_medical_final_report.pdf)
(source in the `.md` next to it; rebuild with `python scripts/build_report.py`). Master table W1-W6 with published
baselines: `runs/workshop6/evaluation/master_table.md`.

Full tables: `runs/workshop6/evaluation/` (`results_by_family.md`, `clinical_final.md`, `timing_by_family.md`,
`paired_tests.csv`, `subgroups.csv`, `figures/`). Qualitative review: `runs/workshop6/interpretability/*/cases.md`.

## Setup

Python 3.12–3.14 and Poetry.

```bash
poetry install            # analysis environment: pandas, scikit-learn, transformers, notebooks
```

`torch` is **not** declared in `pyproject.toml`, because its ROCm build is about 14 GB. Install the build that matches your
hardware into the same environment:

```bash
poetry run pip install torch --index-url https://download.pytorch.org/whl/rocm7.2   # AMD GPU (results were produced here)
poetry run pip install torch --index-url https://download.pytorch.org/whl/cu128     # NVIDIA GPU
poetry run pip install torch --index-url https://download.pytorch.org/whl/cpu       # CPU only (about 30x slower)
```

The results were produced on an AMD Radeon RX 9060 XT (ROCm 7.2, torch 2.14.1, bf16 autocast). The team's machine
reuses the Workshop 2 environment for this (`PYTHON=../segundo_taller/.venv/bin/python`). Transfer experiments also need the
Workshop 2 checkpoint at `../segundo_taller/checkpoints/model_best.pt`, which is Git LFS in the W2 repository.

## Reproduce

```bash
python -m src.medical_preprocessing      # downloads AnnoMI into data/annomi/raw and checks the fixed split
scripts/run_transfer_grid.sh             # every transfer run, ablation, baseline and the GAN comparison (resumable)
python -m src.evaluate_medical           # tables, clinical report, paired tests, subgroups, figures
python -m src.transfer --init roberta-base --strategy full --n-context 0 --seed 43 \
       --run-name final_rbase_full_ctx0_s43 --save-checkpoint true
python -m src.interpretability --checkpoint checkpoints/final_rbase_full_ctx0_s43.pt
python scripts/collect_previous_results.py   # freezes the W1-W5 numbers (needs the sibling workshop repositories)
python scripts/build_report.py               # renders the report PDF (poetry install --with report)
```

The exploratory analysis lives in `notebooks/01_annomi_eda.ipynb`, generated by `scripts/build_annomi_eda.py`.

## Checkpoint

The selected model is published as an asset of the GitHub release
[`v1.0-medical-final`](https://github.com/JulianCelisCreator/ML-NLP-Sentimental-Analysis-W6/releases/tag/v1.0-medical-final),
because at about 500 MB it is too large for the repository itself.

| File | Model | Size | SHA-256 |
|---|---|---|---|
| `final_rbase_full_ctx0_s43.pt` | roberta-base, full fine-tune, no context, seed 43 | 498,662,203 bytes | `efe0a21c8fba071c215506982b2864ddafa82c2d762f75a6f3bb7b5d5a3bc7ee` |

Download it into `checkpoints/` and check it with `sha256sum`. It reproduces its run exactly (test macro-F1 0.5857), and
it can also be regenerated with the `--save-checkpoint true` command above, because training is deterministic on the same
hardware. The checkpoint stores `state_dict`, the full `TransferConfig` and the label order (`sustain`, `neutral`, `change`).

## Layout

```
src/medical_preprocessing.py  AnnoMI loading, text cleaning options, dialogue context, transcript-grouped splits
src/medical_metrics.py        sensitivity/specificity/PPV/NPV, threshold sweeps, operating points, ECE, cluster bootstrap
src/transfer.py               zero-shot / frozen head / partial / full fine-tuning from W2 or roberta-base, with timings
src/baselines.py              from-scratch TF-IDF + logistic regression and BiGRU
src/gan_balancing.py          class weights vs oversampling vs SMOTE vs the Workshop 5 cWGAN-GP
src/evaluate_medical.py       aggregation, clinical report, paired tests, subgroups, figures
src/interpretability.py       Integrated Gradients token attributions and the qualitative case review
splits/                       the fixed train/validate/test split by transcript (93/21/19 sessions)
runs/workshop6/               metrics, predictions and logs of every run, plus evaluation and interpretability outputs
archive/ddxplus/              an earlier exploration of DDXPlus, superseded when the scope moved to psychology
```

## Data and licence

AnnoMI (Wu et al., ICASSP 2022; *Future Internet* 15(3):110, 2023) is described by its authors as publicly and
freely available for research; please cite both papers. It is downloaded from https://github.com/uccollab/AnnoMI
and is not redistributed here. The sessions are demonstration videos, often role-played, so results may not transfer to
real clinical recordings.
