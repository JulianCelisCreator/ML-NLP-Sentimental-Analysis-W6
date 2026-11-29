# Clinical evaluation of the selected model

Model: **roberta-base, full fine-tune, no dialogue context — seed run `rbase_full_ctx0_s43`** (selected on validation macro-F1).
Human reference: an expert scores macro-F1 0.719 against the majority of the other nine.

**Test macro-F1 0.586 (95% CI 0.550-0.628, bootstrap over 19 transcripts).**

## Per-class one-vs-rest metrics at the default decision (argmax)

| class   |   prevalence |   sensitivity |   specificity |   ppv |   npv |    f1 |   flag_rate |   tp |   fp |   fn |   tn |   roc_auc |   pr_auc |
|:--------|-------------:|--------------:|--------------:|------:|------:|------:|------------:|-----:|-----:|-----:|-----:|----------:|---------:|
| sustain |        0.126 |         0.387 |         0.943 | 0.493 | 0.914 | 0.434 |       0.099 |   36 |   37 |   57 |  608 |     0.754 |    0.463 |
| neutral |        0.63  |         0.826 |         0.575 | 0.768 | 0.66  | 0.796 |       0.678 |  384 |  116 |   81 |  157 |     0.739 |    0.779 |
| change  |        0.244 |         0.506 |         0.867 | 0.552 | 0.845 | 0.528 |       0.224 |   91 |   74 |   89 |  484 |     0.729 |    0.553 |

Expected calibration error (top-label, 15 bins): 0.120

## Operating points of the sustain detector

Prevalence in test: 12.6%.

| operating point (chosen on validation)   |   threshold |   test sensitivity |   test specificity |   test ppv |   test npv |   test f1 |   test flag_rate |
|:-----------------------------------------|------------:|-------------------:|-------------------:|-----------:|-----------:|----------:|-----------------:|
| specificity>=0.90                        |        0.32 |              0.462 |              0.927 |      0.478 |      0.923 |     0.47  |            0.122 |
| youden                                   |        0.08 |              0.634 |              0.845 |      0.371 |      0.941 |     0.468 |            0.215 |
| best_f1                                  |        0.46 |              0.398 |              0.944 |      0.507 |      0.916 |     0.446 |            0.099 |

## Operating points of the change detector

Prevalence in test: 24.4%.

| operating point (chosen on validation)   |   threshold |   test sensitivity |   test specificity |   test ppv |   test npv |   test f1 |   test flag_rate |
|:-----------------------------------------|------------:|-------------------:|-------------------:|-----------:|-----------:|----------:|-----------------:|
| sensitivity>=0.80                        |        0.04 |              0.844 |              0.272 |      0.272 |      0.844 |     0.412 |            0.756 |
| specificity>=0.90                        |        0.78 |              0.339 |              0.943 |      0.656 |      0.816 |     0.447 |            0.126 |
| youden                                   |        0.42 |              0.544 |              0.851 |      0.541 |      0.853 |     0.543 |            0.245 |
| best_f1                                  |        0.44 |              0.539 |              0.855 |      0.545 |      0.852 |     0.542 |            0.241 |

## Seed ensemble

Averaging the probabilities of the 3 seeds: test macro-F1 0.606, sustain F1 0.455, change F1 0.557, ECE 0.114.

(Calibration and session-level analyses below use the seed ensemble.)

## Calibration (temperature scaling)

T = 1.75 fitted on validation NLL. On test, ECE goes from 0.114 to 0.110 and NLL from 0.792 to 0.764; the decisions (argmax) and macro-F1 (0.606) do not change.

## Session level: % change talk

Across 18 test sessions, the model's expected change-talk ratio tracks the expert ratio with Spearman rho = 0.56 (p = 0.015), Pearson r = 0.55, mean absolute error 0.22. Session-level aggregates are the intended output for MI supervision.
