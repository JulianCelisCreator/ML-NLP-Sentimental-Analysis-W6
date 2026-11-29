"""Aggregate every Workshop 6 run into the comparison tables and the clinical evaluation.

Reads ``runs/workshop6/transfer/*/metrics.json`` and ``predictions.parquet`` (written by
src/transfer.py, src/baselines.py and src/gan_balancing.py) and writes ``runs/workshop6/evaluation/``:

* ``results_by_family.csv / .md``: mean +/- std over seeds of the test (and validation) metrics of
  each configuration; the model is *selected on validation macro-F1*, never on test.
* ``clinical_final.md``: the selected model with 95% cluster-bootstrap CIs (resampling transcripts),
  per-class sensitivity / specificity / PPV / NPV / ROC-AUC / PR-AUC, calibration, and the
  operating points of the *sustain* and *change* detectors. Thresholds are chosen on validation
  and then applied unchanged to test.
* ``paired_tests.csv``: paired cluster-bootstrap differences in macro-F1 for the key comparisons
  (transfer vs generic pre-training, transfer vs scratch, each ablation vs the reference).
* ``timing_by_family.csv / .md``: training time, epochs, seconds per epoch, feature extraction, GAN
  training, inference throughput and single-utterance latency, peak GPU memory and hardware.
* ``subgroups.csv``: macro-F1 and per-class sensitivity by topic seen/unseen in train, MI quality
  and utterance length.
* ``figures/``: threshold sweeps, ROC and PR curves, reliability diagram, confusion matrix,
  family comparison bar chart and subgroup chart.

    python -m src.evaluate_medical
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .medical_metrics import (CLASS_NAMES, cluster_bootstrap, expected_calibration_error, operating_points,
                              paired_bootstrap_delta, per_class_clinical, subgroup_metrics, summary_metrics,
                              threshold_sweep)
from .medical_preprocessing import load_splits, load_utterances

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "workshop6" / "transfer"
OUT = ROOT / "runs" / "workshop6" / "evaluation"
HUMAN_MACRO_F1 = 0.719   # each expert vs the majority of the other nine (EDA section 6)
COLORS = {"sustain": "#c0504d", "neutral": "#7f7f7f", "change": "#4f81bd"}
PROBA_COLS = ["p_sustain", "p_neutral", "p_change"]
KEY_METRICS = ["macro_f1", "accuracy", "cohen_kappa", "sustain_f1", "change_f1", "sustain_sensitivity",
               "sustain_specificity", "sustain_ppv", "sustain_npv", "change_sensitivity", "change_specificity",
               "change_ppv", "change_npv", "macro_roc_auc", "macro_pr_auc", "ece"]

FAMILY_LABELS = {
    "w2_zero_shot_ctx0": "W2 Disneyland RoBERTa, zero-shot, no context",
    "w2_zero_shot_ctx1": "W2 Disneyland RoBERTa, zero-shot, 1-turn context",
    "w2_head_ctx1": "W2 RoBERTa, frozen encoder + new head",
    "rbase_head_ctx1": "roberta-base, frozen encoder + new head",
    "w2_partial4_ctx1": "W2 RoBERTa, top-4 layers + head fine-tuned",
    "w2_full_ctx1": "W2 RoBERTa, full fine-tune (reference)",
    "rbase_full_ctx1": "roberta-base, full fine-tune (no Disneyland)",
    "w2_full_ctx0": "Ablation: no dialogue context",
    "rbase_full_ctx0": "roberta-base, full fine-tune, no dialogue context",
    "w2_full_ctx3": "Ablation: 3-turn context",
    "w2_full_ctx1_clean": "Ablation: fillers and non-verbal cues removed",
    "w2_full_ctx1_nobal": "Ablation: no class balancing",
    "w2_full_ctx1_overs": "Ablation: minority oversampling instead of class weights",
    "scratch_tfidf_lr": "Scratch: TF-IDF + logistic regression",
    "scratch_bigru": "Scratch: BiGRU (random embeddings)",
    "w2_head_ctx1_bal-none": "Frozen W2 features: no balancing",
    "w2_head_ctx1_bal-weights": "Frozen W2 features: class weights",
    "w2_head_ctx1_bal-oversample": "Frozen W2 features: oversampling",
    "w2_head_ctx1_bal-smote": "Frozen W2 features: SMOTE",
    "w2_head_ctx1_bal-gan": "Frozen W2 features: W5 cWGAN-GP synthetic minority",
}


def family_of(run: str) -> str:
    return re.sub(r"_s\d+$", "", run)


def load_runs() -> pd.DataFrame:
    rows = []
    for path in sorted(p for p in RUNS.glob("*/metrics.json") if not p.parent.name.startswith("final_")):
        rec = json.loads(path.read_text())
        row = {"run": rec["run"], "family": family_of(rec["run"]), "minutes": rec.get("minutes", np.nan),
               "trainable_params": rec.get("trainable_params", rec.get("config", {}).get("trainable_params", np.nan))}
        for split in ("validate", "test"):
            row.update({f"{split}_{k}": v for k, v in rec[split].items()})
        row.update({f"time_{k}": v for k, v in rec.get("timing", {}).items()})
        row["device_name"] = rec.get("hardware", {}).get("device_name", "")
        rows.append(row)
    return pd.DataFrame(rows)


def load_predictions(run: str) -> pd.DataFrame:
    return pd.read_parquet(RUNS / run / "predictions.parquet")


def family_table(runs: pd.DataFrame) -> pd.DataFrame:
    cols = [f"{s}_{m}" for s in ("validate", "test") for m in KEY_METRICS if f"{s}_{m}" in runs]
    g = runs.groupby("family")
    table = g[cols].mean().add_suffix("_mean").join(g[cols].std().add_suffix("_std")).join(g.size().rename("n_seeds"))
    table["description"] = [FAMILY_LABELS.get(f, f) for f in table.index]
    table["minutes_per_run"] = g["minutes"].mean()
    return table.sort_values("validate_macro_f1_mean", ascending=False)


TIME_COLS = {"time_train_s": "train time (s)", "time_epochs_run": "epochs run", "time_best_epoch": "best epoch",
             "time_s_per_epoch_mean": "s / epoch", "time_feature_extraction_s": "feature extraction (s)",
             "time_gan_train_s": "GAN training (s)", "time_train_samples_per_s": "train samples / s",
             "time_batched_ms_per_utterance": "inference ms / utterance (batched)",
             "time_single_latency_ms_median": "latency ms (1 utterance, median)",
             "time_peak_gpu_memory_mb": "peak GPU memory (MB)", "minutes": "total wall time (min)"}


def timing_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean (and std of the training time) over seeds of every timing measurement, per family."""
    cols = [c for c in TIME_COLS if c in runs]
    g = runs.groupby("family")
    out = g[cols].mean()
    if "time_train_s" in runs:
        out.insert(1, "train time std (s)", g["time_train_s"].std())
    out["trainable params"] = g["trainable_params"].first()
    out["hardware"] = g["device_name"].first()
    out = out.rename(columns=TIME_COLS)
    out.insert(0, "model", [FAMILY_LABELS.get(f, f) for f in out.index])
    return out.sort_values("train time (s)") if "train time (s)" in out else out


def fmt(table: pd.DataFrame, metrics=("macro_f1", "sustain_f1", "change_f1", "sustain_sensitivity",
                                       "change_sensitivity", "macro_roc_auc", "ece")) -> pd.DataFrame:
    out = pd.DataFrame(index=table.index)
    out["model"] = table["description"]
    out["seeds"] = table["n_seeds"]
    out["val macro-F1"] = table["validate_macro_f1_mean"].map("{:.3f}".format)
    for m in metrics:
        mean, std = table.get(f"test_{m}_mean"), table.get(f"test_{m}_std")
        if mean is None:
            continue
        out[f"test {m}"] = [f"{a:.3f}" + (f" ± {b:.3f}" if pd.notna(b) and n > 1 else "")
                            for a, b, n in zip(mean, std, table["n_seeds"])]
    return out


def pooled_predictions(runs: pd.DataFrame, family: str) -> pd.DataFrame:
    """Average the class probabilities of every seed of a family (a seed ensemble)."""
    members = runs.loc[runs.family == family, "run"].tolist()
    frames = [load_predictions(r) for r in members]
    base = frames[0].drop(columns=PROBA_COLS + ["y_pred"])
    probs = np.mean([f[PROBA_COLS].to_numpy() for f in frames], axis=0)
    base[PROBA_COLS] = probs
    base["y_pred"] = probs.argmax(1)
    return base


def representative_run(runs: pd.DataFrame, family: str) -> str:
    """The seed whose validation macro-F1 is the median of its family (not the best one)."""
    part = runs[runs.family == family].sort_values("validate_macro_f1")
    return part.iloc[len(part) // 2]["run"]


def add_subgroups(pred: pd.DataFrame) -> pd.DataFrame:
    splits = load_splits()
    utt = load_utterances("simple")
    train_topics = set(utt.loc[utt.transcript_id.map(splits).eq("train"), "topic"].astype(str))
    out = pred.copy()
    out["topic_in_train"] = np.where(out.topic.isin(train_topics), "seen topic", "unseen topic")
    out["length"] = pd.cut(out.n_words, [0, 3, 10, 25, np.inf], labels=["1-3 words", "4-10", "11-25", "26+"])
    return out


def clinical_report(pred: pd.DataFrame, name: str) -> tuple[str, dict]:
    val, test = pred[pred.split == "validate"], pred[pred.split == "test"]
    yv, yt = val.y_true.to_numpy(), test.y_true.to_numpy()
    pv, pt = val[PROBA_COLS].to_numpy(), test[PROBA_COLS].to_numpy()
    lines = [f"# Clinical evaluation of the selected model", "", f"Model: **{name}** (selected on validation macro-F1).",
             f"Human reference: an expert scores macro-F1 {HUMAN_MACRO_F1:.3f} against the majority of the other nine.", ""]
    point, lo, hi = cluster_bootstrap(yt, test.y_pred, test.transcript_id, n_boot=2000)
    lines += [f"**Test macro-F1 {point:.3f} (95% CI {lo:.3f}-{hi:.3f}, bootstrap over {test.transcript_id.nunique()} transcripts).**", ""]
    clin = per_class_clinical(yt, test.y_pred.to_numpy(), pt)
    lines += ["## Per-class one-vs-rest metrics at the default decision (argmax)", "", clin.round(3).to_markdown(), ""]
    ece = expected_calibration_error(yt, pt)
    lines += [f"Expected calibration error (top-label, 15 bins): {ece:.3f}", ""]
    ops = {}
    for c, cname in ((0, "sustain"), (2, "change")):
        sweep_v = threshold_sweep(yv, pv[:, c], c)
        picks = operating_points(sweep_v, min_sensitivity=0.80, min_specificity=0.90)
        rows = []
        for label, r in picks.iterrows():
            t = float(r.threshold)
            test_m = threshold_sweep(yt, pt[:, c], c, np.array([t])).iloc[0]
            rows.append({"operating point (chosen on validation)": label, "threshold": t,
                         **{f"test {k}": test_m[k] for k in ("sensitivity", "specificity", "ppv", "npv", "f1", "flag_rate")}})
        tab = pd.DataFrame(rows).set_index("operating point (chosen on validation)")
        ops[cname] = tab
        lines += [f"## Operating points of the {cname} detector", "",
                  f"Prevalence in test: {np.mean(yt == c):.1%}.", "", tab.round(3).to_markdown(), ""]
    return "\n".join(lines), ops


def figures(pred: pd.DataFrame, name: str, fig_dir: Path) -> None:
    test = pred[pred.split == "test"]
    yt, pt = test.y_true.to_numpy(), test[PROBA_COLS].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for c, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(yt == c, pt[:, c])
        prec, rec, _ = precision_recall_curve(yt == c, pt[:, c])
        clin = per_class_clinical(yt, test.y_pred.to_numpy(), pt)
        axes[0].plot(fpr, tpr, color=COLORS[cname], label=f"{cname} (AUC {clin.loc[cname, 'roc_auc']:.2f})")
        axes[1].plot(rec, prec, color=COLORS[cname], label=f"{cname} (AP {clin.loc[cname, 'pr_auc']:.2f})")
        axes[1].axhline(np.mean(yt == c), color=COLORS[cname], ls=":", lw=1)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set(xlabel="1 - specificity", ylabel="sensitivity", title="ROC (one-vs-rest, test)")
    axes[1].set(xlabel="sensitivity (recall)", ylabel="PPV (precision)", title="Precision-recall (dotted = prevalence)")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.suptitle(name, fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "roc_pr.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (c, cname) in zip(axes, ((0, "sustain"), (2, "change"))):
        sw = threshold_sweep(yt, pt[:, c], c)
        for k, ls in (("sensitivity", "-"), ("specificity", "--"), ("ppv", "-."), ("npv", ":")):
            ax.plot(sw.threshold, sw[k], ls, label=k.upper() if len(k) == 3 else k, color=COLORS[cname] if k == "sensitivity" else None)
        ax.set(xlabel=f"threshold on p({cname})", title=f"{cname} detector: threshold sweep (test)", ylim=(0, 1.02))
        ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "threshold_sweep.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cm = confusion_matrix(yt, test.y_pred, labels=[0, 1, 2], normalize="true")
    im = axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > 0.5 else "black")
    axes[0].set(xticks=range(3), yticks=range(3), xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                xlabel="predicted", ylabel="true", title="Confusion matrix (row-normalised, test)")
    conf, correct = pt.max(1), pt.argmax(1) == yt
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
    acc = [correct[idx == b].mean() if np.any(idx == b) else np.nan for b in range(10)]
    mid = (bins[:-1] + bins[1:]) / 2
    axes[1].bar(mid, acc, width=0.09, color="#4f81bd", alpha=0.7, label="accuracy")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
    axes[1].set(xlabel="confidence (max probability)", ylabel="accuracy",
                title=f"Reliability diagram (ECE {expected_calibration_error(yt, pt):.3f})")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "confusion_calibration.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------------ calibration
def fit_temperature(proba_val: np.ndarray, y_val: np.ndarray) -> float:
    """Temperature T minimising validation NLL of softmax(log p / T) (Guo et al., 2017).

    log p equals the logits up to a per-row constant, which softmax ignores, so saved probabilities suffice.
    """
    from scipy.optimize import minimize_scalar
    logits = np.log(np.clip(proba_val, 1e-12, 1))

    def nll(t):
        z = logits / t
        z = z - z.max(1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -logp[np.arange(len(y_val)), y_val].mean()

    return float(minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded").x)


def apply_temperature(proba: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(proba, 1e-12, 1)) / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def calibration_section(pred: pd.DataFrame, fig_dir: Path) -> tuple[str, dict]:
    val, test = pred[pred.split == "validate"], pred[pred.split == "test"]
    t = fit_temperature(val[PROBA_COLS].to_numpy(), val.y_true.to_numpy())
    yt, pt = test.y_true.to_numpy(), test[PROBA_COLS].to_numpy()
    pc = apply_temperature(pt, t)
    before, after = summary_metrics(yt, pt.argmax(1), pt), summary_metrics(yt, pc.argmax(1), pc)
    res = {"temperature": t, "ece_before": before["ece"], "ece_after": after["ece"], "nll_before": before["nll"],
           "nll_after": after["nll"], "macro_f1": before["macro_f1"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, (name, p) in zip(axes, (("before", pt), (f"after (T = {t:.2f})", pc))):
        conf, correct = p.max(1), p.argmax(1) == yt
        idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
        acc = [correct[idx == b].mean() if np.any(idx == b) else np.nan for b in range(10)]
        ax.bar((bins[:-1] + bins[1:]) / 2, acc, width=0.09, color="#4f81bd", alpha=0.7)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(xlabel="confidence", title=f"{name}: ECE {expected_calibration_error(yt, p):.3f}")
    axes[0].set_ylabel("accuracy")
    fig.suptitle("Temperature scaling fitted on validation, evaluated on test", fontsize=10)
    fig.tight_layout(); fig.savefig(fig_dir / "temperature_scaling.png", dpi=130); plt.close(fig)
    text = (f"\n## Calibration (temperature scaling)\n\nT = {t:.2f} fitted on validation NLL. On test, ECE goes from "
            f"{before['ece']:.3f} to {after['ece']:.3f} and NLL from {before['nll']:.3f} to {after['nll']:.3f}; "
            f"the decisions (argmax) and macro-F1 ({before['macro_f1']:.3f}) do not change.\n")
    return text, res


# ------------------------------------------------------------------ session level
def session_level(pred: pd.DataFrame, fig_dir: Path) -> tuple[str, dict]:
    """Per-session change-talk ratio change / (change + sustain): expert labels vs model estimate.

    The model estimate sums the predicted probabilities (expected counts), which is less noisy than counting
    argmax decisions. This is the quantity an MI supervisor would look at.
    """
    test = pred[pred.split == "test"]
    g = test.groupby("transcript_id")
    sess = pd.DataFrame({
        "n": g.size(), "quality": g.mi_quality.first(),
        "true_change": g.apply(lambda d: (d.y_true == 2).sum()), "true_sustain": g.apply(lambda d: (d.y_true == 0).sum()),
        "pred_change": g.p_change.sum(), "pred_sustain": g.p_sustain.sum()})
    sess = sess[(sess.true_change + sess.true_sustain) > 0]
    sess["true_ratio"] = sess.true_change / (sess.true_change + sess.true_sustain)
    sess["pred_ratio"] = sess.pred_change / (sess.pred_change + sess.pred_sustain)
    from scipy.stats import pearsonr, spearmanr
    rho, p_rho = spearmanr(sess.true_ratio, sess.pred_ratio)
    r, _ = pearsonr(sess.true_ratio, sess.pred_ratio)
    mae = float((sess.true_ratio - sess.pred_ratio).abs().mean())
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for q, col in (("high", "#4f81bd"), ("low", "#c0504d")):
        part = sess[sess.quality == q]
        ax.scatter(part.true_ratio, part.pred_ratio, s=20 + part.n, color=col, alpha=0.7, label=f"{q}-quality MI")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="expert % change talk  change / (change + sustain)", ylabel="model estimate",
           title=f"Test sessions (n={len(sess)}): Spearman {rho:.2f}, MAE {mae:.2f}")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "session_change_ratio.png", dpi=130); plt.close(fig)
    res = {"n_sessions": int(len(sess)), "spearman": float(rho), "spearman_p": float(p_rho), "pearson": float(r), "mae": mae}
    text = (f"\n## Session level: % change talk\n\nAcross {len(sess)} test sessions, the model's expected change-talk ratio "
            f"tracks the expert ratio with Spearman rho = {rho:.2f} (p = {p_rho:.3f}), Pearson r = {r:.2f}, mean absolute "
            f"error {mae:.2f}. Session-level aggregates are the intended output for MI supervision.\n")
    return text, res


# ------------------------------------------------------------------ master table
def master_table(runs: pd.DataFrame, table: pd.DataFrame) -> str:
    """W1-W5 (Disneyland) + W6 configurations + published AnnoMI baselines + human agreement, and a second table
    with clinical metrics of the main W6 models at several operating points (thresholds chosen on validation)."""
    prev = json.loads((ROOT / "runs" / "workshop6" / "previous_results.json").read_text())["rows"]
    rows = []
    for r in prev:
        if r["workshop"] in ("W1", "W2", "W4", "W5"):
            rows.append({"workshop": r["workshop"], "domain": "Disneyland reviews (3-class sentiment)", "method": r["model"],
                         "macro-F1": r.get("macro_f1"), "accuracy": r.get("accuracy"), "AUC": r.get("auc_roc"),
                         "negative/sustain sensitivity": r.get("negative_recall")})
        elif r["workshop"] == "W3":
            rows.append({"workshop": "W3", "domain": "Disneyland visitor dialogue (RL)", "method": r["model"],
                         "note": f"satisfied {r['satisfied_rate']:.1%}, complaints resolved {r['complaints_resolved']:.1%}"})
    key = [("w2_zero_shot_ctx1", "W2 Disneyland RoBERTa, zero-shot"), ("w2_head_ctx1", "W2 RoBERTa, frozen encoder"),
           ("w2_partial4_ctx1", "W2 RoBERTa, top-4 layers"), ("w2_full_ctx1", "W2 RoBERTa, full fine-tune"),
           ("w2_full_ctx0", "W2 RoBERTa, full fine-tune, no context"), ("rbase_full_ctx1", "roberta-base, full fine-tune"),
           ("rbase_full_ctx0", "roberta-base, full fine-tune, no context (SELECTED)"),
           ("w2_head_ctx1_bal-gan", "W2 frozen + W5 cWGAN-GP minority synthesis"), ("scratch_tfidf_lr", "TF-IDF + LR (scratch)"),
           ("scratch_bigru", "BiGRU (scratch)")]
    for fam, label in key:
        if fam not in table.index:
            continue
        t = table.loc[fam]
        sd = t.get("test_macro_f1_std")
        rows.append({"workshop": "W6", "domain": "AnnoMI client talk type", "method": label,
                     "macro-F1": t["test_macro_f1_mean"], "macro-F1 std": sd if pd.notna(sd) else None,
                     "accuracy": t["test_accuracy_mean"], "AUC": t["test_macro_roc_auc_mean"],
                     "negative/sustain sensitivity": t["test_sustain_sensitivity_mean"],
                     "sustain specificity": t["test_sustain_specificity_mean"], "sustain PPV": t["test_sustain_ppv_mean"],
                     "sustain NPV": t["test_sustain_npv_mean"]})
    for r in prev:
        if r["workshop"] in ("Published", "Human"):
            rows.append({"workshop": r["workshop"], "domain": "AnnoMI client talk type", "method": r["model"],
                         "macro-F1": r["macro_f1"], "note": r.get("protocol", "")})
    mt = pd.DataFrame(rows)
    mt.to_csv(OUT / "master_table.csv", index=False)

    # Clinical metrics at several operating points for the main W6 models (seed ensembles).
    op_rows = []
    for fam, label in key:
        if fam not in table.index:
            continue
        p = pooled_predictions(runs, fam)
        val, test = p[p.split == "validate"], p[p.split == "test"]
        for c, cname in ((0, "sustain"), (2, "change")):
            sweep = threshold_sweep(val.y_true.to_numpy(), val[PROBA_COLS[c]].to_numpy(), c)
            picks = operating_points(sweep, min_sensitivity=0.80, min_specificity=0.90)
            thresholds = {"argmax": None, **{k: float(v.threshold) for k, v in picks.iterrows() if k != "best_f1"}}
            for name, thr in thresholds.items():
                flag = (test.y_pred.to_numpy() == c) if thr is None else (test[PROBA_COLS[c]].to_numpy() >= thr)
                from .medical_metrics import binary_clinical
                m = binary_clinical(test.y_true.to_numpy() == c, flag)
                op_rows.append({"method": label, "detector": cname, "operating point": name,
                                "threshold": "argmax" if thr is None else round(thr, 2),
                                **{k: m[k] for k in ("sensitivity", "specificity", "ppv", "npv", "flag_rate")}})
    ops = pd.DataFrame(op_rows)
    ops.to_csv(OUT / "master_operating_points.csv", index=False)
    md = ["# Master comparison table (W1-W6, published baselines, human agreement)", "",
          "Disneyland rows (W1-W5) are a different task and dataset: they show where the techniques come from, not a "
          "like-for-like comparison. W6 rows are test means over 3 seeds; published AnnoMI numbers use 5-fold "
          "cross-validation, so they are indicative.", "", mt.round(3).astype(object).where(mt.notna(), "—").to_markdown(index=False), "",
          "## Clinical metrics at several operating points (W6, seed ensembles, thresholds chosen on validation)", "",
          ops.round(3).to_markdown(index=False), ""]
    text = "\n".join(md)
    (OUT / "master_table.md").write_text(text)
    return text


def comparison_figure(table: pd.DataFrame, fig_dir: Path) -> None:
    t = table.sort_values("test_macro_f1_mean")
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(t) + 1))
    colors = ["#c0504d" if f.startswith("scratch") else "#a6a6a6" if "zero_shot" in f else
              "#9bbb59" if "bal-" in f else "#4f81bd" for f in t.index]
    ax.barh(t["description"], t["test_macro_f1_mean"], xerr=t["test_macro_f1_std"].fillna(0), color=colors)
    ax.axvline(HUMAN_MACRO_F1, color="k", ls="--", lw=1)
    ax.text(HUMAN_MACRO_F1, -0.9, " human expert", fontsize=8)
    ax.set_xlabel("test macro-F1 (mean ± std over seeds)")
    ax.set_title("Workshop 6: all configurations")
    fig.tight_layout(); fig.savefig(fig_dir / "family_comparison.png", dpi=130); plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    runs = load_runs()
    table = family_table(runs)
    table.to_csv(OUT / "results_by_family.csv")
    (OUT / "results_by_family.md").write_text(fmt(table).to_markdown() + "\n")
    print(fmt(table).to_string())
    comparison_figure(table, fig_dir)
    times = timing_table(runs)
    times.to_csv(OUT / "timing_by_family.csv")
    (OUT / "timing_by_family.md").write_text(times.round(2).to_markdown() + "\n")
    print(times.round(2).to_string())

    trained = table[~table.index.str.contains("zero_shot") & ~table.index.str.startswith("scratch")]
    best_family = trained.index[0]
    rep = representative_run(runs, best_family)
    pred = load_predictions(rep)
    text, _ = clinical_report(pred, f"{FAMILY_LABELS.get(best_family, best_family)} — seed run `{rep}`")
    if (runs.family == best_family).sum() > 1:
        ens = pooled_predictions(runs, best_family)
        te = ens[ens.split == "test"]
        m = summary_metrics(te.y_true, te.y_pred, te[PROBA_COLS].to_numpy())
        text += f"\n## Seed ensemble\n\nAveraging the probabilities of the {(runs.family == best_family).sum()} seeds: " \
                f"test macro-F1 {m['macro_f1']:.3f}, sustain F1 {m['sustain_f1']:.3f}, change F1 {m['change_f1']:.3f}, ECE {m['ece']:.3f}.\n"
    ens_best = pooled_predictions(runs, best_family)
    cal_text, cal = calibration_section(ens_best, fig_dir)
    ses_text, ses = session_level(ens_best, fig_dir)
    text += "\n(Calibration and session-level analyses below use the seed ensemble.)\n" + cal_text + ses_text
    (OUT / "clinical_final.md").write_text(text)
    (OUT / "extra_analyses.json").write_text(json.dumps({"calibration": cal, "session_level": ses}, indent=1))
    print(cal, ses)
    figures(pred, rep, fig_dir)
    master_table(runs, table)

    # Paired comparisons on the test set (same utterances), cluster bootstrap over transcripts.
    ref = "w2_full_ctx1"
    pairs = [(best_family, "rbase_full_ctx1"), (ref, "rbase_full_ctx1"), (ref, "scratch_tfidf_lr"),
             (ref, "scratch_bigru"), (ref, "w2_zero_shot_ctx1"), (ref, "w2_head_ctx1"), (ref, "w2_partial4_ctx1"),
             (ref, "w2_full_ctx0"), (ref, "w2_full_ctx3"), (ref, "w2_full_ctx1_clean"), (ref, "w2_full_ctx1_nobal"),
             (ref, "w2_full_ctx1_overs"), ("w2_head_ctx1_bal-gan", "w2_head_ctx1_bal-weights"),
             ("w2_head_ctx1_bal-gan", "w2_head_ctx1_bal-none"), ("w2_head_ctx1_bal-smote", "w2_head_ctx1_bal-weights")]
    rows = []
    for a, b in pairs:
        if a == b or a not in table.index or b not in table.index:
            continue
        pa, pb = pooled_predictions(runs, a), pooled_predictions(runs, b)
        ta, tb = pa[pa.split == "test"], pb[pb.split == "test"]
        assert (ta.utterance_id.to_numpy() == tb.utterance_id.to_numpy()).all()
        d = paired_bootstrap_delta(ta.y_true, ta.y_pred, tb.y_pred, ta.transcript_id, n_boot=2000)
        rows.append({"A": a, "B": b, **d})
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / "paired_tests.csv", index=False)
    print(paired.round(4).to_string())

    # Subgroups of the selected model, plus the W2 zero-shot and TF-IDF for contrast.
    sub_rows = []
    for fam in dict.fromkeys([best_family, "w2_full_ctx1", "rbase_full_ctx1", "scratch_tfidf_lr", "w2_zero_shot_ctx1"]):
        if fam not in table.index:
            continue
        p = add_subgroups(pooled_predictions(runs, fam))
        p = p[p.split == "test"]
        for col in ("topic_in_train", "mi_quality", "length"):
            s = subgroup_metrics(p, col, min_size=20).reset_index().rename(columns={col: "group"})
            s.insert(0, "variable", col)
            s.insert(0, "family", fam)
            sub_rows.append(s)
    subs = pd.concat(sub_rows, ignore_index=True)
    subs.to_csv(OUT / "subgroups.csv", index=False)
    best_sub = subs[subs.family == best_family]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(best_sub.variable + ": " + best_sub.group.astype(str), best_sub.macro_f1, color="#4f81bd")
    for i, (v, n) in enumerate(zip(best_sub.macro_f1, best_sub.n)):
        ax.text(v, i, f" {v:.2f} (n={n})", va="center", fontsize=8)
    ax.set_xlim(0, 1); ax.set_xlabel("test macro-F1 (seed ensemble)"); ax.set_title("Subgroup performance of the selected model")
    fig.tight_layout(); fig.savefig(fig_dir / "subgroups.png", dpi=130); plt.close(fig)
    print(best_sub.round(3).to_string())
    print(f"selected: {best_family} (representative seed {rep})")


if __name__ == "__main__":
    main()
