"""Collect the headline results of Workshops 1-5 (Disneyland reviews) and published AnnoMI baselines.

Workshops 1-5 live in sibling repositories; this script reads their result files once and freezes the numbers
in ``runs/workshop6/previous_results.json`` so the master table can be rebuilt without those repositories.

    python scripts/collect_previous_results.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIB = ROOT.parent
OUT = ROOT / "runs" / "workshop6" / "previous_results.json"


def read(path):
    return json.loads((SIB / path).read_text())


def main() -> None:
    rows = []
    w1 = read("segundo_taller/runs/workshop1_baselines.json")
    for name, m in w1["test"].items():
        rows.append({"workshop": "W1", "domain": "Disneyland reviews", "model": f"{name} (TF-IDF)",
                     "macro_f1": m["macro_f1"], "accuracy": m["accuracy"], "auc_roc": m["auc_roc"],
                     "source": "segundo_taller/runs/workshop1_baselines.json"})
    for f, label in [("eval_test_model_best.json", "RoBERTa-base fine-tuned"),
                     ("eval_test_bert_best.json", "BERT-base fine-tuned"),
                     ("eval_test_bilstm_best.json", "BiLSTM + GloVe")]:
        m = read(f"segundo_taller/runs/{f}")
        rows.append({"workshop": "W2", "domain": "Disneyland reviews", "model": label, "macro_f1": m["macro_f1"],
                     "accuracy": m["accuracy"], "auc_roc": m["auc_roc"], "negative_recall": m["recall"]["negative"],
                     "source": f"segundo_taller/runs/{f}"})
    w3 = read("tercer_taller/runs/workshop3/eval_test.json")
    for r in w3["balanced"]:
        if r["policy"] in ("dqn (gamma0.99)", "random", "probe_and_fix"):
            rows.append({"workshop": "W3", "domain": "Disneyland visitor dialogue (RL)", "model": f"policy: {r['policy']}",
                         "satisfied_rate": r["satisfied_rate"], "mean_return": r["mean_return"],
                         "complaints_resolved": r["complaints_resolved"],
                         "source": "tercer_taller/runs/workshop3/eval_test.json (balanced test episodes)"})
    w4 = read("cuarto_taller/runs/workshop4/augmentation.json")
    real, best_key = w4["summary"]["0.00"], max(w4["summary"], key=lambda k: w4["summary"][k]["test_macro_f1_mean"])
    rows.append({"workshop": "W4", "domain": "Disneyland reviews", "model": "W2 head, real data only",
                 "macro_f1": real["test_macro_f1_mean"], "macro_f1_std": real["test_macro_f1_std"],
                 "source": "cuarto_taller/runs/workshop4/augmentation.json"})
    rows.append({"workshop": "W4", "domain": "Disneyland reviews", "model": f"W2 head + VAE synthetic embeddings (fraction {best_key})",
                 "macro_f1": w4["summary"][best_key]["test_macro_f1_mean"],
                 "macro_f1_std": w4["summary"][best_key]["test_macro_f1_std"],
                 "source": "cuarto_taller/runs/workshop4/augmentation.json"})
    w5 = read("quinto_taller/runs/workshop5/augmentation.json")
    rows.append({"workshop": "W5", "domain": "Disneyland reviews", "model": "W2 head + cGAN synthetic embeddings (best: vanilla_cond, 5,000)",
                 "macro_f1": 0.7196, "macro_f1_std": 0.0021, "accuracy": 0.8567, "auc_roc": 0.9364,
                 "source": "quinto_taller/runs/workshop5/augmentation.md"})
    published = [
        {"workshop": "Published", "domain": "AnnoMI client talk type", "model": "Wu et al. 2022 (Interspeech): roberta-base fine-tuned",
         "macro_f1": 0.53, "protocol": "5-fold CV, dialogue-exclusive folds, all 133 sessions",
         "source": "https://www.isca-archive.org/interspeech_2022/wu22c_interspeech.pdf (Sec. 3.1)"},
        {"workshop": "Published", "domain": "AnnoMI client talk type", "model": "Wu et al. 2023 (Future Internet) baseline, as reported by Hossain et al. 2024",
         "macro_f1": 0.55, "change_f1": 0.51, "neutral_f1": 0.74, "sustain_f1": 0.39,
         "protocol": "per-class numbers attributed inconsistently in the citing paper (Wu 2022b vs 2023a)",
         "source": "https://arxiv.org/abs/2404.03312 (Table 1)"},
        {"workshop": "Published", "domain": "AnnoMI client talk type", "model": "Hossain et al. 2024 (M3TCM): text only, no context",
         "macro_f1": 0.57, "change_f1": 0.73, "neutral_f1": 0.52, "sustain_f1": 0.45,
         "protocol": "5-fold CV stratified by video, 125 sessions with audio, RoBERTa-large embeddings",
         "source": "https://arxiv.org/abs/2404.03312 (Table 1)"},
        {"workshop": "Published", "domain": "AnnoMI client talk type", "model": "Hossain et al. 2024 (M3TCM): text only, 10-utterance context",
         "macro_f1": 0.63, "change_f1": 0.80, "neutral_f1": 0.59, "sustain_f1": 0.49,
         "protocol": "as above", "source": "https://arxiv.org/abs/2404.03312 (Table 1)"},
        {"workshop": "Published", "domain": "AnnoMI client talk type", "model": "Hossain et al. 2024 (M3TCM): text + audio, multi-task, context",
         "macro_f1": 0.66, "change_f1": 0.83, "neutral_f1": 0.62, "sustain_f1": 0.52,
         "protocol": "as above, multimodal", "source": "https://arxiv.org/abs/2404.03312 (Table 1)"},
        {"workshop": "Human", "domain": "AnnoMI client talk type", "model": "Expert annotator vs majority of 9 others (this work, 212 utterances)",
         "macro_f1": 0.719, "protocol": "Fleiss kappa 0.467 (Wu et al. 2022 report 0.47)",
         "source": "notebooks/01_annomi_eda.ipynb, section 6"},
    ]
    OUT.write_text(json.dumps({"rows": rows + published}, indent=1))
    print(f"wrote {len(rows) + len(published)} rows to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
