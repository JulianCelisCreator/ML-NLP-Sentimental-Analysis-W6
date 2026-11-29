"""From-scratch baselines for the transfer ablation (no pre-trained weights at all).

* ``tfidf``: TF-IDF word 1-2 grams of the utterance and of the previous turn, logistic regression
  with balanced class weights; C chosen on the validation split.
* ``bigru``: word embeddings learned from scratch + bidirectional GRU over the sequence
  "context [SEP] utterance", max-pooled, linear head; class-weighted loss; best validation epoch.

Both write ``runs/workshop6/transfer/<run>/metrics.json`` and ``predictions.parquet`` in the same
format as src/transfer.py, so src/evaluate_medical.py treats every model alike.

    python -m src.baselines --model tfidf
    python -m src.baselines --model bigru --seed 42
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch import nn

from .medical_metrics import summary_metrics
from .medical_preprocessing import attach_splits, client_utterances
from .transfer import RUNS_DIR, class_weight_tensor, set_seed

TOKEN_RE = re.compile(r"[a-z']+|[?!.,]|\[[a-z ]+\]")


def load(n_context: int = 1) -> dict[str, pd.DataFrame]:
    df = attach_splits(client_utterances(n_context=n_context))
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "validate", "test")}


def write_run(name: str, config: dict, history: list, data: dict, probas: dict, t0: float,
              timing: dict | None = None) -> dict:
    out_dir = RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    results, frames = {}, []
    for split in ("validate", "test"):
        part, proba = data[split], probas[split]
        y = part["label_id"].astype(int).to_numpy()
        results[split] = summary_metrics(y, proba.argmax(1), proba)
        frame = part[["transcript_id", "utterance_id", "topic", "mi_quality", "n_words"]].copy()
        frame["topic"], frame["mi_quality"] = frame["topic"].astype(str), frame["mi_quality"].astype(str)
        frame["split"], frame["y_true"] = split, y
        frame[["p_sustain", "p_neutral", "p_change"]] = proba
        frame["y_pred"] = proba.argmax(1)
        frames.append(frame)
        print(f"{name} {split}: macro-F1 {results[split]['macro_f1']:.4f}")
    pd.concat(frames, ignore_index=True).to_parquet(out_dir / "predictions.parquet", index=False)
    record = {"run": name, "config": config, "history": history, "validate": results["validate"],
              "test": results["test"], "minutes": (time.time() - t0) / 60, "timing": timing or {},
              "hardware": {"device": "cpu", "device_name": "cpu", "torch": torch.__version__,
                           "cpu_threads": torch.get_num_threads()}}
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=1))
    return record


def run_tfidf(seed: int = 42) -> dict:
    t0 = time.time()
    data = load(n_context=1)
    vec_t = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(data["train"]["text"])
    vec_c = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(data["train"]["context"])
    X = {s: sparse.hstack([vec_t.transform(d["text"]), vec_c.transform(d["context"])]).tocsr() for s, d in data.items()}
    y = {s: d["label_id"].astype(int).to_numpy() for s, d in data.items()}
    history, best = [], None
    t_train = time.perf_counter()
    for C in (0.25, 0.5, 1, 2, 4, 8):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed).fit(X["train"], y["train"])
        proba = clf.predict_proba(X["validate"])
        f1 = summary_metrics(y["validate"], proba.argmax(1), proba)["macro_f1"]
        history.append({"C": C, "val_macro_f1": f1})
        if best is None or f1 > best[0]:
            best = (f1, clf)
    clf = best[1]
    timing = {"train_s": time.perf_counter() - t_train, "epochs_run": len(history)}
    probas = {s: clf.predict_proba(X[s]) for s in ("validate", "test")}
    t_inf = time.perf_counter()
    Xt = sparse.hstack([vec_t.transform(data["test"]["text"]), vec_c.transform(data["test"]["context"])]).tocsr()
    clf.predict_proba(Xt)
    infer = time.perf_counter() - t_inf
    timing.update({"batched_ms_per_utterance": 1000 * infer / len(data["test"]),
                   "batched_utterances_per_s": len(data["test"]) / infer})
    return write_run("scratch_tfidf_lr", {"model": "tfidf_lr", "C": clf.C, "n_context": 1, "seed": seed},
                     history, data, probas, t0, timing)


class BiGRU(nn.Module):
    def __init__(self, vocab_size: int, emb: int = 128, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.gru = nn.GRU(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, 3)

    def forward(self, ids):
        h, _ = self.gru(self.drop(self.emb(ids)))
        h = h.masked_fill((ids == 0).unsqueeze(-1), -1e4)
        return self.out(self.drop(h.max(dim=1).values))


def run_bigru(seed: int = 42, epochs: int = 15, max_ctx: int = 60, max_text: int = 80, threads: int = 2) -> dict:
    torch.set_num_threads(threads)
    set_seed(seed)
    t0 = time.time()
    data = load(n_context=1)
    tok = lambda s: TOKEN_RE.findall(s.lower())
    counts = Counter(w for d in (data["train"]["text"], data["train"]["context"]) for s in d for w in tok(s))
    vocab = {w: i + 3 for i, (w, c) in enumerate(counts.most_common()) if c >= 2}  # 0 pad, 1 unk, 2 sep

    def encode(part):
        seqs = []
        for ctx, text in zip(part["context"], part["text"]):
            c = [vocab.get(w, 1) for w in tok(ctx)][-max_ctx:]
            t = [vocab.get(w, 1) for w in tok(text)][:max_text]
            seqs.append(c + [2] + t)
        return seqs

    seqs = {s: encode(d) for s, d in data.items()}
    y = {s: d["label_id"].astype(int).to_numpy() for s, d in data.items()}

    def batchify(ss):
        w = max(len(s) for s in ss)
        out = torch.zeros((len(ss), w), dtype=torch.long)
        for i, s in enumerate(ss):
            out[i, : len(s)] = torch.tensor(s)
        return out

    @torch.no_grad()
    def proba_of(model, split):
        model.eval()
        out = []
        for i in range(0, len(seqs[split]), 256):
            out.append(torch.softmax(model(batchify(seqs[split][i:i + 256])), -1).numpy())
        return np.concatenate(out)

    model = BiGRU(len(vocab) + 3)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight_tensor(y["train"]))
    rng = np.random.default_rng(seed)
    history, best = [], (-1.0, None)
    t_train = time.perf_counter()
    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        order = rng.permutation(len(seqs["train"]))
        losses = []
        for i in range(0, len(order), 32):
            b = order[i:i + 32]
            loss = loss_fn(model(batchify([seqs["train"][j] for j in b])), torch.from_numpy(y["train"][b]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        p = proba_of(model, "validate")
        f1 = summary_metrics(y["validate"], p.argmax(1), p)["macro_f1"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": f1,
                        "seconds": time.perf_counter() - t_ep})
        if f1 > best[0]:
            best = (f1, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    train_s = time.perf_counter() - t_train
    probas = {s: proba_of(model, s) for s in ("validate", "test")}
    t_inf = time.perf_counter()
    proba_of(model, "test")
    infer = time.perf_counter() - t_inf
    timing = {"train_s": train_s, "epochs_run": len(history), "s_per_epoch_mean": train_s / len(history),
              "best_epoch": int(np.argmax([h["val_macro_f1"] for h in history]) + 1),
              "batched_ms_per_utterance": 1000 * infer / len(seqs["test"]),
              "batched_utterances_per_s": len(seqs["test"]) / infer}
    cfg = {"model": "bigru", "emb": 128, "hidden": 128, "vocab": len(vocab) + 3, "epochs": epochs, "seed": seed,
           "n_context": 1, "trainable_params": sum(p.numel() for p in model.parameters())}
    return write_run(f"scratch_bigru_s{seed}", cfg, history, data, probas, t0, timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["tfidf", "bigru"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.model == "tfidf":
        run_tfidf(args.seed)
    else:
        run_bigru(args.seed, threads=args.threads)
