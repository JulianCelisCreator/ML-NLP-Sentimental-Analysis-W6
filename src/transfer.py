"""Domain transfer: Disneyland sentiment RoBERTa (Workshop 2) -> AnnoMI client talk type.

The Workshop 2 model is RoBERTa-base + dropout + Linear(768 -> 3) on the <s> token, fine-tuned on
Disneyland reviews (negative / neutral / positive). AnnoMI client talk types use the same order
(sustain / neutral / change), so the old head is a valid starting point and can even be used zero-shot.

Input format: a sentence pair, (previous dialogue turns, client utterance)

    <s> Therapist: So you can see some advantages to reducing... </s></s> Yeah. </s>

Strategies (``--strategy``):
    zero_shot  evaluate the initial model as is (no training)
    head       freeze the encoder; train only the linear head on cached <s> features
    partial    freeze embeddings and the lower layers; fine-tune the top ``--unfreeze-layers`` + head
    full       fine-tune every weight

Initialisations (``--init``): ``w2`` (Disneyland checkpoint) or ``roberta-base`` (generic
pre-training, random head). Comparing the two isolates the value of the Disneyland fine-tuning.

Every run writes ``runs/workshop6/transfer/<run_name>/`` with ``metrics.json`` (config, per-epoch
history, validation and test metrics) and ``predictions.parquet`` (class probabilities for the
validation and test utterances), which ``src/evaluate_medical.py`` aggregates.

    python -m src.transfer --init w2 --strategy full --seed 42
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

from .medical_metrics import summary_metrics
from .medical_preprocessing import attach_splits, client_utterances

ROOT = Path(__file__).resolve().parents[1]
W2_CHECKPOINT = ROOT.parent / "segundo_taller" / "checkpoints" / "model_best.pt"
RUNS_DIR = ROOT / "runs" / "workshop6" / "transfer"
CHECKPOINT_DIR = ROOT / "checkpoints"
BASE_MODEL = "roberta-base"
NUM_LABELS = 3

hf_logging.set_verbosity_error()


@dataclass
class TransferConfig:
    """Every setting of a run; saved in metrics.json so a run can be reproduced exactly."""

    init: str = "w2"                # w2 | roberta-base
    strategy: str = "full"          # zero_shot | head | partial | full
    unfreeze_layers: int = 4        # used by strategy=partial
    n_context: int = 1              # previous dialogue turns given as the first segment
    nonverbal: str = "keep"         # keep | drop  ([laughs], [crosstalk] ...)
    fillers: bool = True            # False removes um / uh / mm-hmm
    balance: str = "weights"        # none | weights | oversample
    max_len: int = 128
    max_text_tokens: int = 96       # the client utterance keeps at least this many tokens
    batch_size: int = 16
    eval_batch_size: int = 64
    epochs: int = 6
    lr: float = 2e-5                # encoder learning rate
    head_lr: float = 1e-4           # head learning rate when the encoder is trained too
    head_only_lr: float = 1e-3      # strategy=head
    head_only_epochs: int = 60
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    dropout: float = 0.1
    grad_clip: float = 1.0
    patience: int = 2               # early stopping on validation macro-F1
    seed: int = 42
    limit: int = 0                  # debug: keep only N training utterances
    threads: int = 6
    device: str = "auto"            # auto | cuda | cpu  (ROCm GPUs appear as "cuda")
    bf16: bool = True               # bfloat16 autocast on the GPU, as in Workshop 2
    save_checkpoint: bool = False
    run_name: str = ""

    def resolved_name(self) -> str:
        if self.run_name:
            return self.run_name
        parts = [self.init.replace("roberta-base", "rbase"), self.strategy]
        if self.strategy == "partial":
            parts.append(f"top{self.unfreeze_layers}")
        parts += [f"ctx{self.n_context}", self.balance]
        if self.nonverbal != "keep" or not self.fillers:
            parts.append("clean")
        parts.append(f"s{self.seed}")
        if self.limit:
            parts.append(f"lim{self.limit}")
        return "_".join(parts)


# ------------------------------------------------------------------ model
class TalkTypeClassifier(nn.Module):
    """Same layout as the Workshop 2 SentimentClassifier, so its state_dict loads unchanged."""

    def __init__(self, encoder: nn.Module, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(encoder.config.hidden_size, NUM_LABELS)

    def features(self, input_ids, attention_mask):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]

    def forward(self, input_ids, attention_mask):
        return self.classifier(self.dropout(self.features(input_ids, attention_mask)))


def build_model(init: str, dropout: float = 0.1) -> TalkTypeClassifier:
    if init == "w2":
        ckpt = torch.load(W2_CHECKPOINT, map_location="cpu", weights_only=False)
        if ckpt["config"]["model_name"] != BASE_MODEL or ckpt["labels"] != ["negative", "neutral", "positive"]:
            raise ValueError("unexpected Workshop 2 checkpoint")
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(BASE_MODEL))
        model = TalkTypeClassifier(encoder, dropout)
        model.load_state_dict(ckpt["state_dict"])
        return model
    if init == "roberta-base":
        return TalkTypeClassifier(AutoModel.from_pretrained(BASE_MODEL), dropout)
    raise ValueError(f"unknown init {init!r}")


def set_trainable(model: TalkTypeClassifier, strategy: str, unfreeze_layers: int) -> None:
    for p in model.parameters():
        p.requires_grad = strategy == "full"
    for p in model.classifier.parameters():
        p.requires_grad = True
    if strategy == "partial":
        layers = model.encoder.encoder.layer
        for layer in layers[len(layers) - unfreeze_layers:]:
            for p in layer.parameters():
                p.requires_grad = True


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ------------------------------------------------------------------ data
def encode_pairs(texts, contexts, tokenizer, max_len: int, max_text_tokens: int) -> list[list[int]]:
    """RoBERTa pair encoding ``<s> context </s></s> text </s>`` with dialogue-aware truncation.

    The client utterance keeps its beginning (at least ``max_text_tokens`` tokens); the context
    keeps its *end*, i.e. the turns closest to the utterance. With no context the input is the
    single sequence ``<s> text </s>``, exactly the Workshop 2 format.
    """
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    t_ids = tokenizer(list(texts), add_special_tokens=False, verbose=False)["input_ids"]
    use_ctx = contexts is not None and any(len(c) for c in contexts)
    if not use_ctx:
        return [[cls, *t[: max_len - 2], sep] for t in t_ids]
    c_ids = tokenizer(list(contexts), add_special_tokens=False, verbose=False)["input_ids"]
    budget = max_len - 4
    out = []
    for t, c in zip(t_ids, c_ids):
        t_keep = min(len(t), max(budget - len(c), max_text_tokens))
        c_keep = budget - t_keep
        ctx = c[len(c) - c_keep:] if c_keep > 0 else []
        out.append([cls, *ctx, sep, sep, *t[:t_keep], sep])
    return out


def load_data(cfg: TransferConfig, tokenizer) -> dict[str, dict]:
    df = attach_splits(client_utterances(n_context=cfg.n_context, nonverbal=cfg.nonverbal, fillers=cfg.fillers))
    data = {}
    for split in ("train", "validate", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        if split == "train" and cfg.limit:
            part = part.sample(n=min(cfg.limit, len(part)), random_state=cfg.seed).reset_index(drop=True)
        contexts = part["context"].tolist() if cfg.n_context > 0 else None
        data[split] = {
            "frame": part,
            "ids": encode_pairs(part["text"], contexts, tokenizer, cfg.max_len, cfg.max_text_tokens),
            "y": part["label_id"].astype(int).to_numpy(),
        }
    return data


def pad_batch(seqs: list[list[int]], pad_id: int):
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s)
        mask[i, : len(s)] = 1
    return ids, mask


def length_grouped_batches(indices: np.ndarray, lengths: np.ndarray, batch_size: int,
                           rng: np.random.Generator, chunk_batches: int = 50) -> list[np.ndarray]:
    """Shuffle, then sort by length inside large chunks: little padding, still random batches."""
    indices = rng.permutation(indices)
    chunk = batch_size * chunk_batches
    batches = []
    for start in range(0, len(indices), chunk):
        part = indices[start:start + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    order = rng.permutation(len(batches))
    return [batches[i] for i in order]


def epoch_indices(y: np.ndarray, balance: str, rng: np.random.Generator) -> np.ndarray:
    """Training indices for one epoch; ``oversample`` draws classes uniformly (same epoch size)."""
    if balance != "oversample":
        return np.arange(len(y))
    freq = np.bincount(y, minlength=NUM_LABELS)
    p = (1.0 / freq)[y]
    return rng.choice(len(y), size=len(y), replace=True, p=p / p.sum())


def class_weight_tensor(y: np.ndarray) -> torch.Tensor:
    freq = np.bincount(y, minlength=NUM_LABELS).astype(float)
    return torch.tensor(len(y) / (NUM_LABELS * freq), dtype=torch.float)


# ------------------------------------------------------------------ device
def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def autocast(device: torch.device, bf16: bool = True):
    """bfloat16 autocast on the GPU (no loss scaling needed); a no-op on the CPU."""
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=bf16 and device.type == "cuda")


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def sync(device: torch.device) -> None:
    """Wait for queued GPU work, so wall-clock timings measure the computation itself."""
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def inference_latency(model: TalkTypeClassifier, seqs, pad_id: int, bf16: bool, n: int = 100,
                      batch_size: int = 64) -> dict[str, float]:
    """Deployment-oriented timings: batched throughput and single-utterance latency."""
    device = model_device(model)
    model.eval()
    predict_proba(model, seqs[:batch_size], pad_id, batch_size, bf16)  # warm-up
    sync(device)
    t0 = time.perf_counter()
    predict_proba(model, seqs, pad_id, batch_size, bf16)
    sync(device)
    batched = time.perf_counter() - t0
    single = []
    for s in seqs[:n]:
        ids, mask = pad_batch([s], pad_id)
        sync(device)
        t0 = time.perf_counter()
        with autocast(device, bf16):
            model(ids.to(device), mask.to(device))
        sync(device)
        single.append(time.perf_counter() - t0)
    return {"batched_ms_per_utterance": 1000 * batched / len(seqs), "batched_utterances_per_s": len(seqs) / batched,
            "single_latency_ms_median": 1000 * float(np.median(single)),
            "single_latency_ms_p95": 1000 * float(np.percentile(single, 95))}


# ------------------------------------------------------------------ inference
@torch.no_grad()
def predict_proba(model: TalkTypeClassifier, seqs, pad_id: int, batch_size: int = 64, bf16: bool = True) -> np.ndarray:
    model.eval()
    device = model_device(model)
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros((len(seqs), NUM_LABELS), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        ids, mask = pad_batch([seqs[j] for j in idx], pad_id)
        with autocast(device, bf16):
            logits = model(ids.to(device), mask.to(device))
        out[idx] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
    return out


@torch.no_grad()
def extract_features(model: TalkTypeClassifier, seqs, pad_id: int, batch_size: int = 64) -> np.ndarray:
    """<s> embeddings (n, 768) from the encoder, in eval mode (no dropout), in float32."""
    model.eval()
    device = model_device(model)
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros((len(seqs), model.encoder.config.hidden_size), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        ids, mask = pad_batch([seqs[j] for j in idx], pad_id)
        out[idx] = model.features(ids.to(device), mask.to(device)).float().cpu().numpy()
    return out


# ------------------------------------------------------------------ training
def train_head_only(model, data, cfg, pad_id, log, timing: dict) -> list[dict]:
    """Frozen encoder: cache <s> features once, then train the linear head on them."""
    device = model_device(model)
    sync(device)
    t0 = time.perf_counter()
    feats = {s: torch.from_numpy(extract_features(model, data[s]["ids"], pad_id, cfg.eval_batch_size)).to(device)
             for s in ("train", "validate", "test")}
    sync(device)
    timing["feature_extraction_s"] = time.perf_counter() - t0
    log(f"cached features in {timing['feature_extraction_s']:.1f}s")
    t_head = time.perf_counter()
    head = model.classifier
    y_tr = torch.from_numpy(data["train"]["y"]).to(device)
    weight = class_weight_tensor(data["train"]["y"]).to(device) if cfg.balance == "weights" else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.head_only_lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed)
    drop = nn.Dropout(cfg.dropout)
    history, best, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, cfg.head_only_epochs + 1):
        head.train()
        idx = epoch_indices(data["train"]["y"], cfg.balance, rng)
        idx = rng.permutation(idx)
        for i in range(0, len(idx), 32):
            b = torch.from_numpy(idx[i:i + 32]).to(device)
            loss = loss_fn(head(drop(feats["train"][b])), y_tr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            head.eval()
            proba = torch.softmax(head(feats["validate"]), -1).cpu().numpy()
        m = summary_metrics(data["validate"]["y"], proba.argmax(1), proba)
        history.append({"epoch": epoch, "val_macro_f1": m["macro_f1"], "train_loss": float(loss.detach())})
        if m["macro_f1"] > best:
            best, best_state, bad = m["macro_f1"], copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= 10:
                break
    head.load_state_dict(best_state)
    sync(device)
    timing["train_s"] = time.perf_counter() - t_head
    timing["epochs_run"] = len(history)
    timing["best_epoch"] = int(np.argmax([h["val_macro_f1"] for h in history]) + 1)
    timing["s_per_epoch_mean"] = timing["train_s"] / len(history)
    log(f"head-only: best val macro-F1 {best:.4f} after {len(history)} epochs ({timing['train_s']:.1f}s)")
    return history


def train_finetune(model, data, cfg, pad_id, log, timing: dict) -> list[dict]:
    """Fine-tune the trainable encoder layers and the head; keep the best validation epoch."""
    y = data["train"]["y"]
    lengths = np.array([len(s) for s in data["train"]["ids"]])
    device = model_device(model)
    weight = class_weight_tensor(y).to(device) if cfg.balance == "weights" else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    head_params = list(model.classifier.parameters())
    enc_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("classifier")]
    no_decay = lambda n: n.endswith("bias") or "LayerNorm" in n
    groups = [
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("classifier") and not no_decay(n)],
         "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("classifier") and no_decay(n)],
         "lr": cfg.lr, "weight_decay": 0.0},
        {"params": head_params, "lr": cfg.head_lr, "weight_decay": cfg.weight_decay},
    ]
    opt = torch.optim.AdamW([g for g in groups if g["params"]])
    steps_per_epoch = math.ceil(len(y) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * total), total)
    rng = np.random.default_rng(cfg.seed)
    log(f"trainable params: encoder {sum(p.numel() for p in enc_params):,} + head {sum(p.numel() for p in head_params):,}; "
        f"{steps_per_epoch} steps/epoch")
    history, best, best_state, bad = [], -1.0, None, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        sync(device)
        t0, losses = time.perf_counter(), []
        idx = epoch_indices(y, cfg.balance, rng)
        for step, batch in enumerate(length_grouped_batches(idx, lengths[idx] if cfg.balance != "oversample" else lengths, cfg.batch_size, rng)):
            ids, mask = pad_batch([data["train"]["ids"][j] for j in batch], pad_id)
            with autocast(device, cfg.bf16):
                logits = model(ids.to(device), mask.to(device))
            loss = loss_fn(logits.float(), torch.from_numpy(y[batch]).to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
            opt.step()
            sched.step()
            losses.append(loss.item())
            if (step + 1) % 50 == 0:
                log(f"  epoch {epoch} step {step + 1}/{steps_per_epoch} loss {np.mean(losses[-50:]):.4f} ({time.perf_counter() - t0:.0f}s)")
        sync(device)
        train_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        proba = predict_proba(model, data["validate"]["ids"], pad_id, cfg.eval_batch_size, cfg.bf16)
        val_s = time.perf_counter() - t1
        m = summary_metrics(data["validate"]["y"], proba.argmax(1), proba)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_macro_f1": m["macro_f1"],
                        "val_sustain_f1": m["sustain_f1"], "val_change_f1": m["change_f1"],
                        "train_seconds": train_s, "val_seconds": val_s})
        log(f"epoch {epoch}: train loss {np.mean(losses):.4f}  val macro-F1 {m['macro_f1']:.4f} "
            f"(sustain {m['sustain_f1']:.3f}, change {m['change_f1']:.3f})  train {train_s:.1f}s + val {val_s:.1f}s")
        if m["macro_f1"] > best:
            best, bad = m["macro_f1"], 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad > cfg.patience:
                log("early stopping")
                break
    model.load_state_dict(best_state)
    timing["train_s"] = float(sum(h["train_seconds"] for h in history))
    timing["validation_s"] = float(sum(h["val_seconds"] for h in history))
    timing["epochs_run"] = len(history)
    timing["best_epoch"] = int(np.argmax([h["val_macro_f1"] for h in history]) + 1)
    timing["s_per_epoch_mean"] = timing["train_s"] / len(history)
    timing["steps_per_epoch"] = steps_per_epoch
    timing["train_samples_per_s"] = len(y) * len(history) / timing["train_s"]
    return history


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def run(cfg: TransferConfig) -> dict:
    name = cfg.resolved_name()
    out_dir = RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = (out_dir / "train.log").open("w")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    torch.set_num_threads(cfg.threads)
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    t_start = time.time()
    timing: dict[str, float] = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    log(f"run {name} on {device}{' (' + torch.cuda.get_device_name(0) + ')' if device.type == 'cuda' else ''}: {json.dumps(asdict(cfg))}")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    data = load_data(cfg, tokenizer)
    timing["data_prep_s"] = time.perf_counter() - t0
    log("sizes: " + ", ".join(f"{s} {len(d['y'])}" for s, d in data.items()))
    t0 = time.perf_counter()
    model = build_model(cfg.init, cfg.dropout).to(device)
    sync(device)
    timing["model_load_s"] = time.perf_counter() - t0
    pad_id = tokenizer.pad_token_id

    if cfg.strategy == "zero_shot":
        history = []
    elif cfg.strategy == "head":
        set_trainable(model, "head", 0)
        history = train_head_only(model, data, cfg, pad_id, log, timing)
    elif cfg.strategy in ("partial", "full"):
        set_trainable(model, cfg.strategy, cfg.unfreeze_layers)
        history = train_finetune(model, data, cfg, pad_id, log, timing)
    else:
        raise ValueError(f"unknown strategy {cfg.strategy!r}")

    results, pred_frames = {}, []
    for split in ("validate", "test"):
        proba = predict_proba(model, data[split]["ids"], pad_id, cfg.eval_batch_size, cfg.bf16)
        y = data[split]["y"]
        results[split] = summary_metrics(y, proba.argmax(1), proba)
        frame = data[split]["frame"][["transcript_id", "utterance_id", "topic", "mi_quality", "n_words"]].copy()
        frame["split"] = split
        frame["y_true"] = y
        frame[["p_sustain", "p_neutral", "p_change"]] = proba
        frame["y_pred"] = proba.argmax(1)
        pred_frames.append(frame)
        log(f"{split}: macro-F1 {results[split]['macro_f1']:.4f}  acc {results[split]['accuracy']:.4f}  "
            f"sustain sens {results[split]['sustain_sensitivity']:.3f}  change sens {results[split]['change_sensitivity']:.3f}")
    timing.update(inference_latency(model, data["test"]["ids"], pad_id, cfg.bf16))
    if device.type == "cuda":
        timing["peak_gpu_memory_mb"] = torch.cuda.max_memory_allocated() / 2**20
    preds = pd.concat(pred_frames, ignore_index=True)
    preds["topic"] = preds["topic"].astype(str)
    preds["mi_quality"] = preds["mi_quality"].astype(str)
    preds.to_parquet(out_dir / "predictions.parquet", index=False)

    record = {"run": name, "config": asdict(cfg), "trainable_params": count_trainable(model) if cfg.strategy != "zero_shot" else 0,
              "history": history, "validate": results["validate"], "test": results["test"],
              "minutes": (time.time() - t_start) / 60, "timing": timing,
              "hardware": {"device": str(device),
                           "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                           "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
                           "bf16_autocast": bool(cfg.bf16 and device.type == "cuda")}}
    (out_dir / "metrics.json").write_text(json.dumps(record, indent=1))
    if cfg.save_checkpoint:
        CHECKPOINT_DIR.mkdir(exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": asdict(cfg),
                    "labels": ["sustain", "neutral", "change"], "base_model": BASE_MODEL},
                   CHECKPOINT_DIR / f"{name}.pt")
        log(f"checkpoint saved to checkpoints/{name}.pt")
    log("timing: " + ", ".join(f"{k} {v:.2f}" for k, v in timing.items()))
    log(f"done in {record['minutes']:.1f} min")
    log_file.close()
    return record


def parse_args() -> TransferConfig:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    defaults = TransferConfig()
    for f in fields(TransferConfig):
        flag = "--" + f.name.replace("_", "-")
        default = getattr(defaults, f.name)
        if isinstance(default, bool):
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    return TransferConfig(**vars(parser.parse_args()))


if __name__ == "__main__":
    run(parse_args())
