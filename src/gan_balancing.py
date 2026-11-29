"""Class-imbalance strategies on frozen W2 RoBERTa features, including the Workshop 5 GAN.

Workshop 5 trained a conditional WGAN-GP on standardised 768-d RoBERTa <s> embeddings. Here the
same architecture (fully-connected generator 64+16 -> 256 -> 512 -> 768, LayerNorm critic
768+16 -> 512 -> 256 -> 1, gradient penalty lambda = 10, 5 critic steps per generator step,
Adam 1e-4 with betas (0, 0.9)) learns the AnnoMI training embeddings of each class, and
synthetic *sustain* and *change* vectors top the minority classes up to the size of *neutral*.

Every strategy trains the same linear head on the frozen features (3 seeds, best validation
epoch), so the comparison isolates the balancing method:

    none         plain cross-entropy
    weights      class-weighted cross-entropy (inverse frequency)
    oversample   duplicate minority vectors until the classes are balanced
    smote        interpolate between a minority vector and one of its 5 same-class neighbours
    gan          conditional WGAN-GP synthetic minority vectors (Workshop 5)

The script also measures the synthetic vectors: Frechet distance to held-out validation vectors
of the same class, and the distance to the nearest training vector (memorisation check).

    python -m src.gan_balancing
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import linalg
from sklearn.preprocessing import StandardScaler
from torch import nn
from transformers import AutoTokenizer

from .medical_metrics import summary_metrics
from .transfer import (BASE_MODEL, RUNS_DIR, TransferConfig, build_model, class_weight_tensor, resolve_device,
                       extract_features, load_data, set_seed)

ROOT = Path(__file__).resolve().parents[1]
FEATURE_CACHE = ROOT / "data" / "features" / "w2_frozen_ctx1.npz"
OUT_DIR = ROOT / "runs" / "workshop6" / "balancing"
EMB_DIM = 768
SEEDS = (42, 43, 44)
STRATEGIES = ("none", "weights", "oversample", "smote", "gan")


# ------------------------------------------------------------------ features
def load_features() -> tuple[dict, dict]:
    """Frozen W2 encoder <s> features of every client utterance (context = 1 turn), cached."""
    cfg = TransferConfig(init="w2", strategy="head", n_context=1)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    data = load_data(cfg, tok)
    if FEATURE_CACHE.exists():
        z = np.load(FEATURE_CACHE)
        X = {s: z[s] for s in ("train", "validate", "test")}
    else:
        model = build_model("w2").to(resolve_device())
        X = {s: extract_features(model, data[s]["ids"], tok.pad_token_id) for s in ("train", "validate", "test")}
        FEATURE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(FEATURE_CACHE, **X)
    return X, data


# ------------------------------------------------------------------ cWGAN-GP (Workshop 5 design)
class Generator(nn.Module):
    def __init__(self, z_dim=64, label_dim=16, hidden=(256, 512), out_dim=EMB_DIM, num_classes=3):
        super().__init__()
        self.z_dim = z_dim
        self.label = nn.Embedding(num_classes, label_dim)
        layers, width = [], z_dim + label_dim
        for h in hidden:
            layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU()]
            width = h
        layers.append(nn.Linear(width, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z, y):
        return self.net(torch.cat([z, self.label(y)], 1))


class Critic(nn.Module):
    def __init__(self, in_dim=EMB_DIM, label_dim=16, hidden=(512, 256), num_classes=3):
        super().__init__()
        self.label = nn.Embedding(num_classes, label_dim)
        layers, width = [], in_dim + label_dim
        for h in hidden:
            layers += [nn.Linear(width, h), nn.LayerNorm(h), nn.LeakyReLU(0.2)]
            width = h
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, y):
        return self.net(torch.cat([x, self.label(y)], 1)).squeeze(1)


def train_cwgan(Xs: np.ndarray, y: np.ndarray, seed: int, epochs: int = 300, batch: int = 128,
                n_critic: int = 5, gp_lambda: float = 10.0, log=print) -> Generator:
    """Conditional WGAN-GP on standardised features. Batches are class-balanced so the
    generator sees the minority classes as often as *neutral*."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = resolve_device()
    G, C = Generator().to(dev), Critic().to(dev)
    opt_g = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.0, 0.9))
    opt_c = torch.optim.Adam(C.parameters(), lr=1e-4, betas=(0.0, 0.9))
    X_t = torch.tensor(Xs, dtype=torch.float32, device=dev)
    y_t = torch.tensor(y, dtype=torch.long, device=dev)
    p = (1.0 / np.bincount(y))[y]
    p /= p.sum()
    steps = len(y) // batch
    for epoch in range(1, epochs + 1):
        for _ in range(steps):
            for _ in range(n_critic):
                idx = torch.from_numpy(rng.choice(len(y), batch, p=p)).to(dev)
                real, lab = X_t[idx], y_t[idx]
                fake = G(torch.randn(batch, G.z_dim, device=dev), lab).detach()
                eps = torch.rand(batch, 1, device=dev)
                mix = (eps * real + (1 - eps) * fake).requires_grad_(True)
                grad, = torch.autograd.grad(C(mix, lab).sum(), mix, create_graph=True)
                gp = ((grad.norm(2, dim=1) - 1) ** 2).mean()
                loss_c = C(fake, lab).mean() - C(real, lab).mean() + gp_lambda * gp
                opt_c.zero_grad()
                loss_c.backward()
                opt_c.step()
            lab = torch.from_numpy(rng.choice(len(y), batch, p=p)).to(dev)
            loss_g = -C(G(torch.randn(batch, G.z_dim, device=dev), y_t[lab]), y_t[lab]).mean()
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()
        if epoch % 50 == 0:
            log(f"  cWGAN seed {seed} epoch {epoch}: critic {loss_c.item():.3f} (W-dist {-(loss_c - gp_lambda * gp).item():.3f}) G {loss_g.item():.3f}")
    return G.eval()


@torch.no_grad()
def gan_sample(G: Generator, label: int, n: int, seed: int) -> np.ndarray:
    dev = next(G.parameters()).device
    z = torch.randn(n, G.z_dim, generator=torch.Generator().manual_seed(seed)).to(dev)
    return G(z, torch.full((n,), label, dtype=torch.long, device=dev)).cpu().numpy()


# ------------------------------------------------------------------ other samplers
def smote(X: np.ndarray, n: int, rng: np.random.Generator, k: int = 5) -> np.ndarray:
    d = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn_idx = np.argsort(d, axis=1)[:, :k]
    a = rng.integers(0, len(X), n)
    b = nn_idx[a, rng.integers(0, k, n)]
    lam = rng.random((n, 1))
    return X[a] + lam * (X[b] - X[a])


def frechet(a: np.ndarray, b: np.ndarray) -> float:
    mu_a, mu_b = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(ca @ cb)
    covmean = covmean.real if np.iscomplexobj(covmean) else covmean
    return float(((mu_a - mu_b) ** 2).sum() + np.trace(ca + cb - 2 * covmean))


def nearest_train_distance(syn: np.ndarray, train: np.ndarray) -> float:
    d = ((syn[:, None, :] - train[None, :, :]) ** 2).sum(-1)
    return float(np.sqrt(d.min(1)).mean())


# ------------------------------------------------------------------ head training
def train_head(X, y, Xv, yv, seed, weight=None, epochs=60, lr=1e-3, dropout=0.1, patience=10):
    set_seed(seed)
    dev = resolve_device()
    head = nn.Linear(EMB_DIM, 3).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(weight=None if weight is None else weight.to(dev))
    drop = nn.Dropout(dropout)
    X_t, y_t, Xv_t = (torch.tensor(a, device=dev) for a in (X.astype(np.float32), y.astype(np.int64), Xv.astype(np.float32)))
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        head.train()
        order = rng.permutation(len(y))
        for i in range(0, len(order), 32):
            b = torch.from_numpy(order[i:i + 32]).to(dev)
            loss = loss_fn(head(drop(X_t[b])), y_t[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            head.eval()
            pv = torch.softmax(head(Xv_t), -1).cpu().numpy()
        f1 = summary_metrics(yv, pv.argmax(1), pv)["macro_f1"]
        if f1 > best:
            best, best_state, bad = f1, {k: v.clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    return head.eval()


def main() -> None:
    torch.set_num_threads(3)
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, data = load_features()
    y = {s: data[s]["y"] for s in X}
    scaler = StandardScaler().fit(X["train"])
    Xs = {s: scaler.transform(X[s]).astype(np.float32) for s in X}
    counts = np.bincount(y["train"])
    need = {c: int(counts.max() - counts[c]) for c in (0, 2)}
    print(f"train counts {counts.tolist()}; synthetic needed: sustain {need[0]}, change {need[2]}")

    quality, records = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        t_gan = time.perf_counter()
        G = train_cwgan(Xs["train"], y["train"], seed)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        gan_train_s = time.perf_counter() - t_gan
        print(f"seed {seed}: cWGAN-GP trained in {gan_train_s:.1f}s", flush=True)
        augmented = {}
        for strategy in STRATEGIES:
            Xa, ya = Xs["train"], y["train"]
            if strategy in ("oversample", "smote", "gan"):
                extra_X, extra_y = [], []
                for c, n in need.items():
                    real_c = Xs["train"][y["train"] == c]
                    if strategy == "oversample":
                        syn = real_c[rng.integers(0, len(real_c), n)]
                    elif strategy == "smote":
                        syn = smote(real_c, n, rng)
                    else:
                        syn = gan_sample(G, c, n, seed)
                    extra_X.append(syn)
                    extra_y.append(np.full(n, c))
                    if strategy in ("smote", "gan"):
                        val_c = Xs["validate"][y["validate"] == c]
                        quality.append({"seed": seed, "strategy": strategy, "class": c,
                                        "frechet_to_val": frechet(syn[: len(val_c) * 3], val_c),
                                        "nn_dist_to_train": nearest_train_distance(syn[:500], real_c)})
                Xa = np.concatenate([Xa, *extra_X])
                ya = np.concatenate([ya, *extra_y])
            weight = class_weight_tensor(y["train"]) if strategy == "weights" else None
            t_head = time.perf_counter()
            head = train_head(Xa, ya, Xs["validate"], y["validate"], seed, weight)
            head_train_s = time.perf_counter() - t_head
            name = f"w2_head_ctx1_bal-{strategy}_s{seed}"
            res, frames = {}, []
            for split in ("validate", "test"):
                with torch.no_grad():
                    proba = torch.softmax(head(torch.from_numpy(Xs[split]).to(resolve_device())), -1).cpu().numpy()
                res[split] = summary_metrics(y[split], proba.argmax(1), proba)
                frame = data[split]["frame"][["transcript_id", "utterance_id", "topic", "mi_quality", "n_words"]].copy()
                frame["topic"], frame["mi_quality"] = frame["topic"].astype(str), frame["mi_quality"].astype(str)
                frame["split"], frame["y_true"] = split, y[split]
                frame[["p_sustain", "p_neutral", "p_change"]] = proba
                frame["y_pred"] = proba.argmax(1)
                frames.append(frame)
            run_dir = RUNS_DIR / name
            run_dir.mkdir(parents=True, exist_ok=True)
            pd.concat(frames, ignore_index=True).to_parquet(run_dir / "predictions.parquet", index=False)
            record = {"run": name, "config": {"init": "w2", "strategy": "head", "n_context": 1, "balance": strategy,
                                              "seed": seed, "train_size": int(len(ya))},
                      "timing": {"train_s": head_train_s,
                                 **({"gan_train_s": gan_train_s} if strategy == "gan" else {})},
                      "hardware": {"device": str(resolve_device()),
                                   "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                                   "torch": torch.__version__},
                      "validate": res["validate"], "test": res["test"]}
            (run_dir / "metrics.json").write_text(json.dumps(record, indent=1))
            records.append({"strategy": strategy, "seed": seed, "head_train_s": head_train_s,
                            "gan_train_s": gan_train_s if strategy == "gan" else 0.0,
                            "val_macro_f1": res["validate"]["macro_f1"],
                            "test_macro_f1": res["test"]["macro_f1"], "test_sustain_f1": res["test"]["sustain_f1"],
                            "test_sustain_sens": res["test"]["sustain_sensitivity"],
                            "test_change_f1": res["test"]["change_f1"]})
            print(f"seed {seed} {strategy:10s} val {res['validate']['macro_f1']:.4f} test {res['test']['macro_f1']:.4f}")

    # Reference: Frechet distance between real train and real validation vectors of the same class.
    for c in (0, 2):
        quality.append({"seed": -1, "strategy": "real_train", "class": c,
                        "frechet_to_val": frechet(Xs["train"][y["train"] == c], Xs["validate"][y["validate"] == c]),
                        "nn_dist_to_train": float("nan")})
    res = pd.DataFrame(records)
    summary = res.groupby("strategy").agg(["mean", "std"]).drop(columns="seed").round(4)
    qual = pd.DataFrame(quality).groupby(["strategy", "class"])[["frechet_to_val", "nn_dist_to_train"]].mean().round(2)
    print(summary.to_string())
    print(qual.to_string())
    (OUT_DIR / "results.json").write_text(json.dumps({
        "per_run": records,
        "summary": {f"{s}|{m}|{a}": v for s, row in summary.iterrows() for (m, a), v in row.items()},
        "synthetic_quality": json.loads(qual.reset_index().to_json(orient="records")),
        "minutes": (time.time() - t0) / 60}, indent=1))


if __name__ == "__main__":
    main()
