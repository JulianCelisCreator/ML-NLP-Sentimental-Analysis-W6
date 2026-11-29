"""Token attributions for the talk-type classifier (the text counterpart of Grad-CAM).

Integrated Gradients (Sundararajan et al., 2017) attributes the predicted probability of a class
to each input token by integrating the gradient along a straight path from a baseline input to
the real one:

    IG_i = (x_i - x'_i) * mean_{alpha in (0,1]} d p_c(x' + alpha (x - x')) / d x_i

computed on the word embeddings and summed over the 768 dimensions. The baseline x' replaces
every content token by <pad> and keeps <s> and </s>, so it is "the same frame with no words".
Completeness holds: sum_i IG_i = p_c(x) - p_c(x'), which the code checks as a sanity test.

The script runs on a saved checkpoint (``python -m src.transfer ... --save-checkpoint true``) and
produces, in ``runs/workshop6/interpretability/``:

Outputs go to ``runs/workshop6/interpretability/<checkpoint name>/``:

* ``test_attributions.parquet``: per test utterance, the share of attribution mass on the context
  vs the client utterance, the IG completeness gap, and the top tokens.
* ``cases.md`` and ``figures/case_XX.png``: the qualitative review (input, output, explanation)
  of 10-15 selected cases, including errors and the same words ("Yeah.") in different contexts.
* ``summary.json``: aggregate statistics (context reliance per class, most attributed words).

    python -m src.interpretability --checkpoint checkpoints/<run>.pt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .transfer import BASE_MODEL, TalkTypeClassifier, TransferConfig, load_data, resolve_device

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "workshop6" / "interpretability"
LABELS = ("sustain", "neutral", "change")
COLORS = {"sustain": "#c0504d", "neutral": "#7f7f7f", "change": "#4f81bd"}


def load_checkpoint(path: Path, device: torch.device) -> tuple[TalkTypeClassifier, TransferConfig]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TransferConfig(**ckpt["config"])
    model = TalkTypeClassifier(AutoModel.from_config(AutoConfig.from_pretrained(BASE_MODEL)), cfg.dropout)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


def integrated_gradients(model: TalkTypeClassifier, ids: list[int], target: int, tokenizer,
                         steps: int = 128, batch: int = 16) -> tuple[np.ndarray, float, float]:
    """Return (per-token attributions, p_target(x), completeness gap)."""
    device = next(model.parameters()).device
    ids_t = torch.tensor([ids], device=device)
    special = (ids_t == tokenizer.cls_token_id) | (ids_t == tokenizer.sep_token_id)
    base_ids = torch.where(special, ids_t, torch.full_like(ids_t, tokenizer.pad_token_id))
    emb = model.encoder.embeddings.word_embeddings
    with torch.no_grad():
        x, b = emb(ids_t), emb(base_ids)
    mask = torch.ones_like(ids_t)

    def prob(e):
        hidden = model.encoder(inputs_embeds=e, attention_mask=mask.expand(e.size(0), -1)).last_hidden_state[:, 0]
        return torch.softmax(model.classifier(hidden), -1)[:, target]

    alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / steps  # midpoint rule
    grad_sum = torch.zeros_like(x)
    for i in range(0, steps, batch):
        a = alphas[i:i + batch].view(-1, 1, 1)
        e = (b + a * (x - b)).requires_grad_(True)
        g, = torch.autograd.grad(prob(e).sum(), e)
        grad_sum += g.sum(0, keepdim=True)
    attr = ((x - b) * grad_sum / steps).sum(-1).squeeze(0)
    with torch.no_grad():
        p_x, p_b = prob(x).item(), prob(b).item()
    gap = float(attr.sum().item() - (p_x - p_b))
    return attr.detach().cpu().numpy(), p_x, gap


def segments(ids: list[int], tokenizer) -> np.ndarray:
    """0 = special token, 1 = context, 2 = client utterance."""
    seg = np.full(len(ids), 2)
    seps = [i for i, t in enumerate(ids) if t == tokenizer.sep_token_id]
    if len(seps) >= 3:  # <s> ctx </s></s> text </s>
        seg[1:seps[0]] = 1
    for i, t in enumerate(ids):
        if t in (tokenizer.cls_token_id, tokenizer.sep_token_id):
            seg[i] = 0
    return seg


def clean_tokens(ids, tokenizer) -> list[str]:
    toks = tokenizer.convert_ids_to_tokens(ids)
    return [t.replace("Ġ", " ").replace("Ċ", " ") for t in toks]


def words_from_tokens(tokens, attr, seg):
    """Merge sub-word tokens into words (a token starting with a space begins a new word)."""
    words, cur, cur_a, cur_s = [], "", 0.0, None
    for t, a, s in zip(tokens, attr, seg):
        if s == 0:
            continue
        if (t.startswith(" ") or cur_s != s) and cur:
            words.append((cur.strip(), cur_a, cur_s))
            cur, cur_a = "", 0.0
        cur += t
        cur_a += a
        cur_s = s
    if cur:
        words.append((cur.strip(), cur_a, cur_s))
    return words


def render_case(ax, words, title, max_chars=110):
    """Draw words left to right, coloured by attribution (red = against, blue = for the class)."""
    vmax = max(1e-6, max(abs(a) for _, a, _ in words))
    cmap = plt.get_cmap("RdBu")
    x, y, line = 0.0, 0.92, 0
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, loc="left")
    prev_seg = None
    for w, a, s in words:
        if prev_seg == 1 and s == 2:
            x, y = 0.0, y - 0.14
            ax.text(x, y, "CLIENT:", fontsize=8, weight="bold", va="top")
            x += 0.08
        elif prev_seg is None:
            ax.text(x, y, "CONTEXT:" if s == 1 else "CLIENT:", fontsize=8, weight="bold", va="top")
            x += 0.09
        prev_seg = s
        width = 0.0085 * (len(w) + 1)
        if x + width > 1.0:
            x, y = 0.0, y - 0.11
        ax.text(x, y, w, fontsize=8, va="top", family="monospace",
                bbox=dict(facecolor=cmap(0.5 + 0.5 * a / vmax), edgecolor="none", pad=1.0, alpha=0.9))
        x += width
        if y < 0.02:
            break


def select_cases(frame: pd.DataFrame, rng: np.random.Generator, k_total: int = 14) -> pd.DataFrame:
    """Correct and wrong examples of every class, high-confidence errors and ambiguous backchannels."""
    picks = []
    for c in range(3):
        ok = frame[(frame.y_true == c) & (frame.y_pred == c)].sort_values("p_pred", ascending=False)
        picks += [("correct, confident", ok.iloc[0]), ("correct, typical", ok.iloc[len(ok) // 2])]
        bad = frame[(frame.y_true == c) & (frame.y_pred != c)].sort_values("p_pred", ascending=False)
        if len(bad):
            picks.append(("error, confident", bad.iloc[0]))
    short = frame[frame.text.str.lower().str.strip(" .!").isin(["yeah", "yes", "okay", "mm-hmm", "no", "right"])]
    for c in (0, 2, 1):
        part = short[short.y_true == c]
        if len(part):
            picks.append((f"backchannel labelled {LABELS[c]}", part.iloc[rng.integers(len(part))]))
    seen, rows = set(), []
    for reason, row in picks:
        if row.name in seen:
            continue
        seen.add(row.name)
        rows.append({**row.to_dict(), "reason": reason, "row": row.name})
    return pd.DataFrame(rows).head(k_total)


def main(checkpoint: Path, steps: int = 128) -> None:
    global OUT_DIR
    OUT_DIR = OUT_DIR / checkpoint.stem
    device = resolve_device()
    model, cfg = load_checkpoint(checkpoint, device)
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    data = load_data(cfg, tok)
    test = data["test"]
    frame = test["frame"][["transcript_id", "utterance_id", "topic", "mi_quality", "text", "context", "label"]].copy()
    frame["y_true"] = test["y"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "figures").mkdir(exist_ok=True)

    from .transfer import predict_proba
    proba = predict_proba(model, test["ids"], tok.pad_token_id, bf16=False)
    frame["y_pred"] = proba.argmax(1)
    frame["p_pred"] = proba.max(1)

    rows, word_scores = [], defaultdict(list)
    for i, ids in enumerate(test["ids"]):
        target = int(frame.y_pred.iloc[i])
        attr, p_x, gap = integrated_gradients(model, ids, target, tok, steps)
        seg = segments(ids, tok)
        mass = np.abs(attr)
        ctx_share = float(mass[seg == 1].sum() / max(mass[seg > 0].sum(), 1e-9))
        words = words_from_tokens(clean_tokens(ids, tok), attr, seg)
        for w, a, s in words:
            if s == 2:
                word_scores[(LABELS[target], w.lower().strip(".,?!"))].append(a)
        top = sorted(words, key=lambda t: -t[1])[:5]
        rows.append({"row": i, "context_share": ctx_share, "ig_gap": gap, "p_pred": p_x,
                     "top_words": "; ".join(f"{w} ({'ctx' if s == 1 else 'utt'}) {a:+.3f}" for w, a, s in top)})
        if (i + 1) % 100 == 0:
            print(f"IG {i + 1}/{len(test['ids'])}", flush=True)
    att = pd.DataFrame(rows).set_index("row")
    full = frame.join(att.drop(columns="p_pred"))
    full["correct"] = full.y_true == full.y_pred
    full.drop(columns=["context"]).to_parquet(OUT_DIR / "test_attributions.parquet")

    # Aggregates
    reliance = full.groupby([full.y_pred.map(dict(enumerate(LABELS))), "correct"]).context_share.agg(["mean", "median", "size"])
    words = pd.DataFrame([{"pred": c, "word": w, "mean_attr": float(np.mean(v)), "n": len(v)}
                          for (c, w), v in word_scores.items() if len(v) >= 5 and w])
    top_words = {c: words[words.pred == c].nlargest(15, "mean_attr")[["word", "mean_attr", "n"]].round(4).to_dict("records")
                 for c in LABELS}
    summary = {"checkpoint": str(checkpoint.name), "ig_steps": steps,
               "ig_gap_abs_mean": float(full.ig_gap.abs().mean()), "ig_gap_abs_p95": float(full.ig_gap.abs().quantile(.95)),
               "context_share_mean": float(full.context_share.mean()),
               "context_reliance": {f"{a}|{'correct' if b else 'wrong'}": r.round(4).to_dict() for (a, b), r in reliance.iterrows()},
               "top_words_per_predicted_class": top_words}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(reliance.round(3).to_string())

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for c in LABELS:
        part = full[full.y_pred.map(dict(enumerate(LABELS))) == c]
        ax.hist(part.context_share, bins=20, alpha=0.5, color=COLORS[c], label=f"predicted {c}", density=True)
    ax.set_xlabel("share of |attribution| on the previous turn"); ax.legend(fontsize=8)
    ax.set_title("How much does the model look at the context?")
    fig.tight_layout(); fig.savefig(OUT_DIR / "figures" / "context_reliance.png", dpi=130); plt.close(fig)

    # Qualitative review
    cases = select_cases(full, np.random.default_rng(42))
    # Human-written interpretations of each case are kept in readings.json so regenerating the cases keeps them.
    readings_path = OUT_DIR / "readings.json"
    readings = json.loads(readings_path.read_text()) if readings_path.exists() else {}
    lines = ["# Qualitative review: Integrated Gradients on test utterances", "",
             f"Model: `{checkpoint.name}`. Colours: blue = pushes towards the predicted class, red = against it.", ""]
    for k, case in enumerate(cases.itertuples(), start=1):
        ids = test["ids"][case.row]
        attr, p_x, gap = integrated_gradients(model, ids, int(case.y_pred), tok, steps)
        words = words_from_tokens(clean_tokens(ids, tok), attr, segments(ids, tok))
        fig, ax = plt.subplots(figsize=(11, 2.4))
        title = (f"Case {k} ({case.reason}) | true: {LABELS[case.y_true]} | predicted: {LABELS[case.y_pred]} "
                 f"(p={p_x:.2f}) | context share {case.context_share:.0%} | topic: {case.topic}")
        render_case(ax, words, title)
        fig.savefig(OUT_DIR / "figures" / f"case_{k:02d}.png", dpi=130, bbox_inches="tight"); plt.close(fig)
        top = sorted(words, key=lambda t: -abs(t[1]))[:6]
        lines += [f"## Case {k}: {case.reason}", "",
                  f"- **Topic**: {case.topic} ({case.mi_quality}-quality MI)",
                  f"- **Context**: {test['frame'].context.iloc[case.row][-300:] or '(none)'}",
                  f"- **Client**: {case.text}",
                  f"- **True / predicted**: {LABELS[case.y_true]} / **{LABELS[case.y_pred]}** (p = {p_x:.2f})",
                  f"- **Attribution on context**: {case.context_share:.0%}",
                  "- **Most influential words**: " + ", ".join(f"`{w}` ({'context' if s == 1 else 'client'}, {a:+.3f})" for w, a, s in top),
                  f"- ![case {k}](figures/case_{k:02d}.png)", "", f"**Reading**: {readings.get(str(k), '_to be written by the team._')}", ""]
    (OUT_DIR / "cases.md").write_text("\n".join(lines))
    print(f"wrote {len(cases)} cases to {OUT_DIR / 'cases.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()
    main(args.checkpoint, args.steps)
