"""AnnoMI loading, cleaning, dialogue context and leakage-free splits.

AnnoMI (Wu et al., ICASSP 2022; Future Internet 2023) contains 133 transcribed demonstrations of
motivational interviewing (MI) counselling, annotated utterance by utterance by MI experts.
Workshop 6 treats the client *talk type* as a three-class sentiment towards behaviour change:

    sustain  -> negative  (the client argues for the status quo)
    neutral  -> neutral
    change   -> positive  (the client argues for change)

The class order matches the Workshop 2 RoBERTa head (negative, neutral, positive), so the
Disneyland checkpoint can be evaluated zero-shot and fine-tuned without re-mapping its outputs.

Two releases are used:
    * ``AnnoMI-simple.csv``: one row per utterance (the labels used for training).
    * ``AnnoMI-full.csv``:   one row per (utterance, annotator); 428 utterances from 7 transcripts
      were labelled by all 10 annotators, which gives an inter-annotator agreement estimate.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "annomi" / "raw"
SPLITS_FILE = ROOT / "splits" / "annomi_transcript_splits.json"

BASE_URL = "https://raw.githubusercontent.com/uccollab/AnnoMI/main/"
FILES = ("AnnoMI-simple.csv", "AnnoMI-full.csv", "README.md")

TALK_TYPES = ("sustain", "neutral", "change")
SENTIMENTS = ("negative", "neutral", "positive")
LABEL2ID = {label: i for i, label in enumerate(TALK_TYPES)}
TALK_TO_SENTIMENT = dict(zip(TALK_TYPES, SENTIMENTS))
SPLIT_NAMES = ("train", "validate", "test")

NONVERBAL_RE = re.compile(r"\[[^\]]*\]")
FILLER_RE = re.compile(r"\b(?:u+m+|u+h+|h+m+|m+-h+m+|m+h+m+|m+)\b[,.]?\s*", re.IGNORECASE)
_PUNCT_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"',
                            "—": " -- ", "–": " -- "})


def download_annomi(raw_dir: Path = RAW_DIR) -> None:
    """Download the AnnoMI release files from GitHub into ``raw_dir`` (skips existing files)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = raw_dir / name
        if not target.exists():
            urllib.request.urlretrieve(BASE_URL + name, target)


def normalize_text(text: str, nonverbal: str = "keep", fillers: bool = True) -> str:
    """Clean one transcribed utterance.

    Unicode quotes and dashes are always normalised and whitespace collapsed.
    ``nonverbal``: "keep" leaves cues such as ``[laughs]`` untouched, "drop" removes them.
    ``fillers``: False removes disfluencies (um, uh, hmm, mm-hmm). An utterance made only of
    fillers (for example "Mm-hmm.") is kept as is, since removing it would leave no text.
    """
    if nonverbal not in ("keep", "drop"):
        raise ValueError("nonverbal must be 'keep' or 'drop'")
    out = unicodedata.normalize("NFKC", str(text)).translate(_PUNCT_MAP)
    if nonverbal == "drop":
        out = NONVERBAL_RE.sub(" ", out)
    if not fillers:
        stripped = FILLER_RE.sub("", out)
        if stripped.strip(" ,.-?!"):
            out = stripped
    out = re.sub(r"\s+", " ", out).strip()
    return out if out else str(text).strip()


def load_utterances(version: str = "simple", raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """All utterances (therapist and client) in dialogue order.

    Adds: ``label`` (client talk type or NaN), ``label_id``, ``sentiment``, ``n_words``,
    ``position`` (relative position in the session, 0 = first utterance, 1 = last) and
    ``n_utterances`` (session length). Topic names are stripped and lower-cased, because the
    release contains whitespace variants of the same topic.
    """
    if version not in ("simple", "full"):
        raise ValueError("version must be 'simple' or 'full'")
    df = pd.read_csv(raw_dir / f"AnnoMI-{version}.csv")
    df["topic"] = df["topic"].str.strip().str.lower()
    df["utterance_text"] = df["utterance_text"].astype(str)
    df = df.sort_values(["transcript_id", "utterance_id"] + (["annotator_id"] if version == "full" else []))
    df = df.reset_index(drop=True)
    is_client = df["interlocutor"].eq("client")
    df["label"] = df["client_talk_type"].where(is_client)
    df["label_id"] = df["label"].map(LABEL2ID).astype("Int64")
    df["sentiment"] = df["label"].map(TALK_TO_SENTIMENT)
    df["therapist_behaviour"] = df["main_therapist_behaviour"].where(~is_client)
    df["n_words"] = df["utterance_text"].str.split().str.len()
    n_utt = df.groupby("transcript_id")["utterance_id"].transform("max") + 1
    df["n_utterances"] = n_utt
    df["position"] = df["utterance_id"] / (n_utt - 1).clip(lower=1)
    for col in ("mi_quality", "topic", "interlocutor"):
        df[col] = df[col].astype("category")
    return df


def add_context(df: pd.DataFrame, n_prev: int = 1, speaker_tags: bool = True,
                text_col: str = "utterance_text") -> pd.DataFrame:
    """Add a ``context`` column with the ``n_prev`` utterances that precede each one.

    Utterances are joined oldest first; with ``speaker_tags`` each one is prefixed with
    "Therapist:" or "Client:". The first utterances of a session get a shorter (or empty) context.
    Expects one row per utterance (the simple release).
    """
    out = df.sort_values(["transcript_id", "utterance_id"]).copy()
    if n_prev <= 0:
        out["context"] = ""
        return out
    tagged = out[text_col]
    if speaker_tags:
        tagged = out["interlocutor"].astype(str).str.capitalize() + ": " + tagged
    grouped = tagged.groupby(out["transcript_id"])
    parts = [grouped.shift(k) for k in range(n_prev, 0, -1)]
    stacked = pd.concat(parts, axis=1)
    out["context"] = stacked.apply(lambda row: " ".join(x for x in row if isinstance(x, str)), axis=1)
    return out


def client_utterances(n_context: int = 1, nonverbal: str = "keep", fillers: bool = True,
                      raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Client utterances ready for classification: ``text``, ``context``, labels and metadata.

    ``text`` is the cleaned client utterance; ``context`` holds the ``n_context`` previous
    (cleaned) utterances, so a model can read "therapist question -> client answer".
    """
    df = load_utterances("simple", raw_dir)
    df["text"] = df["utterance_text"].map(lambda t: normalize_text(t, nonverbal, fillers))
    df = add_context(df, n_prev=n_context, text_col="text")
    client = df[df["interlocutor"].eq("client")].copy()
    client["prev_therapist_behaviour"] = (
        df.groupby("transcript_id")["therapist_behaviour"].shift(1).reindex(client.index)
    )
    return client.reset_index(drop=True)


def make_transcript_splits(df: pd.DataFrame, fractions=(0.7, 0.15, 0.15), seed: int = 42,
                           n_candidates: int = 2000) -> dict[int, str]:
    """Assign whole transcripts to train/validate/test (no session is split across sets).

    Transcripts are shuffled within each MI-quality stratum and cut by ``fractions``. Among
    ``n_candidates`` seeded shuffles, the one whose per-split client label mix and client
    utterance share are closest to the global ones is kept, so the result is deterministic
    and the rare ``sustain`` class is present in every split.
    """
    client = df[df["interlocutor"].eq("client")]
    per_tx = pd.crosstab(client["transcript_id"], client["label"]).reindex(columns=list(TALK_TYPES), fill_value=0)
    quality = df.groupby("transcript_id", observed=True)["mi_quality"].first().astype(str)
    per_tx = per_tx.reindex(quality.index, fill_value=0)
    global_mix = per_tx.sum() / per_tx.values.sum()
    total = per_tx.values.sum()
    target = np.asarray(fractions)
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(n_candidates):
        assign = {}
        for q in sorted(quality.unique()):
            ids = quality.index[quality.eq(q)].to_numpy().copy()
            rng.shuffle(ids)
            cuts = np.round(np.cumsum(target)[:-1] * len(ids)).astype(int)
            for name, chunk in zip(SPLIT_NAMES, np.split(ids, cuts)):
                assign.update({int(t): name for t in chunk})
        groups = pd.Series(assign).reindex(per_tx.index)
        counts = per_tx.groupby(groups).sum().reindex(list(SPLIT_NAMES))
        mix = counts.div(counts.sum(axis=1), axis=0)
        cost = (mix - global_mix).abs().to_numpy().max() + np.abs(counts.sum(axis=1).to_numpy() / total - target).max()
        if cost < best_cost:
            best, best_cost = assign, cost
    return best


def load_splits(path: Path = SPLITS_FILE, raw_dir: Path = RAW_DIR) -> dict[int, str]:
    """Transcript -> split mapping; created (and saved, to be versioned in git) on first use."""
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    splits = make_transcript_splits(load_utterances("simple", raw_dir))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): v for k, v in sorted(splits.items())}, indent=1))
    return splits


def attach_splits(df: pd.DataFrame, splits: dict[int, str] | None = None) -> pd.DataFrame:
    """Add a categorical ``split`` column based on ``transcript_id``."""
    splits = load_splits() if splits is None else splits
    out = df.copy()
    out["split"] = pd.Categorical(out["transcript_id"].map(splits), categories=list(SPLIT_NAMES))
    return out


def multi_annotated(raw_dir: Path = RAW_DIR, interlocutor: str = "client") -> pd.DataFrame:
    """Utterances labelled by several annotators, with one vote-count column per label.

    Returns transcript_id, utterance_id, utterance_text, n_annotators, the vote counts for each
    talk type (or therapist behaviour), ``majority`` and ``agreement`` (share of the majority vote).
    """
    full = load_utterances("full", raw_dir)
    full = full[full["interlocutor"].eq(interlocutor)]
    label_col = "label" if interlocutor == "client" else "therapist_behaviour"
    keys = ["transcript_id", "utterance_id"]
    n_ann = full.groupby(keys)["annotator_id"].nunique()
    multi = full.set_index(keys).loc[n_ann[n_ann > 1].index].reset_index()
    votes = pd.crosstab([multi["transcript_id"], multi["utterance_id"]], multi[label_col])
    if interlocutor == "client":
        votes = votes.reindex(columns=list(TALK_TYPES), fill_value=0)
    text = multi.groupby(keys)["utterance_text"].first()
    out = votes.copy()
    out.columns = [str(c) for c in out.columns]
    out.insert(0, "utterance_text", text)
    out.insert(1, "n_annotators", votes.sum(axis=1))
    out["majority"] = votes.idxmax(axis=1)
    out["agreement"] = votes.max(axis=1) / votes.sum(axis=1)
    return out.reset_index()


if __name__ == "__main__":
    download_annomi()
    data = attach_splits(client_utterances())
    print(pd.crosstab(data["split"], data["label"], margins=True))
    print(f"splits saved to {SPLITS_FILE}")
