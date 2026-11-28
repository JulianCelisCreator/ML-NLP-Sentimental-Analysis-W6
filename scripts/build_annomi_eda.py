"""Build notebooks/01_annomi_eda.ipynb (run from the project root, then execute with nbconvert)."""

from pathlib import Path

import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Workshop 6: exploratory analysis of AnnoMI

**Task.** Three-class sentiment towards behaviour change in motivational-interviewing (MI) counselling.
Each **client** utterance is labelled by MI experts as *sustain* (argues for the status quo), *neutral*,
or *change* (argues for change). We map these to the Workshop 2 sentiment classes:

| AnnoMI talk type | Sentiment | W2 class id |
|---|---|---|
| sustain | negative | 0 |
| neutral | neutral | 1 |
| change | positive | 2 |

**Dataset.** AnnoMI (Wu et al., ICASSP 2022; Future Internet 2023): 133 transcribed demonstrations of
high- and low-quality MI sessions, annotated by 10 MI experts.

Notebook map:
1. Setup and loading
2. Data quality
3. Univariate analysis
4. Bivariate analysis
5. Multivariate analysis
6. Annotation agreement (human ceiling)
7. Split check
8. Domain shift from Disneyland reviews
9. Key findings and design decisions
""")

code(r"""
import json
import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy import stats
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src.medical_metrics import fleiss_kappa, fleiss_kappa_per_category
from src.medical_preprocessing import (FILLER_RE, NONVERBAL_RE, TALK_TO_SENTIMENT, TALK_TYPES,
                                       attach_splits, client_utterances, download_annomi,
                                       load_utterances, multi_annotated)

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.width", 160, "display.max_colwidth", 120)
sns.set_theme(style="whitegrid", context="notebook")
FIG = ROOT / "notebooks" / "figures" / "annomi_eda"
FIG.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH = ROOT / "runs" / "workshop6" / "annomi_eda_summary.json"
SUMMARY = {}
SEED = 42
LABELS = list(TALK_TYPES)
COLORS = {"sustain": "#c0504d", "neutral": "#a6a6a6", "change": "#4f81bd"}
PALETTE = [COLORS[l] for l in LABELS]


def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()


def cramers_v(table):
    # Bias-corrected Cramer's V (Bergsma 2013).
    table = np.asarray(table, dtype=float)
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    r, k = table.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_c, k_c = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(1e-12, min(k_c - 1, r_c - 1))))


def chi2_report(table, name):
    chi2, p, dof, _ = stats.chi2_contingency(table)
    v = cramers_v(table)
    print(f"{name}: chi2={chi2:.1f}, dof={dof}, p={p:.2e}, Cramer's V={v:.3f}")
    return {"chi2": float(chi2), "p": float(p), "cramers_v": v}


def epsilon_squared(values, groups):
    samples = [values[groups == g] for g in pd.unique(groups)]
    h, p = stats.kruskal(*samples)
    n = len(values)
    return float(h * (n + 1) / (n**2 - 1)), float(p)
""")

code(r"""
download_annomi()
utt = attach_splits(load_utterances("simple"))
client = attach_splits(client_utterances(n_context=1))
full = load_utterances("full")
therapist = utt[utt["interlocutor"].eq("therapist")]
print(f"utterances: {len(utt):,}  (client {len(client):,}, therapist {len(therapist):,})")
print(f"transcripts: {utt['transcript_id'].nunique()}  topics: {utt['topic'].nunique()}")
print(f"full release rows: {len(full):,}")
SUMMARY["sizes"] = {"utterances": len(utt), "client": len(client), "therapist": len(therapist),
                    "transcripts": int(utt["transcript_id"].nunique()), "topics": int(utt["topic"].nunique())}
client[["transcript_id", "utterance_id", "topic", "mi_quality", "context", "text", "label", "sentiment"]].head(8)
""")

# ---------------------------------------------------------------- 2. quality
md("""
## 2. Data quality

We check missing values, topic spelling, timestamps, transcription artefacts (non-verbal cues such as
`[laughs]`, fillers such as *um* and *mm-hmm*, unicode punctuation) and **repeated texts with different labels**.
Repeated texts matter most: if the same words carry different labels, a model that reads only the utterance
has an irreducible error, and the conversational context has to resolve it.
""")

code(r"""
raw = pd.read_csv(ROOT / "data" / "annomi" / "raw" / "AnnoMI-simple.csv")
print("missing values per column:")
print(raw.isna().sum()[raw.isna().sum() > 0].to_string() or "  none")
print("\n'n/a' placeholders:", {c: int((raw[c] == "n/a").sum()) for c in ["main_therapist_behaviour", "client_talk_type"]})
print("client rows with n/a talk type:", int(((raw.interlocutor == "client") & (raw.client_talk_type == "n/a")).sum()))
print("therapist rows with n/a behaviour:", int(((raw.interlocutor == "therapist") & (raw.main_therapist_behaviour == "n/a")).sum()))
print(f"\ntopic strings raw: {raw.topic.nunique()} -> normalised: {utt.topic.nunique()}")
print("empty utterances:", int(utt.utterance_text.str.strip().eq("").sum()))

ts = pd.to_timedelta(utt["timestamp"]).dt.total_seconds()
mono = utt.assign(ts=ts).groupby("transcript_id")["ts"].apply(lambda s: bool(s.is_monotonic_increasing))
print(f"transcripts with monotonic timestamps: {mono.sum()}/{len(mono)}")
same_speaker = utt.groupby("transcript_id")["interlocutor"].apply(lambda s: (s.astype(str) == s.astype(str).shift()).mean())
print(f"consecutive utterances by the same speaker: {same_speaker.mean():.1%} on average")
SUMMARY["quality"] = {"topic_raw": int(raw.topic.nunique()), "topic_norm": int(utt.topic.nunique()),
                      "monotonic_ts": int(mono.sum())}
""")

code(r"""
def artefact_rates(frame, col="utterance_text"):
    t = frame[col]
    return pd.Series({
        "non-verbal cue": t.str.contains(NONVERBAL_RE).mean(),
        "filler (um, uh, mm-hmm)": t.str.contains(FILLER_RE).mean(),
        "dash / self-repair (--)": t.str.contains("--", regex=False).mean(),
        "non-ASCII char": t.str.contains(r"[^\x00-\x7f]").mean(),
    })

art = pd.DataFrame({"therapist": artefact_rates(therapist), "client": artefact_rates(utt[utt.interlocutor == "client"])})
for lab in LABELS:
    art[f"client:{lab}"] = artefact_rates(utt[utt.label == lab])
print((art * 100).round(1).to_string())
cues = utt.utterance_text.str.findall(NONVERBAL_RE).explode().dropna().str.lower().value_counts()
print("\nmost common non-verbal cues:", cues.head(10).to_dict())
SUMMARY["artefacts_pct"] = (art * 100).round(2).to_dict()
""")

code(r"""
c_raw = utt[utt.interlocutor == "client"]
groups = c_raw.groupby("utterance_text")["label"]
rep = groups.agg(n="size", n_labels="nunique", top_share=lambda s: s.value_counts(normalize=True).iloc[0])
dup_rows = c_raw.utterance_text.map(rep["n"]) > 1
conflict_rows = c_raw.utterance_text.map(rep["n_labels"]) > 1
# Best possible accuracy of a text-only model on texts that repeat with conflicting labels.
conf = rep[rep.n_labels > 1]
ceiling_conf = float((conf.n * conf.top_share).sum() / conf.n.sum())
print(f"client utterances whose exact text repeats: {dup_rows.mean():.1%}")
print(f"client utterances whose text appears with >1 label: {conflict_rows.mean():.1%}")
print(f"best text-only accuracy on those conflicting rows: {ceiling_conf:.1%}")
top = (c_raw[conflict_rows].groupby("utterance_text")["label"].value_counts().unstack(fill_value=0)
       .reindex(columns=LABELS, fill_value=0))
top = top.loc[top.sum(axis=1).sort_values(ascending=False).index].head(12)
print(top.to_string())
SUMMARY["repeats"] = {"dup_share": float(dup_rows.mean()), "conflict_share": float(conflict_rows.mean()),
                      "ceiling_on_conflicts": ceiling_conf}
""")

code(r"""
# How do the same short words ("Yeah.") get the change label? Look at their context.
yeah = client[client.utterance_text.eq("Yeah.")]
for lab in ["change", "sustain"]:
    print(f"--- 'Yeah.' labelled {lab}:")
    for ctx in yeah[yeah.label == lab].context.head(4):
        print("   ", ctx[:160])
""")

# ---------------------------------------------------------------- 3. univariate
md("""
## 3. Univariate analysis

### 3.1 Labels
""")

code(r"""
counts = client.label.value_counts().reindex(LABELS)
shares = counts / counts.sum()
disney = pd.Series([0.085, 0.120, 0.795], index=LABELS)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].bar([f"{l}\n({TALK_TO_SENTIMENT[l]})" for l in LABELS], counts, color=PALETTE)
for i, (c, s) in enumerate(zip(counts, shares)):
    axes[0].text(i, c, f"{c:,}\n{s:.1%}", ha="center", va="bottom")
axes[0].set_title("AnnoMI client talk type"); axes[0].set_ylim(0, counts.max() * 1.25)
x = np.arange(3)
axes[1].bar(x - 0.2, disney, 0.4, color=PALETTE, alpha=0.45, label="Disneyland (W1-W5)")
axes[1].bar(x + 0.2, shares, 0.4, color=PALETTE, label="AnnoMI (W6)")
axes[1].set_xticks(x, ["negative", "neutral", "positive"]); axes[1].set_ylabel("share")
axes[1].set_title("Label prior shift"); axes[1].legend()
savefig("01_label_distribution")
print(f"imbalance ratio (neutral/sustain): {counts.max() / counts.min():.2f}")
SUMMARY["labels"] = {"counts": counts.to_dict(), "imbalance_ratio": float(counts.max() / counts.min())}
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
beh = therapist.therapist_behaviour.value_counts()
axes[0].barh(beh.index[::-1], beh.values[::-1], color="#7f7f7f")
axes[0].set_title("Therapist main behaviour")
for i, v in enumerate(beh.values[::-1]):
    axes[0].text(v, i, f" {v:,} ({v / beh.sum():.0%})", va="center")
axes[0].set_xlim(0, beh.max() * 1.3)
q = utt.drop_duplicates("transcript_id").mi_quality.value_counts()
qu = utt[utt.interlocutor == "client"].mi_quality.value_counts()
axes[1].bar(["transcripts", "client utterances"], [q.get("high", 0) / q.sum(), qu.get("high", 0) / qu.sum()], color="#4f81bd", label="high")
axes[1].bar(["transcripts", "client utterances"], [q.get("low", 0) / q.sum(), qu.get("low", 0) / qu.sum()],
            bottom=[q.get("high", 0) / q.sum(), qu.get("high", 0) / qu.sum()], color="#c0504d", label="low")
axes[1].set_title("MI quality"); axes[1].legend(loc="lower right")
savefig("02_therapist_behaviour_quality")
print("transcripts by MI quality:", q.to_dict(), "| client utterances:", qu.to_dict())
""")

md("### 3.2 Utterance and session length")

code(r"""
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("roberta-base", local_files_only=True)
client["n_tokens"] = [len(x) for x in tok(client.text.tolist())["input_ids"]]
client["n_tokens_pair"] = [len(x) for x in tok(client.context.tolist(), client.text.tolist())["input_ids"]]
utt["n_words"].groupby(utt.interlocutor.astype(str)).describe(percentiles=[.5, .9, .99]).round(1)
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
bins = np.logspace(0, np.log10(utt.n_words.max() + 1), 40)
for who, col in [("therapist", "#7f7f7f"), ("client", "#4f81bd")]:
    axes[0].hist(utt.loc[utt.interlocutor == who, "n_words"], bins=bins, alpha=0.6, label=who, color=col)
axes[0].set_xscale("log"); axes[0].set_title("Words per utterance"); axes[0].legend()
axes[1].hist(client.n_tokens, bins=50, color="#4f81bd", alpha=0.7, label="client utterance")
axes[1].hist(client.n_tokens_pair, bins=50, color="#7f7f7f", alpha=0.5, label="previous turn + utterance")
axes[1].set_yscale("log"); axes[1].set_title("RoBERTa subword tokens"); axes[1].legend()
sess = utt.groupby("transcript_id").agg(n=("utterance_id", "size"), quality=("mi_quality", "first"))
sns.histplot(data=sess, x="n", hue="quality", bins=25, ax=axes[2], palette={"high": "#4f81bd", "low": "#c0504d"})
axes[2].set_title("Utterances per session")
savefig("03_lengths")
tq = client[["n_tokens", "n_tokens_pair"]].quantile([.5, .9, .95, .99]).T
print(tq.round(0).to_string())
for L in (64, 128, 256):
    print(f"share of pairs longer than {L} tokens: {(client.n_tokens_pair > L).mean():.2%}")
print("session length:", sess.n.describe().round(1).to_dict())
SUMMARY["lengths"] = {"client_words_median": float(client.n_words.median()), "tokens_pair_q": tq.round(0).to_dict(),
                      "session_median": float(sess.n.median()), "pairs_over_128": float((client.n_tokens_pair > 128).mean())}
""")

md("### 3.3 Topics")

code(r"""
tx = utt.drop_duplicates("transcript_id")
tt = pd.crosstab(tx.topic, tx.mi_quality)
tt = tt.loc[tt.sum(axis=1).sort_values().index]
cu = utt[utt.interlocutor == "client"].topic.value_counts()
fig, axes = plt.subplots(1, 2, figsize=(13, 7))
tt.plot.barh(stacked=True, ax=axes[0], color=["#4f81bd", "#c0504d"])
axes[0].set_title("Transcripts per topic"); axes[0].set_ylabel("")
cu.reindex(tt.index).plot.barh(ax=axes[1], color="#7f7f7f")
axes[1].set_title("Client utterances per topic"); axes[1].set_yticklabels([])
savefig("04_topics")
print(f"{len(tt)} topics; {int((tt.sum(axis=1) == 1).sum())} appear in a single transcript")
print("top-5 topics cover", f"{cu.head(5).sum() / cu.sum():.0%}", "of client utterances")
SUMMARY["topics"] = {"n": int(len(tt)), "single_transcript": int((tt.sum(axis=1) == 1).sum())}
""")

# ---------------------------------------------------------------- 4. bivariate
md("""
## 4. Bivariate analysis

Association of the label with session-level variables (MI quality, topic), utterance-level variables
(length, position in the session, artefacts) and the **dialogue context** (what the therapist did just before,
and the previous client label).
Effect sizes: bias-corrected Cramer's V for categorical pairs, Kruskal-Wallis epsilon-squared for numeric ones.
""")

code(r"""
tab = pd.crosstab(client.mi_quality, client.label)[LABELS]
SUMMARY["label_x_quality"] = chi2_report(tab, "label x MI quality")
print((tab.div(tab.sum(axis=1), axis=0) * 100).round(1).to_string())

per_tx = pd.crosstab(client.transcript_id, client.label)[LABELS]
per_tx["quality"] = client.groupby("transcript_id").mi_quality.first()
per_tx["pct_ct"] = per_tx.change / (per_tx.change + per_tx.sustain).replace(0, np.nan)
per_tx["n"] = per_tx[LABELS].sum(axis=1)
hi, lo = per_tx.query("quality == 'high'").pct_ct.dropna(), per_tx.query("quality == 'low'").pct_ct.dropna()
u = stats.mannwhitneyu(hi, lo)
print(f"\nper-session % change talk = change/(change+sustain): high median {hi.median():.2f}, low median {lo.median():.2f}, "
      f"Mann-Whitney p={u.pvalue:.2e}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
(tab.div(tab.sum(axis=1), axis=0)).plot.barh(stacked=True, color=PALETTE, ax=axes[0], legend=False)
axes[0].set_title("Label mix by MI quality"); axes[0].set_xlabel("share")
sns.boxplot(data=per_tx.reset_index(), x="quality", y="pct_ct", ax=axes[1], palette={"high": "#4f81bd", "low": "#c0504d"}, hue="quality")
sns.stripplot(data=per_tx.reset_index(), x="quality", y="pct_ct", ax=axes[1], color="k", size=3, alpha=0.5)
axes[1].set_title("Per-session % change talk")
fig.legend(handles=[Patch(color=COLORS[l], label=l) for l in LABELS], loc="upper center", ncol=3, bbox_to_anchor=(0.3, 1.05))
savefig("05_label_by_quality")
SUMMARY["pct_ct_talk"] = {"high_median": float(hi.median()), "low_median": float(lo.median()), "mwu_p": float(u.pvalue)}
""")

code(r"""
big = client.topic.value_counts()
big = big[big >= 60].index
sub = client[client.topic.isin(big)]
tab = pd.crosstab(sub.topic.astype(str), sub.label)[LABELS]
SUMMARY["label_x_topic"] = chi2_report(tab, f"label x topic ({len(big)} topics with >= 60 client utterances)")
exp = stats.contingency.expected_freq(tab)
resid = (tab - exp) / np.sqrt(exp)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
(tab.div(tab.sum(axis=1), axis=0)).sort_values("change").plot.barh(stacked=True, color=PALETTE, ax=axes[0], legend=False)
axes[0].set_title("Label mix by topic"); axes[0].set_ylabel("")
sns.heatmap(resid.loc[(tab.div(tab.sum(axis=1), axis=0)).sort_values("change").index[::-1]], annot=True, fmt=".1f",
            cmap="RdBu_r", center=0, ax=axes[1], cbar_kws={"label": "standardised residual"})
axes[1].set_title("Over / under-representation"); axes[1].set_ylabel("")
savefig("06_label_by_topic")
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
sns.boxplot(data=client, x="label", y="n_words", order=LABELS, palette=COLORS, hue="label", ax=axes[0], showfliers=False)
axes[0].set_yscale("log"); axes[0].set_title("Words per client utterance")
eps, p = epsilon_squared(client.n_words.to_numpy(), client.label.to_numpy())
print(f"label x length: Kruskal-Wallis epsilon^2={eps:.3f} (p={p:.1e})")
print(client.groupby("label").n_words.describe()[["25%", "50%", "75%"]].reindex(LABELS).to_string())
bins = [0, 1, 3, 7, 15, 31, np.inf]
names = ["1", "2-3", "4-7", "8-15", "16-31", "32+"]
client["len_bin"] = pd.cut(client.n_words, bins=bins, labels=names)
lb = pd.crosstab(client.len_bin, client.label, normalize="index")[LABELS]
lb.plot.bar(stacked=True, color=PALETTE, ax=axes[1], legend=False, rot=0)
axes[1].set_title("Label mix by length (words)")
for i, n in enumerate(client.len_bin.value_counts().reindex(names)):
    axes[1].text(i, 1.01, f"n={n}", ha="center", fontsize=8)
client["pos_bin"] = pd.cut(client.position, bins=np.linspace(0, 1, 11), include_lowest=True, labels=[f"{i}0%" for i in range(10)])
for q, ls in [("high", "-"), ("low", "--")]:
    pb = pd.crosstab(client[client.mi_quality == q].pos_bin, client[client.mi_quality == q].label, normalize="index")
    for lab in ["change", "sustain"]:
        axes[2].plot(range(10), pb[lab], ls, color=COLORS[lab], marker="o", ms=3, label=f"{lab} ({q})")
axes[2].set_xticks(range(10), [f"{i}0" for i in range(10)]); axes[2].set_xlabel("position in session (%)")
axes[2].set_title("Change / sustain share over the session"); axes[2].legend(fontsize=8)
savefig("07_label_by_length_position")
eps_pos, p_pos = epsilon_squared(client.position.to_numpy(), client.label.to_numpy())
print(f"label x position: epsilon^2={eps_pos:.3f} (p={p_pos:.1e})")
SUMMARY["label_x_length"] = {"epsilon2": eps, "p": p}
SUMMARY["label_x_position"] = {"epsilon2": eps_pos, "p": p_pos}
""")

md("""
### 4.1 Dialogue context

MI theory says therapist behaviour *evokes* client talk: complex reflections and open questions are meant to
elicit change talk. We test this with the behaviour of the therapist turn just before each client utterance.
Subtypes (simple/complex reflection, open/closed question, advice...) come from the full release.
""")

code(r"""
tab = pd.crosstab(client.prev_therapist_behaviour.fillna("(no therapist turn)"), client.label)[LABELS]
SUMMARY["label_x_prev_behaviour"] = chi2_report(tab, "label x previous therapist behaviour")

# Subtypes from the full release (first annotator per utterance).
fu = full.drop_duplicates(["transcript_id", "utterance_id"]).sort_values(["transcript_id", "utterance_id"]).copy()
def subtype(r):
    if r.interlocutor != "therapist":
        return np.nan
    if r.reflection_exists == "True" or r.reflection_exists is True:
        return f"{r.reflection_subtype} reflection"
    if r.question_exists == "True" or r.question_exists is True:
        return f"{r.question_subtype} question"
    if r.therapist_input_exists == "True" or r.therapist_input_exists is True:
        return f"input: {r.therapist_input_subtype}"
    return "other"
fu["subtype"] = fu.apply(subtype, axis=1)
fu["prev_subtype"] = fu.groupby("transcript_id")["subtype"].shift(1)
cf = fu[fu.interlocutor == "client"]
tab2 = pd.crosstab(cf.prev_subtype.fillna("(client / start)"), cf.label)[LABELS]
tab2 = tab2[tab2.sum(axis=1) >= 30]
SUMMARY["label_x_prev_subtype"] = chi2_report(tab2, "label x previous therapist subtype")
share2 = tab2.div(tab2.sum(axis=1), axis=0).sort_values("change")
lift = share2 / client.label.value_counts(normalize=True)[LABELS]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.2, 1]})
share2.plot.barh(stacked=True, color=PALETTE, ax=axes[0], legend=False)
for i, n in enumerate(tab2.loc[share2.index].sum(axis=1)):
    axes[0].text(1.01, i, f"n={n}", va="center", fontsize=8)
axes[0].set_title("Client label after each therapist act"); axes[0].set_ylabel("")
sns.heatmap(lift.iloc[::-1], annot=True, fmt=".2f", cmap="RdBu_r", center=1, ax=axes[1], cbar_kws={"label": "lift vs base rate"})
axes[1].set_title("Lift"); axes[1].set_ylabel("")
savefig("08_label_by_previous_therapist_act")
""")

code(r"""
# Previous client label -> current client label (does talk type persist?).
client["prev_client_label"] = client.groupby("transcript_id").label.shift(1)
tr = pd.crosstab(client.prev_client_label.fillna("(first)"), client.label)[LABELS].reindex(["(first)"] + LABELS)
SUMMARY["label_x_prev_client_label"] = chi2_report(tr.iloc[1:], "label x previous client label")
trn = tr.div(tr.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(5.5, 3.8))
sns.heatmap(trn, annot=True, fmt=".2f", cmap="Blues", ax=ax, vmin=0, vmax=1)
ax.set_xlabel("current client label"); ax.set_ylabel("previous client label")
ax.set_title("Talk-type transitions (row-normalised)")
savefig("09_label_transitions")
""")

code(r"""
# Artefacts by label: are hesitation markers related to the talk type?
rows = []
for name, pat in [("non-verbal cue", NONVERBAL_RE), ("filler", FILLER_RE), ("question mark", re.compile(r"\?")),
                  ("negation", re.compile(r"\b(?:no|not|never|don't|can't|won't|n't)\b", re.I))]:
    has = client.utterance_text.str.contains(pat)
    t = pd.crosstab(has, client.label)[LABELS]
    rows.append({"feature": name, **(t.loc[True] / t.sum() * 100).round(1).to_dict(), "cramers_v": round(cramers_v(t), 3)})
art_lab = pd.DataFrame(rows).set_index("feature")
print("% of utterances of each label containing the feature")
art_lab
""")

# ---------------------------------------------------------------- 5. multivariate
md("""
## 5. Multivariate analysis

1. A joint view of the associations between all variables.
2. A TF-IDF + SVD + t-SNE projection of client utterances.
3. Discriminative words per class (weighted log-odds with an informative Dirichlet prior, Monroe et al. 2008).
4. **Separability probes**: logistic regressions on different feature sets, with cross-validation grouped by
   transcript. They show how much signal each source carries and set the baselines a transformer must beat.
""")

code(r"""
client["prev_beh"] = client.prev_therapist_behaviour.fillna("none")
client["prev_lab"] = client.prev_client_label.fillna("first")
cat_vars = {"label": client.label, "MI quality": client.mi_quality.astype(str), "topic": client.topic.astype(str),
            "prev therapist act": client.prev_beh, "prev client label": client.prev_lab,
            "length bin": client.len_bin.astype(str), "position bin": client.pos_bin.astype(str),
            "has filler": client.utterance_text.str.contains(FILLER_RE).astype(str)}
names_ = list(cat_vars)
A = pd.DataFrame(np.eye(len(names_)), index=names_, columns=names_)
for i, a in enumerate(names_):
    for b in names_[i + 1:]:
        A.loc[a, b] = A.loc[b, a] = cramers_v(pd.crosstab(cat_vars[a], cat_vars[b]))
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(A, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, ax=ax, mask=np.triu(np.ones_like(A, bool), 1))
ax.set_title("Association matrix (bias-corrected Cramer's V)")
savefig("10_association_matrix")
SUMMARY["association_with_label"] = A["label"].drop("label").round(3).to_dict()
print(A["label"].drop("label").sort_values(ascending=False).round(3).to_string())
""")

code(r"""
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xt = tfidf.fit_transform(client.text)
svd = TruncatedSVD(n_components=100, random_state=SEED)
Z = svd.fit_transform(Xt)
emb = TSNE(n_components=2, perplexity=40, random_state=SEED, init="pca").fit_transform(Z)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
axes[0].plot(np.cumsum(svd.explained_variance_ratio_), color="#4f81bd")
axes[0].set_title(f"SVD of TF-IDF ({Xt.shape[1]:,} n-grams)"); axes[0].set_xlabel("components"); axes[0].set_ylabel("cumulative variance")
for lab in ["neutral", "change", "sustain"]:
    m = client.label.eq(lab).to_numpy()
    axes[1].scatter(emb[m, 0], emb[m, 1], s=4, alpha=0.5, color=COLORS[lab], label=lab)
axes[1].legend(markerscale=3); axes[1].set_title("t-SNE of client utterances (by label)"); axes[1].set_xticks([]); axes[1].set_yticks([])
sc = axes[2].scatter(emb[:, 0], emb[:, 1], s=4, alpha=0.5, c=np.log1p(client.n_words), cmap="magma")
plt.colorbar(sc, ax=axes[2], label="log(1 + words)"); axes[2].set_title("t-SNE coloured by length"); axes[2].set_xticks([]); axes[2].set_yticks([])
savefig("11_tfidf_tsne")
print(f"variance explained by 100 components: {svd.explained_variance_ratio_.sum():.1%}")
""")

code(r"""
def log_odds_dirichlet(texts, labels, target, alpha0=None, min_count=5):
    # Monroe, Colaresi & Quinn (2008): z-scored log-odds of a word in `target` vs the other classes.
    cv = CountVectorizer(token_pattern=r"(?u)\b[\w']+\b", min_df=min_count)
    X = cv.fit_transform(texts)
    vocab = np.array(cv.get_feature_names_out())
    y_i = np.asarray(X[labels == target].sum(axis=0)).ravel()
    y_j = np.asarray(X[labels != target].sum(axis=0)).ravel()
    prior = np.asarray(X.sum(axis=0)).ravel().astype(float)
    a = prior / prior.sum() * (alpha0 or prior.sum() * 0.01)
    a0 = a.sum()
    n_i, n_j = y_i.sum(), y_j.sum()
    delta = np.log((y_i + a) / (n_i + a0 - y_i - a)) - np.log((y_j + a) / (n_j + a0 - y_j - a))
    var = 1 / (y_i + a) + 1 / (y_j + a)
    return pd.Series(delta / np.sqrt(var), index=vocab).sort_values(ascending=False)

lab_arr = client.label.to_numpy()
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
top_words = {}
for ax, lab in zip(axes, LABELS):
    z = log_odds_dirichlet(client.text.str.lower(), lab_arr, lab).head(15)
    top_words[lab] = z.round(2).to_dict()
    ax.barh(z.index[::-1], z.values[::-1], color=COLORS[lab])
    ax.set_title(f"Most {lab} words"); ax.set_xlabel("log-odds z-score")
savefig("12_discriminative_words")
SUMMARY["top_words"] = {k: list(v)[:10] for k, v in top_words.items()}
""")

code(r"""
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
y = client.label.map({l: i for i, l in enumerate(LABELS)}).to_numpy()
groups = client.transcript_id.to_numpy()
folds = list(cv.split(client, y, groups))

def tfidf_block(col, fit_idx):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    v.fit(client[col].iloc[fit_idx])
    return v

def probe(builder):
    scores, pred = [], np.zeros_like(y)
    for tr, te in folds:
        Xtr, Xte = builder(tr, te)
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0)
        clf.fit(Xtr, y[tr])
        pred[te] = clf.predict(Xte)
        scores.append(f1_score(y[te], pred[te], average="macro"))
    return np.array(scores), pred

meta_cols = ["mi_quality", "topic", "prev_beh", "prev_lab", "pos_bin", "len_bin"]
def meta(cols):
    def b(tr, te):
        enc = OneHotEncoder(handle_unknown="ignore").fit(client[cols].astype(str).iloc[tr])
        return enc.transform(client[cols].astype(str).iloc[tr]), enc.transform(client[cols].astype(str).iloc[te])
    return b
def text(col):
    def b(tr, te):
        v = tfidf_block(col, tr)
        return v.transform(client[col].iloc[tr]), v.transform(client[col].iloc[te])
    return b
def combo(*builders):
    def b(tr, te):
        parts = [bb(tr, te) for bb in builders]
        return sparse.hstack([p[0] for p in parts]).tocsr(), sparse.hstack([p[1] for p in parts]).tocsr()
    return b

probes = {
    "majority class": None,
    "length bin only": meta(["len_bin"]),
    "dialogue metadata (prev act, prev label, position)": meta(["prev_beh", "prev_lab", "pos_bin"]),
    "session metadata (quality, topic)": meta(["mi_quality", "topic"]),
    "TF-IDF previous turn only": text("context"),
    "TF-IDF client utterance": text("text"),
    "TF-IDF utterance + previous turn": combo(text("text"), text("context")),
    "TF-IDF utterance + previous turn + all metadata": combo(text("text"), text("context"), meta(meta_cols)),
}
res, preds = {}, {}
for name, b in probes.items():
    if b is None:
        maj = np.bincount(y).argmax()
        res[name] = np.array([f1_score(y[te], np.full(len(te), maj), average="macro") for _, te in folds])
        continue
    res[name], preds[name] = probe(b)
probe_df = pd.DataFrame({"macro_f1_mean": {k: v.mean() for k, v in res.items()}, "macro_f1_std": {k: v.std() for k, v in res.items()}})
print(probe_df.round(3).to_string())
fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(probe_df.index[::-1], probe_df.macro_f1_mean[::-1], xerr=probe_df.macro_f1_std[::-1], color="#4f81bd", alpha=0.8)
ax.set_xlabel("macro-F1 (5-fold CV grouped by transcript)"); ax.set_title("Separability probes (logistic regression)")
ax.axvline(0.713, ls="--", color="k", lw=1); ax.text(0.713, -0.9, " W2 RoBERTa on Disneyland", fontsize=8)
savefig("13_separability_probes")
best = "TF-IDF utterance + previous turn"
print(f"\n{best}:")
print(classification_report(y, preds[best], target_names=LABELS, digits=3))
SUMMARY["probes_macro_f1"] = probe_df.round(4).to_dict()
""")

# ---------------------------------------------------------------- 6. agreement
md("""
## 6. Annotation agreement (human ceiling)

428 utterances from 7 transcripts were labelled by all 10 experts (212 of them are client utterances).
Fleiss' kappa measures agreement beyond chance; scoring each annotator against the majority of the other
nine gives a **human macro-F1** that is a realistic ceiling for any model trained on these labels.
""")

code(r"""
m = multi_annotated(interlocutor="client")
votes = m[LABELS].to_numpy()
k_all = fleiss_kappa(votes)
k_cat = dict(zip(LABELS, fleiss_kappa_per_category(votes)))
mt = multi_annotated(interlocutor="therapist")
tcols = [c for c in mt.columns if c not in ("transcript_id", "utterance_id", "utterance_text", "n_annotators", "majority", "agreement")]
k_ther = fleiss_kappa(mt[tcols].to_numpy())
print(f"client talk type: Fleiss kappa = {k_all:.3f}; per class {({k: round(v, 3) for k, v in k_cat.items()})}")
print(f"therapist behaviour: Fleiss kappa = {k_ther:.3f}")

simple = utt[["transcript_id", "utterance_id", "label"]]
mm = m.merge(simple, on=["transcript_id", "utterance_id"])
print(f"simple-release label equals the 10-annotator majority: {(mm.label == mm.majority).mean():.1%}")

# Leave-one-annotator-out human performance.
fc = full[full.interlocutor == "client"].merge(m[["transcript_id", "utterance_id"]], on=["transcript_id", "utterance_id"])
wide = fc.pivot_table(index=["transcript_id", "utterance_id"], columns="annotator_id", values="label", aggfunc="first")
human = []
for a in wide.columns:
    others = wide.drop(columns=a)
    maj = others.apply(lambda r: r.value_counts().idxmax(), axis=1)
    human.append({"annotator": a, "macro_f1": f1_score(maj, wide[a], average="macro", labels=LABELS),
                  "accuracy": float((maj == wide[a]).mean())})
human = pd.DataFrame(human)
print(f"human macro-F1 vs majority of the other 9: {human.macro_f1.mean():.3f} +/- {human.macro_f1.std():.3f} "
      f"(range {human.macro_f1.min():.3f}-{human.macro_f1.max():.3f})")
SUMMARY["agreement"] = {"fleiss_client": k_all, "fleiss_per_class": k_cat, "fleiss_therapist": k_ther,
                        "simple_eq_majority": float((mm.label == mm.majority).mean()),
                        "human_macro_f1_mean": float(human.macro_f1.mean()), "human_macro_f1_std": float(human.macro_f1.std())}
""")

code(r"""
# Pairwise confusion between annotators: how often label a co-occurs with label b on the same item.
pair = np.zeros((3, 3))
for row in votes:
    pair += np.outer(row, row) - np.diag(row)
pair_n = pair / pair.sum(axis=1, keepdims=True)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
axes[0].hist(m.agreement, bins=np.arange(0.25, 1.06, 0.1), color="#4f81bd", edgecolor="white")
axes[0].set_title("Majority share per client utterance"); axes[0].set_xlabel("share of the 10 annotators")
sns.heatmap(pd.DataFrame(pair_n, LABELS, LABELS), annot=True, fmt=".2f", cmap="Blues", ax=axes[1])
axes[1].set_title("P(other annotator says col | one says row)")
axes[2].bar(human.annotator.astype(str), human.macro_f1, color="#7f7f7f")
axes[2].axhline(human.macro_f1.mean(), color="k", ls="--", lw=1)
axes[2].set_title("Each annotator vs majority of others"); axes[2].set_xlabel("annotator"); axes[2].set_ylabel("macro-F1")
savefig("14_annotator_agreement")
print("hardest items (agreement <= 0.5):")
m[m.agreement <= 0.5][["utterance_text"] + LABELS].head(10)
""")

# ---------------------------------------------------------------- 7. split check
md("""
## 7. Split check

Splits are made by **transcript** (`splits/annomi_transcript_splits.json`), so no session contributes to two sets.
Utterances of one session share speakers, topic and style, so a random utterance-level split would leak.
""")

code(r"""
st = pd.crosstab(client.split, client.label)[LABELS]
st["n"] = st.sum(axis=1)
st["transcripts"] = client.groupby("split", observed=True).transcript_id.nunique()
st["low-quality tx"] = client.drop_duplicates("transcript_id").query("mi_quality == 'low'").groupby("split", observed=True).size()
print(pd.concat([st, (st[LABELS].div(st.n, axis=0) * 100).round(1).add_suffix(" %")], axis=1).to_string())
train_topics = set(client[client.split == "train"].topic)
for s in ["validate", "test"]:
    part = client[client.split == s]
    unseen = ~part.topic.isin(train_topics)
    print(f"{s}: {unseen.mean():.1%} of client utterances have a topic unseen in train "
          f"({sorted(part[unseen].topic.unique())})")
ks = stats.ks_2samp(client[client.split == "train"].n_words, client[client.split == "test"].n_words)
print(f"length KS train vs test: D={ks.statistic:.3f}, p={ks.pvalue:.3f}")
fig, ax = plt.subplots(figsize=(6, 3))
(st[LABELS].div(st.n, axis=0)).plot.barh(stacked=True, color=PALETTE, ax=ax)
ax.set_title("Label mix per split"); ax.legend(loc="lower right", fontsize=8)
savefig("15_split_check")
SUMMARY["splits"] = st.astype(int).to_dict()
""")

# ---------------------------------------------------------------- 8. domain shift
md("""
## 8. Domain shift from Disneyland reviews

The W2 RoBERTa was fine-tuned on Disneyland reviews. Before transferring it we quantify how different the
new domain is: register (spoken dialogue vs written reviews), length, vocabulary, and label priors.
""")

code(r"""
disney_path = ROOT.parent / "segundo_taller" / "data" / "silver" / "reviews.parquet"
dis = pd.read_parquet(disney_path)["Review_Text"].astype(str).sample(20000, random_state=SEED)
tokre = re.compile(r"[a-z']+")
def unigram(texts):
    return Counter(w for t in texts for w in tokre.findall(t.lower()))
u_dis, u_mi = unigram(dis), unigram(client.text)
vocab_dis = {w for w, c in u_dis.items() if c >= 3}
tokens_mi = sum(u_mi.values())
cov_tok = sum(c for w, c in u_mi.items() if w in vocab_dis) / tokens_mi
cov_type = np.mean([w in vocab_dis for w in u_mi])
union = sorted(set(u_dis) | set(u_mi))
p = np.array([u_dis.get(w, 0) for w in union], float); q = np.array([u_mi.get(w, 0) for w in union], float)
from scipy.spatial.distance import jensenshannon
jsd = jensenshannon(p / p.sum(), q / q.sum(), base=2)
dis_words = dis.str.split().str.len()
print(f"Disneyland review words: median {dis_words.median():.0f} | AnnoMI client utterance words: median {client.n_words.median():.0f}")
print(f"AnnoMI client tokens covered by Disneyland vocabulary: {cov_tok:.1%} (types: {cov_type:.1%})")
print(f"Jensen-Shannon distance between unigram distributions: {jsd:.3f} (0 = identical, 1 = disjoint)")

def rate(counter, words):
    tot = sum(counter.values())
    return {w: counter.get(w, 0) / tot * 1000 for w in words}
probe_words = ["i", "you", "yeah", "um", "know", "think", "want", "drink", "smoke", "park", "ride", "great", "but", "not"]
cmp = pd.DataFrame({"Disneyland per 1k": rate(u_dis, probe_words), "AnnoMI client per 1k": rate(u_mi, probe_words)}).round(2)
print(cmp.to_string())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(np.log10(dis_words.clip(lower=1)), bins=40, alpha=0.6, density=True, label="Disneyland review", color="#7f7f7f")
axes[0].hist(np.log10(client.n_words.clip(lower=1)), bins=40, alpha=0.6, density=True, label="AnnoMI client utterance", color="#4f81bd")
axes[0].set_xlabel("log10 words"); axes[0].legend(); axes[0].set_title("Length")
cmp.plot.barh(ax=axes[1], color=["#7f7f7f", "#4f81bd"]); axes[1].set_title("Word rates per 1,000 tokens")
savefig("16_domain_shift")
SUMMARY["domain_shift"] = {"jsd_unigram": float(jsd), "token_coverage": float(cov_tok), "type_coverage": float(cov_type),
                           "disney_median_words": float(dis_words.median())}
""")

code(r"""
SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH.write_text(json.dumps(SUMMARY, indent=1, default=float))
print("saved", SUMMARY_PATH.relative_to(ROOT), "and", len(list(FIG.glob("*.png"))), "figures")
""")

md("""
## 9. Key findings and design decisions

1. **Labels map to 3-class sentiment with a familiar imbalance.** Client utterances are neutral 64.4% / change 24.4% /
   sustain 11.2% (ratio 5.7). The negative class is rare, as in Disneyland (8.5%), but the dominant class shifts from
   positive (79.5%) to neutral. **Transfer must re-learn the label prior**, so a zero-shot W2 head will over-predict *positive*.
   → Use class weights or sampling, and report macro-F1 plus per-class sensitivity.
2. **Humans agree only moderately.** Fleiss' kappa is 0.47 (sustain 0.50, neutral 0.42, change 0.50). Each expert scores a
   **macro-F1 of 0.72 ± 0.08** against the majority of the other nine. That is the realistic ceiling: a model near 0.70 is
   at human level. The simple-release label equals the 10-expert majority 97.2% of the time.
3. **Many utterances are ambiguous without context.** 22% of client utterances are exact repeats of a text that carries
   more than one label ("Yeah." is neutral 418, change 61, sustain 11 times). The previous therapist turn disambiguates
   them ("Yeah." after "you can see some advantages to reducing..." is change).
   → **Feed the model (previous turn, utterance) as a sentence pair.** Context length is an ablation (0, 1, 3 turns).
   The pair fits easily: median 38 RoBERTa tokens, 99th percentile 192, and only 0.1% over 256, so `max_len=128`
   (4.4% truncated) or 192 is enough and fast on CPU.
4. **The dialogue carries strong signal.** The previous client label is the strongest associate of the current one
   (V = 0.38, because talk type persists). Open questions raise change talk (lift 1.46) and giving information lowers it
   (0.37), in line with MI theory. A probe on dialogue metadata reaches macro-F1 0.57, but it uses the *gold* previous
   label, which is an **oracle** feature not available at inference. Use it only as an analysis, or with predicted labels.
5. **Bag-of-words baselines are weak.** TF-IDF + logistic regression gets macro-F1 0.50 (sustain F1 0.29), and adding the
   previous turn as TF-IDF does not help (0.50). The gain from context needs a model that reads the pair jointly, which
   motivates the transformer. Length alone gives 0.36, because neutral utterances are short (median 4 words vs 15–17).
   → Run a **length-controlled evaluation** so the model is not just a length detector.
6. **Lexical cues fit MI theory, with a topic shortcut.** Change words are commitment and ability modals (I'll, could,
   would, need, try, wanna). Sustain words include negations (50% of sustain utterances vs 19% of neutral ones) but also
   topic words (smoking, cigarette, beers). Label × topic V is 0.17.
   → Use **topic as a fairness / robustness axis.** The test split already has 20.6% of utterances from topics unseen in
   train, so this is a built-in unseen-topic evaluation.
7. **MI quality is a subgroup with clinical meaning.** High-quality sessions have a median per-session change ratio of 0.74,
   against 0.27 for low-quality ones (Mann–Whitney p = 0.003). That is the expected clinical signal: an aggregated model
   output could flag poor sessions. Low-quality sessions are only 8.7% of client utterances (23 transcripts), so they are
   an **under-represented subgroup** to report separately.
8. **The domain shift from Disneyland is large in register, not in vocabulary.** Disneyland covers 97% of AnnoMI tokens,
   yet the unigram JS distance is 0.56. Reviews have a median of 81 words; utterances have 8. Utterances are spoken
   first-person dialogue ("I" is 6× more frequent, "yeah" and "um" are almost absent in reviews). Fillers appear in 36% of
   client utterances and self-repairs ("--") in 9%.
   → Preprocessing ablation: keep vs drop fillers and non-verbal cues. They are weakly informative: fillers have V = 0.09,
   and sustain and change speakers hesitate more.
9. **The data are clean and the splits are sound.** There are no missing labels. 43 topics remain after normalising
   whitespace variants. Timestamps are monotonic in 125/133 transcripts. Splits are grouped by transcript (93/21/19),
   with the same label mix (sustain 11.1 / 10.6 / 12.6%) and low-quality sessions in every split. The dataset is small,
   with 3,336 training utterances, so expect high variance. → **Report mean ± std over 3+ seeds.**
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path("notebooks/01_annomi_eda.ipynb")
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
