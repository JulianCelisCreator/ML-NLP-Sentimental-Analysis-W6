<div class="title-page">

<p class="course">Machine Learning 2026-III · Universidad Distrital Francisco José de Caldas<br>Workshop No. 6 — Medical Domain Adaptation &amp; Clinical Integration</p>

<h1 class="title">From Theme-Park Reviews to the Therapy Room: Transferring a Sentiment Model to Client Talk in Motivational Interviewing</h1>

<p class="authors">Team 4 — Xiomara Salome Arias Arias · Julian David Celis Giraldo · Alejandro Gomez Moyano</p>
<p class="authors">Professor: Eng. Carlos Andrés Sierra, M.Sc.</p>
<p class="authors">Repository: github.com/JulianCelisCreator/ML-NLP-Sentimental-Analysis-W6 (tag <code>v1.0-medical-final</code>)</p>

</div>

## 1. Abstract

**Original domain.** Over Workshops 1–5 our team built a three-class sentiment classifier (negative, neutral, positive) for 42,632 Disneyland reviews. A fine-tuned RoBERTa-base reached a test macro-F1 of 0.713, and VAE- and GAN-based embedding augmentation added about 0.005 on top of it.

**Medical task.** Workshop 6 transfers this work to clinical psychology. We classify each client utterance in motivational interviewing (MI) counselling sessions from the expert-annotated AnnoMI dataset as *sustain talk* (arguing for the status quo), *neutral*, or *change talk* (arguing for behaviour change). In MI research, the balance between change and sustain talk is a process marker linked to treatment outcome. We map it onto our sentiment classes: sustain → negative, neutral → neutral, change → positive.

**Transfer strategy.** We compared four strategies: zero-shot, frozen encoder with a new head, partial unfreezing, and full fine-tuning. Each was tried from two starting points: the Disneyland checkpoint and generic `roberta-base`. We also ran from-scratch baselines, ablations of dialogue context, transcription cleaning and class balancing, and a re-use of our Workshop 5 conditional WGAN-GP for minority-class synthesis. Every configuration was trained with three seeds, and model selection used validation only.

**Results.** The selected model is `roberta-base` fully fine-tuned on the client utterance without context. It reaches a test macro-F1 of **0.595 ± 0.008**, and 0.606 when the three seeds are ensembled. That compares with 0.53–0.55 for published fine-tuned-transformer baselines on AnnoMI and **0.719 for a human expert** scored against the majority of nine other experts.

Two transfer results stand out:
- **Zero-shot transfer from Disneyland fails** (0.33–0.35).
- **The Disneyland fine-tuning adds nothing** over generic pre-training: −0.015 macro-F1 (95% CI −0.06 to 0.04).

Integrated Gradients shows that a model given the therapist's previous turn leans on that turn as a shortcut: 64% of its attribution goes there when it predicts neutral. This explains why adding context did not help.

**Clinical feasibility.**
- At a validation-chosen threshold for ≥ 0.90 specificity, the sustain-talk detector reaches 0.46 sensitivity, 0.48 PPV and 0.92 NPV.
- Aggregated per session, the model's estimate of the change-talk ratio correlates with the experts' estimate (Spearman ρ = 0.56, p = 0.015).

The system is therefore plausible as a **session-level feedback tool for MI training and supervision**. It is not adequate for decisions about individual patients.

## 2. Introduction

Sentiment analysis asks whether a text expresses a positive or negative attitude towards something. In Workshops 1–5 that "something" was a theme park. We cleaned and split the Disneyland reviews (W1), fine-tuned BERT-family transformers (W2), modelled visitor-complaint dialogues as a reinforcement-learning problem (W3), learned compact representations with autoencoders and VAEs (W4), and generated synthetic review embeddings with GANs (W5). The question for this final workshop is whether any of that machinery is useful in healthcare.

Mental and behavioural health is a natural target. Excessive alcohol use, smoking, drug use, poor medication adherence and physical inactivity are among the leading modifiable causes of disease. **Motivational interviewing** (Miller & Rollnick, 2013) is one of the best-supported brief counselling methods for these behaviours. In MI the counsellor does not lecture the client. Instead the counsellor *evokes* the client's own reasons to change.

What the client says during the session therefore matters:
- *Change talk*: "I'd like to go down to five cigarettes".
- *Sustain talk*: "I just enjoy it; I don't really think about quitting".

Higher proportions of change talk relative to sustain talk are associated with better outcomes (Magill et al., 2018). Training and supervising MI counsellors traditionally relies on human coders who listen to recordings and code every utterance with instruments such as the MITI (Moyers et al., 2016). This is slow and expensive, which is why automatic coding has been studied for a decade (Atkins et al., 2014; Tanana et al., 2016).

Client talk type is, in effect, **sentiment towards behaviour change**. It has a negative pole, a neutral majority and a positive pole, with the same three-way structure and a similar class imbalance as our Disneyland task. That makes it a fair test of transfer:
- The label space lines up exactly with the W2 classifier head.
- The input, by contrast, changes from long written reviews to short spoken utterances in a two-party dialogue.

Our contributions are:
1. A leakage-free, transcript-grouped benchmark of client talk type on AnnoMI.
2. A systematic comparison of transfer strategies and initialisations, with clinical metrics at validation-chosen operating points.
3. Ablations of dialogue context, transcription cleaning and class balancing, including our W5 GAN.
4. A token-attribution analysis that explains *why* some transfer choices failed.
5. A structured assessment of what clinical deployment would require.

## 3. Background

### 3.1 The clinical "modality": counselling transcripts

The brief describes imaging modalities (X-ray, CT, MRI). Our modality is the **transcribed counselling session**: a sequence of alternating therapist and client utterances with timestamps. Its quirks play the role that contrast and noise play in images:
- Utterances are short; the median client utterance has 8 words.
- They are full of disfluencies ("um", "I-I", "--") and non-verbal cues such as "[laughs]" or "[crosstalk]".
- Much of their meaning depends on the previous turn. An isolated "Yes." can be change talk when it agrees with a reflection about a plan to cut down drinking.

Annotation quality also varies: experts agree only moderately on client talk type (Section 6.2).

### 3.2 Clinical workflow

MI fidelity is assessed in three situations:
- training of new counsellors;
- clinical supervision;
- quality assurance in trials and services.

A supervisor or trained coder listens to a 20-minute sample of a session and assigns behaviour codes. The MITI 4 then summarises the therapist's behaviour with indices such as the reflection-to-question ratio and the share of complex reflections. Client language is coded with the client language system (change, neutral, sustain) of the MISC/CLEAR tradition. An automatic coder would sit **after the session**, on a recording, and produce a feedback report. It would not intervene in real time and would not make treatment decisions.

### 3.3 Regulatory landscape

Software intended to diagnose, treat or prevent disease can be regulated as **Software as a Medical Device (SaMD)**. The IMDRF risk framework (IMDRF, 2014) grades SaMD by the significance of the information it provides and the seriousness of the condition.

In the United States, devices reach the market through three routes:
- **510(k) clearance**, which requires substantial equivalence to an existing predicate device.
- **De Novo** classification, for novel low-to-moderate-risk devices.
- **Premarket approval (PMA)**, for high-risk class III devices.

The FDA's 2019 discussion paper and its 2021 action plan add a *predetermined change control plan* for machine-learning models that are retrained after deployment (FDA, 2019; FDA, 2021). Software used only to train or support clinicians, which shows them the basis of its output, can fall outside device regulation under section 520(o) of the FD&C Act, added by the 21st Century Cures Act.

On privacy:
- **HIPAA** (45 CFR Parts 160 and 164) protects health information. Psychotherapy notes receive additional protection.
- **42 CFR Part 2** protects records of substance-use-disorder treatment, which covers many AnnoMI topics.
- In Colombia, health data is *sensitive data* under Ley Estatutaria 1581 de 2012, and medical devices are registered with INVIMA under Decreto 4725 de 2005.

## 4. Baseline Methods

### 4.1 Workshop 1 baselines in the original domain

Workshop 1 established classical baselines on the Disneyland split (29,842 / 6,395 / 6,395 reviews; negative 8.5%, neutral 12.0%, positive 79.5%):

| W1 model (TF-IDF features) | Test macro-F1 | Accuracy | AUC-ROC |
|---|---:|---:|---:|
| Logistic regression (balanced) | **0.617** | 0.779 | 0.888 |
| Multinomial Naive Bayes | 0.430 | 0.801 | 0.829 |
| Random forest | 0.304 | 0.796 | 0.862 |
| Majority class | 0.295 | 0.795 | 0.500 |

High accuracy with near-chance macro-F1 (Naive Bayes, random forest) was our first lesson about imbalance. It is the same lesson clinical metrics teach in medicine.

### 4.2 Published AnnoMI benchmarks

Client talk type classification on AnnoMI has been reported by the dataset authors and by later work. We read the numbers directly in the sources:

| Source | Model | Protocol | Client macro-F1 |
|---|---|---|---:|
| Wu et al. (2022b), Interspeech | roberta-base fine-tuned | 5-fold CV, dialogue-exclusive folds | 0.53 |
| Wu et al. (2023), Future Internet, as reported by Hossain et al. (2024) | transformer baseline | as published | 0.55 |
| Hossain et al. (2024), M3TCM | text only, no context | 5-fold CV stratified by video, 125 sessions | 0.57 |
| Hossain et al. (2024), M3TCM | text only, 10-utterance context | same | 0.63 |
| Hossain et al. (2024), M3TCM | text + audio, multi-task, context | same | 0.66 |

Wu et al. (2022b) also report an inter-annotator Fleiss' κ of 0.47 for client talk type and 0.74 for therapist behaviour. These match the values we computed independently on the 10-annotator subset (0.467 and 0.737), which is a useful check of our data handling.

These numbers use cross-validation, so they are indicative rather than strictly comparable to our fixed split.

### 4.3 Human performance

The full AnnoMI release contains 212 client utterances labelled by all ten experts. Scoring each expert against the majority vote of the other nine gives a **macro-F1 of 0.719 ± 0.076** (range 0.60–0.81). This is the closest analogue to "radiologist performance" for our task, and a realistic ceiling for any model trained on these labels.

## 5. Domain-Specific Models (W2–W5, original domain)

| Workshop | Technique | Best result on Disneyland test |
|---|---|---|
| W2 | Fine-tuned transformers (head + tail truncation, class weights) | RoBERTa-base macro-F1 **0.713** (accuracy 0.846, AUC 0.936, negative recall 0.73); BERT-base 0.697; BiLSTM + GloVe 0.614 |
| W3 | Reinforcement learning (DQN) for a complaint-handling dialogue policy | 95.0% satisfied simulated visitors and 72.0% of complaints resolved, against 66.2% and 9.0% for a random policy |
| W4 | VAE over RoBERTa embeddings for augmentation | W2 head + VAE synthetic embeddings 0.718 ± 0.002 (real data only: 0.713) |
| W5 | Vanilla, conditional and WGAN-GP GANs over RoBERTa `<s>` embeddings | conditional GAN augmentation 0.720 ± 0.002 (+0.007) |

The components that can transfer to the clinical task are:
- the W2 RoBERTa encoder and its 3-class head;
- the training recipe (class-weighted loss, validation-based early stopping, head + tail truncation);
- the W5 conditional WGAN-GP over sentence embeddings, re-trained on the new domain;
- the W1 evaluation discipline (frozen splits, macro-F1, per-class recall).

The W3 dialogue policy does not transfer to an utterance classifier. Its relevance is to our Final Project, where a counselling dialogue agent could use this classifier as a reward signal.

## 6. Medical Domain Transfer

### 6.1 Dataset

AnnoMI (Wu et al., 2022a; 2023) contains 133 professionally transcribed MI demonstrations from public videos:
- 110 sessions show high-quality MI and 23 low-quality MI.
- 44 topic labels collapse to 43 after we normalised whitespace variants.
- There are 9,699 utterances in total: 4,882 by the therapist and 4,817 by the client.

**Labels.** Client talk type is neutral 64.4%, change 24.4% and sustain 11.2% (imbalance ratio 5.7). The negative class is rare, as in Disneyland, where negative reviews were 8.5%, but the majority class shifts from positive to neutral (Figure 1).

**Splits.** We split **by transcript**, never by utterance. The split is stratified by MI quality and selected among 2,000 seeded candidates so that the label mix matches the corpus. The result is 93 / 21 / 19 sessions, with 3,336 / 743 / 738 client utterances. Sustain makes up 11.1 / 10.6 / 12.6% of each split, and low-quality sessions appear in every split. 20.6% of the test utterances come from topics never seen in training, which gives a built-in unseen-topic test.

![Figure 1. Client talk type distribution in AnnoMI and the prior shift from the Disneyland task.](../../notebooks/figures/annomi_eda/01_label_distribution.png)

### 6.2 What the exploratory analysis told us

The full univariate, bivariate and multivariate analysis is in `notebooks/01_annomi_eda.ipynb` (23 figures). Five findings shaped the experiments.

1. **Humans agree only moderately** (Figure 2). Fleiss' κ is 0.47, so model errors near the class boundaries are partly label noise.
2. **Short utterances are ambiguous without context.** 22% of client utterances are exact repeats of a text that carries more than one label: "Yeah." is neutral 418 times, change 61 times and sustain 11 times. This motivated the dialogue-context experiments.
3. **The therapist's act predicts the client's response** (Figure 3). After an open question, change talk is 1.46 times more likely than its base rate; after the therapist gives information, it is 0.37 times as likely. This is consistent with MI theory and was a further reason to try context.
4. **Shortcut risks:**
   - *Length*: a length-only probe reaches macro-F1 0.36, because neutral utterances are short (median 4 words against 15–17).
   - *Topic*: sustain vocabulary includes "smoking" and "cigarette".
5. **The domain shift is in register, not vocabulary.** Disneyland covers 97.2% of AnnoMI client tokens, but the Jensen–Shannon distance between the unigram distributions is 0.56. Reviews have a median of 81 words; client utterances have 8. "I" is six times more frequent in AnnoMI, and "um" and "yeah" are practically absent from reviews.

![Figure 2. Inter-annotator agreement on the 212 client utterances labelled by all ten experts: majority share, label confusion between experts and each expert against the others.](../../notebooks/figures/annomi_eda/14_annotator_agreement.png)

![Figure 3. Client label after each therapist act (left) and lift over the base rate (right).](../../notebooks/figures/annomi_eda/08_label_by_previous_therapist_act.png)

### 6.3 Medical-specific preprocessing

`src/medical_preprocessing.py` implements the modality-specific handling.

**Text normalisation.** We normalise unicode quotes and dashes and offer two optional cleaning steps:
- removing non-verbal cues ("[laughs]", 4.2% of client utterances);
- removing fillers ("um", "uh", "mm-hmm", 35.8%).

An utterance made only of fillers ("Mm-hmm.") is kept verbatim, because it is a meaningful backchannel.

**Dialogue context.** The input is a RoBERTa sentence pair: `<s> previous turns </s></s> client utterance </s>`. The truncation is dialogue-aware: the client utterance keeps at least 96 of the 128 tokens, and the context keeps its most recent end. The pair has a median length of 38 tokens and a 99th percentile of 192, so `max_len = 128` truncates only 4.4% of the inputs.

**Class imbalance.** We compared five strategies:
- class-weighted cross-entropy;
- oversampling;
- SMOTE;
- the W5 conditional WGAN-GP;
- no balancing.

**Augmentation.** Generic text augmentation (random word deletion, synonym swaps) would destroy the exact wording that defines talk type: "I'll try" versus "I'll try, but". Augmentation was therefore done in embedding space with the W5 GAN, where class identity is controlled by the conditional label.

### 6.4 Transfer strategies

`src/transfer.py` loads the W2 checkpoint unchanged. Its `encoder.*` and `classifier.*` weights fit our `TalkTypeClassifier`, and its label order (negative, neutral, positive) equals ours (sustain, neutral, change). We evaluated:

| Strategy | What is trained | Initialisation |
|---|---|---|
| Zero-shot | nothing | W2 Disneyland |
| Feature reuse (frozen) | linear head on cached `<s>` features | W2 / roberta-base |
| Hybrid (partial) | top 4 transformer layers + head | W2 |
| Full fine-tuning | all 124.6 M parameters | W2 / roberta-base |

Fine-tuning used:
- AdamW with a learning rate of 2e-5 for the encoder and 1e-4 for the head, weight decay 0.01, and 10% linear warm-up;
- up to 6 epochs, with early stopping (patience 2) on validation macro-F1;
- batch size 16, with length-grouped batching to reduce padding;
- class-weighted cross-entropy and bfloat16 autocast.

Training ran on an AMD Radeon RX 9060 XT (ROCm 7.2). One epoch takes about 17 s on this GPU, compared with an estimated 9 minutes on the 6-core CPU.

### 6.5 Transfer results

Figure 4 and the table below summarise test macro-F1 (mean ± std over seeds 42, 43 and 44).

| Configuration | Val macro-F1 | Test macro-F1 | Sustain sens. | Change sens. | Train time |
|---|---:|---:|---:|---:|---:|
| W2 Disneyland, zero-shot (no context) | 0.300 | 0.354 | 0.11 | 0.50 | — |
| W2, frozen encoder + head | 0.497 | 0.546 ± 0.017 | 0.36 | 0.57 | 1.5 s + 25 s features |
| roberta-base, frozen encoder + head | 0.493 | 0.541 ± 0.015 | 0.33 | 0.54 | 2.2 s + 25 s |
| W2, top-4 layers + head | 0.521 | 0.567 ± 0.012 | 0.48 | 0.56 | 42 s |
| W2, full fine-tune (1-turn context) | 0.518 | 0.568 ± 0.007 | 0.46 | 0.48 | 97 s |
| roberta-base, full fine-tune (1-turn context) | 0.569 | 0.576 ± 0.005 | 0.43 | 0.50 | 104 s |
| W2, full fine-tune, no context | 0.552 | 0.591 ± 0.013 | 0.42 | 0.57 | 85 s |
| **roberta-base, full fine-tune, no context (selected)** | **0.570** | **0.595 ± 0.008** | 0.42 | 0.52 | 123 s |
| TF-IDF + logistic regression (scratch) | 0.517 | 0.541 | 0.37 | 0.59 | 13 s (CPU) |
| BiGRU, random embeddings (scratch) | 0.491 | 0.508 ± 0.013 | 0.29 | 0.49 | 82 s (CPU) |

![Figure 4. Test macro-F1 of every configuration (mean ± std over seeds). The dashed line is the human expert.](../../runs/workshop6/evaluation/figures/family_comparison.png)

**What worked**
- *Full fine-tuning of a pre-trained transformer.* It beats training from scratch:
  - +0.05 over the BiGRU (paired cluster bootstrap over test transcripts, p = 0.049);
  - +0.04 over TF-IDF (p = 0.096).
- *Partial unfreezing.* Updating only the top four layers matches full fine-tuning (+0.012, n.s.) in 43% of the time and 41% of the peak GPU memory (1.46 GB against 3.52 GB).

**What failed, and why**
- **Zero-shot transfer** fails badly, scoring below TF-IDF. The Disneyland head encodes a prior with 80% positive, so it labels half the utterances as change (flag rate 0.50) and almost never detects sustain talk (sensitivity 0.11). Even the *ranking* is near chance (macro AUC 0.52). Being negative about Disneyland queues is not the same thing as arguing against quitting smoking.
- **Disneyland fine-tuning added nothing over generic pre-training:** −0.015 macro-F1 (95% CI −0.057 to 0.041). With a frozen encoder the two initialisations are equivalent (0.546 against 0.541). With full fine-tuning, generic pre-training is ahead on validation (0.569 against 0.518).

  This mirrors the warning of Raghu et al. (2019) that ImageNet features transfer less than assumed to medical images, and the finding of Gururangan et al. (2020) that pre-training *in* the target domain helps more. Our sentiment fine-tuning specialised the encoder towards long, written, evaluative text about leisure. The target is short, spoken, first-person and motivational.

### 6.6 How much is transfer, how much is adaptation?

Decomposing test macro-F1 for the W2 initialisation:

| Step | Macro-F1 | Gain |
|---|---:|---:|
| Disneyland model as is (zero-shot) | 0.334 | — |
| + new head on frozen features | 0.546 | +0.21 |
| + full fine-tuning | 0.568 | +0.02 |
| + dropping the dialogue context | 0.591 | +0.02 |

Almost all of the gain comes from **re-learning the label mapping and prior on in-domain data** (the head). Generic language knowledge in the encoder is what transfers. The Disneyland-specific knowledge does not.

## 7. Medical Evaluation

All clinical numbers below come from `src/evaluate_medical.py` and `src/medical_metrics.py`. Confidence intervals use a **cluster bootstrap over the 19 test transcripts** (2,000 resamples), because utterances of one session are not independent. Thresholds are always **chosen on the validation split and then applied unchanged to test**.

### 7.1 Clinical metrics of the selected model

The representative seed of the selected configuration (the seed with the median validation score) has a test macro-F1 of **0.586 (95% CI 0.550–0.628)**. Per class (one-vs-rest, default argmax decision):

| Class | Prevalence | Sensitivity | Specificity | PPV | NPV | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sustain (negative) | 12.6% | 0.387 | 0.943 | 0.493 | 0.914 | 0.754 | 0.463 |
| Neutral | 63.0% | 0.826 | 0.575 | 0.768 | 0.660 | 0.739 | 0.779 |
| Change (positive) | 24.4% | 0.506 | 0.867 | 0.552 | 0.845 | 0.729 | 0.553 |

Specificity is high for both minority classes, but sensitivity is modest. When the model says "sustain" it is right about half the time (PPV 0.49), against a 12.6% base rate. When it does not say "sustain" it is right 91% of the time.

### 7.2 Threshold analysis and operating points

A clinician or supervisor must choose the operating point. Figure 5 sweeps the decision threshold on p(sustain) and p(change); the table reports points chosen on validation.

| Detector | Operating point (chosen on validation) | Threshold | Sensitivity | Specificity | PPV | NPV | Flag rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Sustain | specificity ≥ 0.90 | 0.32 | 0.462 | 0.927 | 0.478 | 0.923 | 12.2% |
| Sustain | Youden (max sens + spec) | 0.08 | 0.634 | 0.845 | 0.371 | 0.941 | 21.5% |
| Change | specificity ≥ 0.90 | 0.78 | 0.339 | 0.943 | 0.656 | 0.816 | 12.6% |
| Change | Youden | 0.42 | 0.544 | 0.851 | 0.541 | 0.853 | 24.5% |
| Change | sensitivity ≥ 0.80 | 0.04 | 0.844 | 0.272 | 0.272 | 0.844 | 75.6% |

The high-sensitivity point for change talk flags three quarters of all utterances, so it is useless in practice. For a supervision report, the Youden points are sensible: they find 54–63% of each minority class while flagging between a fifth and a quarter of the utterances. No threshold in the validation sweep (0.02–0.98) reached 0.80 sensitivity for sustain talk, which is an honest limitation of the selected model. Earlier, less specific models do reach it (Section 7.6).

![Figure 5. Threshold sweep of the sustain and change detectors on the test split: sensitivity, specificity, PPV and NPV.](../../runs/workshop6/evaluation/figures/threshold_sweep.png)

![Figure 6. One-vs-rest ROC and precision-recall curves of the selected model (test). Dotted lines mark prevalence.](../../runs/workshop6/evaluation/figures/roc_pr.png)

### 7.3 Calibration

Fine-tuned transformers are over-confident (Guo et al., 2017). The representative seed has a top-label expected calibration error (ECE) of 0.120 (Figure 7). Averaging the three seeds lowers it to 0.114. Temperature scaling fitted on validation (T = 1.75) further reduces the test negative log-likelihood from 0.792 to 0.764 and the ECE to 0.110, without changing any decision. The remaining miscalibration is concentrated in the confident neutral predictions on short backchannels.

![Figure 7. Confusion matrix (row-normalised) and reliability diagram of the selected model on the test split.](../../runs/workshop6/evaluation/figures/confusion_calibration.png)

### 7.4 Session-level validity

Supervisors do not read utterance labels; they read session summaries. For each of the 18 test sessions that contain any change or sustain talk, we compare the expert change-talk ratio, change / (change + sustain), with the model's expected ratio, computed from summed probabilities. The two correlate with **Spearman ρ = 0.56 (p = 0.015)**, Pearson r = 0.55 and a mean absolute error of 0.22 (Figure 8). Session aggregates are therefore more trustworthy than single utterances, but an error of ±0.2 on a 0–1 ratio still limits use to coarse feedback ("mostly change talk" versus "mostly sustain talk").

![Figure 8. Per-session change-talk ratio: expert labels against the model's estimate (test sessions; size = number of client utterances).](../../runs/workshop6/evaluation/figures/session_change_ratio.png)

### 7.5 Comparison with baselines and human performance

| Reference | Macro-F1 |
|---|---:|
| Majority class (always neutral) | 0.26 |
| W2 Disneyland zero-shot | 0.33–0.35 |
| TF-IDF + logistic regression (ours) | 0.54 |
| Wu et al. (2022b), roberta-base, 5-fold CV | 0.53 |
| Wu et al. (2023), as reported by Hossain et al. (2024) | 0.55 |
| Hossain et al. (2024), text only, no context | 0.57 |
| **Ours, selected (3-seed mean / seed ensemble)** | **0.595 / 0.606** |
| Hossain et al. (2024), text only, 10-turn context, RoBERTa-large | 0.63 |
| Hossain et al. (2024), text + audio + context | 0.66 |
| Human expert vs majority of 9 experts | 0.719 |

Our text-only, single-utterance model exceeds the published fine-tuned RoBERTa baselines and the comparable M3TCM text-only, no-context variant. It reaches about 83% of the human score. Multimodal models with long context and RoBERTa-large remain better: prosody and a ten-turn window carry information that our setup does not use. The master table in Section 7.6 places these results next to Workshops 1–5.

### 7.6 Master comparison table (W1–W6)

The Disneyland rows are a different task and dataset. They show where each technique came from and how much harder the clinical task is: the same RoBERTa recipe drops from 0.713 to about 0.59. They are not a like-for-like comparison.

| Workshop | Domain / task | Method | Macro-F1 | Notes |
|---|---|---|---:|---|
| W1 | Disneyland sentiment | TF-IDF + logistic regression | 0.617 | best classical baseline |
| W2 | Disneyland sentiment | RoBERTa-base fine-tuned | **0.713** | AUC 0.936; negative recall 0.73 |
| W2 | Disneyland sentiment | BERT-base / BiLSTM + GloVe | 0.697 / 0.614 | |
| W3 | Disneyland complaint dialogue | DQN policy (RL) | — | 95.0% satisfied, 72.0% complaints resolved |
| W4 | Disneyland sentiment | W2 + VAE synthetic embeddings | 0.718 | +0.005 over real data |
| W5 | Disneyland sentiment | W2 + conditional GAN embeddings | 0.720 | +0.007 over real data |
| W6 | AnnoMI talk type | W2 zero-shot | 0.334 | **fails to transfer** |
| W6 | AnnoMI talk type | W2 frozen / top-4 / full fine-tune | 0.546 / 0.567 / 0.568 | transfers after re-training |
| W6 | AnnoMI talk type | **roberta-base, full, no context** | **0.595** | **best**; sustain spec. 0.94, NPV 0.91 |
| W6 | AnnoMI talk type | W2 frozen + W5 cWGAN-GP synthesis | 0.527 | GAN = class weights |
| W6 | AnnoMI talk type | TF-IDF + LR / BiGRU (scratch) | 0.541 / 0.508 | |
| Published | AnnoMI talk type | Wu 2022b / Wu 2023 / M3TCM | 0.53 / 0.55 / 0.57–0.66 | 5-fold CV |
| Human | AnnoMI talk type | expert vs 9 experts | 0.719 | κ = 0.47 |

Clinical metrics at several thresholds for every W6 model are in `runs/workshop6/evaluation/master_table.md`. For example, at its Youden point the frozen-W2 model reaches 0.86 sensitivity for sustain talk at 0.59 specificity. The top-4 model reaches 0.88 at 0.63, and the fully fine-tuned W2 model 0.81 at 0.68.

## 8. Interpretability Analysis

### 8.1 Method

Grad-CAM needs convolutional feature maps, so for text we use **Integrated Gradients** (IG; Sundararajan et al., 2017), the most widely used axiomatic attribution method for transformers. IG integrates the gradient of the predicted class probability along a straight path from a baseline input to the real input, in word-embedding space. The baseline replaces every word by `<pad>` and keeps the special tokens.

We use 128 integration steps. The *completeness* axiom (attributions sum to p(x) − p(baseline)) holds with a mean absolute error of 0.015 (95th percentile 0.055) for the selected model. For the context model, whose inputs are longer, the figures are 0.045 and 0.14.

Every test prediction is stored with its input, output and the five most influential words (`test_attributions.parquet`). Fourteen candidate cases per model were selected systematically:
- confident and typical correct cases of each class;
- the most confident error of each class;
- backchannels of each label.

After removing duplicates, 12 cases per model remained, and each has a written reading (`runs/workshop6/interpretability/*/cases.md`). We analysed the selected model and, to explain the context ablation, the context model.

### 8.2 Do explanations align with MI knowledge?

**Often yes.**
- For the selected model, the words that receive the most attribution towards change talk across the whole test set are *will, hope, definitely, I'll, try, good, help*. These are the desire, ability and commitment components (DARN-CAT) that MI training teaches coders to listen for.
- In the selected model's case 7, "What I'd like to do is maybe go down to five cigarettes" is classified as change talk with p = 1.00 because of `do`, `I'd`, `like`, `go`: a desire plus a concrete plan (Figure 9).
- Sustain decisions rest on reasons for the status quo ("I just **enjoy** it", "I'm not ready to give it up right **now**").

**Less reassuringly**, the single most attributed word towards sustain talk is `cigarette`, followed by `yeah`, `now` and `uh`. The topic word confirms the topic shortcut predicted by the EDA, and the fillers echo the finding that sustain speakers hesitate more. Neither is a legitimate reason to code an utterance as sustain talk.

![Figure 9. Selected model, case 7 (correct change talk). Blue words push towards the predicted class.](../../runs/workshop6/interpretability/final_rbase_full_ctx0_s43/figures/case_07.png)

### 8.3 Why the dialogue context did not help

Across the test set, the context model puts **52% of its attribution on the therapist's turn**:

| Prediction | Correct | Wrong |
|---|---:|---:|
| Neutral | 64% | 43% |
| Change | 41% | 47% |
| Sustain | 24% | 32% |

*Share of attribution on the therapist turn, by predicted class and correctness.*

For change and sustain, *errors* lean more on the context than correct predictions do. The qualitative cases show three mechanisms:
- **Conversation phase as a shortcut.** "Mm-hmm" after the therapist's greeting is predicted neutral with 90% of the attribution on `Hi`, `I'm` and `Therapist:`. The model recognises a session opening and ignores the client.
- **Question type as a shortcut.** "Not more than two drinks" (a minimisation, so sustain talk) is predicted neutral with p = 0.99, because 88% of the attribution sits on the therapist's factual question about quantities (Figure 10).
- **Context used well.** "Right right, yeah" is correctly read as change talk because the model attends to "you wanna look good … she's proud of you" (85% of the attribution). This is exactly the mechanism we hoped for, but it is outweighed by the shortcuts.

The therapist's wording is also topic-laden. The context model drops from 0.60 on seen topics to 0.53 on unseen ones. The no-context model shows no drop (0.601 against 0.606), which is the subgroup evidence that the context transmitted topic shortcuts. With 3,336 training utterances, the model learns these shortcuts faster than the pragmatic inference ("agreeing with a reflection about a plan is change talk") that would make context useful. M3TCM reports the opposite effect, with gains from context (0.57 → 0.63, text only). They used a similar amount of labelled client data (5-fold CV over 6,338 client utterances, so about 3,800 for training per fold), but with a 10-turn window, RoBERTa-large features and multi-task training on the therapist labels, which gives the model explicit structure about the dialogue. Context is therefore not useless; with plain fine-tuning at our data scale it introduced shortcuts.

![Figure 10. Context model, case 3 (error): the decision rests on the therapist's question, and the client's "Not" pushes against it.](../../runs/workshop6/interpretability/final_rbase_full_ctx1_s42/figures/case_03.png)

### 8.4 When explanations are unreliable

Failure analysis matters as much as success analysis.
- **Compositional negation.** In "I would hate to not smoke" (correct sustain), `hate` and `not` each receive attribution *against* sustain. Token-level IG cannot express that the double negation favours smoking, so a clinician reading the highlighted words would be misled even though the label is right.
- **Spurious features.** In "Yes." after a reflection about a plan to cut down drinking (true change, predicted neutral), the disfluency `a-a` in the therapist's turn has the largest attribution (+0.28). The genuine cues `plan`, `make` and `adjustments` point the right way but are outweighed. The explanation exposes a transcription artefact driving the decision, which is useful for debugging and alarming for deployment.
- **Valence is not motivation.** An anxious client ("makes me feel like an idiot … I just shouldn't even bother trying") is labelled neutral by the experts, because it describes feelings rather than a stance on the target behaviour. The model predicts sustain with p = 1.00 (Figure 11). The topic, anxiety management, is unseen in training. This is the clearest residue of sentiment transfer: negative affect is read as resistance.

![Figure 11. Context model, case 6 (error, unseen topic): negative emotion is mistaken for sustain talk.](../../runs/workshop6/interpretability/final_rbase_full_ctx1_s42/figures/case_06.png)

We did not have access to a licensed MI coder for an expert review. The readings were written by the team against the MI coding definitions (Miller & Rollnick, 2013; Moyers et al., 2016), and an expert review is the first item of future work.

## 9. Ablation Studies

All ablations modify the reference model (W2 initialisation, full fine-tuning, one context turn, class weights). They were run with three seeds and compared with paired cluster bootstraps on the test set (seed-ensemble predictions).

| Ablation | Test macro-F1 | Δ vs reference (95% CI) | Reading |
|---|---:|---|---|
| Reference: W2, full, 1-turn context, class weights | 0.568 ± 0.007 | — | |
| (1) Transfer vs scratch: TF-IDF + LR | 0.541 | −0.043 (−0.110, +0.017) | transfer helps, not significant |
| (1) Transfer vs scratch: BiGRU | 0.508 ± 0.013 | −0.050 (−0.102, +0.007), p = 0.049 | transfer helps |
| (1b) Generic pre-training instead of Disneyland | 0.576 ± 0.005 | +0.015 (−0.041, +0.057) | Disneyland adds nothing |
| (2) Medical preprocessing: fillers and cues removed | 0.566 ± 0.025 | +0.002 (−0.030, +0.027) | no effect |
| (2b) Dialogue context: none | 0.591 ± 0.013 | +0.018 (−0.022, +0.060) | context does not help |
| (2b) Dialogue context: 3 turns | 0.580 ± 0.014 | +0.002 (−0.028, +0.042) | no effect |
| (3) Class balancing: none | 0.558 ± 0.031 | −0.011 (−0.047, +0.022) | sustain sensitivity 0.46 → 0.35 |
| (3) Class balancing: oversampling instead of weights | 0.552 ± 0.014 | −0.028 (−0.055, −0.002), p = 0.018 | significantly worse |

**Class balancing with the W5 GAN.** On frozen W2 features (Table below), every balancing strategy raises sustain sensitivity from 0.22 to about 0.45–0.51. The conditional WGAN-GP is not better than simple class weights (+0.005, CI −0.024 to +0.042) and costs about 100 times more compute. Its samples are not copies, though:
- Their Fréchet distance to held-out validation sustain embeddings is 402, against 410 between the real training and validation embeddings.
- Their mean distance to the nearest real training vector is 23.6, against 7.1 for SMOTE, which interpolates between neighbours.

The Wasserstein estimate also grew over the last 100 epochs, a sign that the critic was winning on 369 sustain examples. **With so few minority examples, a GAN cannot add information that the class weights do not already provide.** This confirms, in a new domain, the small gains (+0.005–0.007) we measured in W4 and W5.

| Balancing on frozen W2 features | Test macro-F1 | Sustain F1 | Sustain sensitivity | Compute |
|---|---:|---:|---:|---:|
| None | 0.509 ± 0.016 | 0.27 | 0.22 | 1.6 s |
| Class weights | **0.539 ± 0.009** | 0.40 | **0.51** | 2.1 s |
| Oversampling | 0.532 ± 0.003 | 0.39 | 0.50 | 4.5 s |
| SMOTE | 0.529 ± 0.012 | 0.37 | 0.45 | 3.9 s |
| W5 conditional WGAN-GP | 0.527 ± 0.006 | 0.39 | 0.46 | 228 s |

**Answer to the brief's question.** Most of the medical performance comes from *adaptation*, meaning a new head trained on in-domain labels (+0.21), and only a little from *domain transfer* of the Disneyland weights, which contribute nothing beyond generic pre-training. The adaptation that matters is class balancing, through its effect on sustain sensitivity. Transcription cleaning and context did not matter at this scale.

## 10. Clinical Deployment Assessment

**Clinical problem and stakeholders.** The system addresses the cost of MI fidelity coding. Human coding takes roughly as long as the session itself or longer, needs trained coders and suffers from coder drift. Our intended users are not patients but **counsellors in training, clinical supervisors and quality-assurance teams** in addiction, primary-care and health-behaviour services. After a recorded session, the system would produce a feedback report:
- the trajectory of client change and sustain talk;
- the session's change-talk ratio;
- the utterances that drove it, with highlighted words.

A supervisor would use it to pick which sessions, and which minutes, to review by hand. That fits existing workflows, where supervisors already sample recordings, and keeps a human in the loop.

**Performance significance.** The selected model reaches 83% of the human-versus-human macro-F1 (0.595 against 0.719) and exceeds published fine-tuned-transformer baselines on AnnoMI (0.53–0.57). Utterance-level sensitivity for sustain talk is still only 0.39–0.63, depending on the operating point. Per utterance, the model is therefore *not* a replacement for a coder. Per session, its change-talk estimate correlates moderately with the experts' estimate (ρ = 0.56, MAE 0.22), which supports coarse feedback but not fidelity certification. MITI-based certification uses thresholds such as an R:Q ratio ≥ 1 or ≥ 40% complex reflections (Moyers et al., 2016), and errors of ±0.2 would flip such decisions. There is no FDA performance threshold for this use; the relevant benchmark is inter-coder reliability, and our model sits below it.

**Five failure modes from the test set.** For each, we state the patient risk and how a clinician would catch it.
1. **Modal-verb shortcut.** "I'll really fall and hurt myself … if I don't move around so much" is sustain talk predicted as change with p = 0.99, because of `I'll` and `will`. Harm: it overstates readiness; a supervisor might praise a session in which the client was resisting. Detection: the highlighted words are future-tense modals rather than commitment to the target behaviour, which a coder sees immediately.
2. **Negative affect read as resistance.** An anxious client's distress is predicted as sustain talk (p = 1.00) on an unseen topic, and "I don't wanna go back to the hospital" (a reason to change) is predicted as sustain. Harm: the client is labelled as resistant, which could push a counsellor towards confrontation, the opposite of MI. Detection: the attribution sits on emotion words, not on the behaviour.
3. **Context-dependent backchannels.** "Yes." and "Right." are change or sustain talk only in context, and the no-context model calls them neutral. Harm: under-counting, with low risk to patients. Detection: these are one-word utterances that a reviewer can check against the preceding reflection.
4. **Hedged change talk missed.** "I guess getting into some type of a training program" is change talk predicted as neutral. Utterances of 4–10 words are the weakest subgroup (macro-F1 0.46, sustain sensitivity 0.14). Harm: a productive session looks flat, which is unfair to the counsellor being evaluated. Detection: the session-level ratio disagrees with the supervisor's impression.
5. **Transcription artefacts and conversation phase.** In the context model a disfluency (`a-a`) and the session greeting drove decisions. With automatic speech recognition instead of professional transcripts, such artefacts will multiply. Detection: attributions on non-content tokens.

**Regulatory pathway.** As a *training and supervision* tool that shows its basis to a professional, does not analyse a patient's medical condition and does not drive treatment, the system would likely fall outside the device definition under the clinical-decision-support and non-device provisions of section 520(o). It would need no 510(k). If it were marketed to guide treatment of individual patients with substance-use disorders, it would become SaMD:
- IMDRF category II ("drive clinical management" of a "serious" condition).
- With no predicate device, it would need **De Novo** classification rather than 510(k).
- Retraining would need a predetermined change control plan (FDA, 2021).
- PMA would only apply if it made autonomous high-risk decisions, which we rule out.
- A lab-developed-test route is not relevant to software of this kind.

In Colombia, the same distinction would determine whether an INVIMA sanitary registration is required.

**Privacy and compliance.** Session recordings and transcripts are protected health information. Substance-use counselling records also fall under 42 CFR Part 2, which requires specific patient consent for disclosure. In Colombia, health data is sensitive data under Ley 1581 de 2012, which requires explicit, informed and specific authorisation. Deployment would require:
- written consent for recording and automated analysis;
- on-premise or private-cloud inference (the model needs 0.5–1 GB of GPU memory and 7–15 ms per utterance, so a local server suffices);
- no transmission of transcripts to third-party APIs;
- de-identification of names and places before storage;
- retention limits;
- role-based access, so only the supervisee and the supervisor see a report.

Training on AnnoMI raises no patient privacy issue, because the sessions are public demonstrations, but that also limits validity (see drift below).

**Fairness and bias.** AnnoMI has no demographic metadata (age, gender, race, language variety), so the audit the brief asks for is **impossible on this dataset**, and we report that rather than hide it. We audited the subgroups that do exist:
- *Topic.* The selected model is stable on unseen topics (0.606 against 0.601 seen), but the context model drops to 0.53.
- *Session quality.* Macro-F1 is 0.604 on high-quality and 0.542 on low-quality MI, with only 38 low-quality test utterances.
- *Utterance length.* Medium-length utterances are worst.

The data are English-only, mostly North American and UK demonstrations, often role-played. Before use with Colombian Spanish-speaking clients, the model would need Spanish data annotated by local MI coders and a demographic audit. Without them, groups whose speech differs from the training actors would plausibly be mis-coded more often.

**Explainability for clinicians.** Word highlighting is intuitive for MI supervisors, because coders already justify codes by quoting the client's words. Our failure analysis shows, however, that explanations are unreliable for negations and can point at artefacts. Explanations should therefore be presented as *"words the model relied on"*, never as *"why the client is resistant"*. Supervisors would need a short training on these limits, and the report should flag low-confidence or context-dependent utterances for human review.

**Deployment challenges.** Real deployment needs:
- a speech-recognition and speaker-diarisation front end, with its own error budget;
- monitoring of input drift (vocabulary, length, the share of backchannels) and of label drift, through periodic double-coding of a random 5–10% of sessions by humans;
- a retraining protocol with locked validation sets;
- calibration checks (our ECE is 0.11 after temperature scaling);
- user training.

The largest expected drift is from **role-played demonstrations to real clients**, who are less articulate, more ambivalent and more likely to talk about co-occurring problems. A prospective pilot in which the model's session reports are compared with blinded human coding should precede any routine use. Clinicians must be able to override, and must be told when to: whenever the model's report contradicts what they heard in the session.

## 11. Conclusions and Future Work

We set out to test whether a sentiment model built for theme-park reviews could support clinical psychology. The honest answer has three parts.

1. **The architecture and recipe transfer; the specific knowledge does not.** A pre-trained transformer fine-tuned with class weights on 3,336 expert-labelled utterances reaches a test macro-F1 of 0.595. That is above published fine-tuned baselines on AnnoMI and about 83% of the human score. The Disneyland weights, however, perform exactly like generic `roberta-base`, and zero-shot transfer fails, because sentiment about leisure is not motivation about health behaviour.
2. **Several plausible "medical adaptations" did not help:**
   - dialogue context, which acted as a shortcut, as Integrated Gradients revealed;
   - transcription cleaning;
   - GAN-based minority synthesis, which matched class weights at a hundred times the cost.

   Class weighting was the adaptation that mattered.
3. **The clinically meaningful output is the session, not the utterance.** Session-level change-talk ratios track expert ratios (ρ = 0.56). That supports a supervised feedback tool for MI training, not autonomous coding or patient-level decisions.

**Limitations:**
- a single fixed split with 19 test sessions, which gives wide CIs;
- demonstration sessions, often role-played;
- no demographic data;
- moderate label reliability (κ = 0.47);
- English only;
- no expert review of the explanations.

**Future work:**
- an MI-coder review of the explanations;
- domain-adaptive pre-training on unlabelled counselling transcripts (Gururangan et al., 2020);
- longer context with larger models, now that we know context needs more data or explicit structure (for example, the therapist act label);
- prosodic features, as in M3TCM;
- calibrated, conformal session-level intervals;
- a Spanish-language pilot.

In the Final Project, this classifier becomes the reward signal of a multi-agent counselling dialogue system: a therapist agent rewarded for evoking change talk from a simulated client. That closes the loop from our W3 dialogue policy to a clinically motivated objective.

## 12. References

1. Atkins, D. C., Steyvers, M., Imel, Z. E., & Smyth, P. (2014). Scaling up the evaluation of psychotherapy: evaluating motivational interviewing fidelity via statistical text classification. *Implementation Science*, 9, 49.
2. Caruana, R., Lou, Y., Gehrke, J., Koch, P., Sturm, M., & Elhadad, N. (2015). Intelligible models for healthcare: predicting pneumonia risk and hospital 30-day readmission. *KDD 2015*, 1721–1730.
3. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
4. Congreso de Colombia (2012). Ley Estatutaria 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales.
5. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: pre-training of deep bidirectional transformers for language understanding. *NAACL-HLT 2019*, 4171–4186.
6. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.
7. Esteva, A., Robicquet, A., Ramsundar, B., Kuleshov, V., DePristo, M., Chou, K., Cui, C., Corrado, G., Thrun, S., & Dean, J. (2019). A guide to deep learning in healthcare. *Nature Medicine*, 25, 24–29.
8. FDA (2019). Proposed regulatory framework for modifications to artificial intelligence/machine learning (AI/ML)-based software as a medical device (SaMD). Discussion paper and request for feedback.
9. FDA (2021). Artificial intelligence/machine learning (AI/ML)-based software as a medical device (SaMD) action plan.
10. Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. *Psychological Bulletin*, 76(5), 378–382.
11. Gianfrancesco, M. A., Tamang, S., Yazdany, J., & Schmajuk, G. (2018). Potential biases in machine learning algorithms using electronic health record data. *JAMA Internal Medicine*, 178(11), 1544–1547.
12. Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A., & Bengio, Y. (2014). Generative adversarial nets. *NeurIPS 2014*.
13. Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., & Courville, A. (2017). Improved training of Wasserstein GANs. *NeurIPS 2017*.
14. Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*.
15. Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't stop pretraining: adapt language models to domains and tasks. *ACL 2020*, 8342–8360.
16. Hossain, S. N., Alexandersson, J., & Müller, P. (2024). M3TCM: multi-modal multi-task context model for utterance classification in motivational interviews. arXiv:2404.03312.
17. Howard, J., & Ruder, S. (2018). Universal language model fine-tuning for text classification. *ACL 2018*, 328–339.
18. IMDRF SaMD Working Group (2014). Software as a Medical Device: possible framework for risk categorization and corresponding considerations. IMDRF/SaMD WG/N12FINAL.
19. Jain, S., & Wallace, B. C. (2019). Attention is not explanation. *NAACL-HLT 2019*, 3543–3556.
20. Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: a robustly optimized BERT pretraining approach. arXiv:1907.11692.
21. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*.
22. Magill, M., Apodaca, T. R., Borsari, B., Gaume, J., Hoadley, A., Gordon, R. E. F., Tonigan, J. S., & Moyers, T. (2018). A meta-analysis of motivational interviewing process: technical, relational, and conditional process models of change. *Journal of Consulting and Clinical Psychology*, 86(2), 140–157.
23. Mehrabi, N., Morstatter, F., Saxena, N., Lerman, K., & Galstyan, A. (2021). A survey on bias and fairness in machine learning. *ACM Computing Surveys*, 54(6), 1–35.
24. Miller, W. R., & Rollnick, S. (2013). *Motivational Interviewing: Helping People Change* (3rd ed.). Guilford Press.
25. Mirza, M., & Osindero, S. (2014). Conditional generative adversarial nets. arXiv:1411.1784.
26. Monroe, B. L., Colaresi, M. P., & Quinn, K. M. (2008). Fightin' words: lexical feature selection and evaluation for identifying the content of political conflict. *Political Analysis*, 16(4), 372–403.
27. Moyers, T. B., Rowell, L. N., Manuel, J. K., Ernst, D., & Houck, J. M. (2016). The motivational interviewing treatment integrity code (MITI 4): rationale, preliminary reliability and validity. *Journal of Substance Abuse Treatment*, 65, 36–42.
28. Oakden-Rayner, L., Dunnmon, J., Carneiro, G., & Ré, C. (2020). Hidden stratification causes clinically meaningful failures in machine learning for medical imaging. *ACM Conference on Health, Inference, and Learning (CHIL 2020)*, 151–159.
29. Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). Transfusion: understanding transfer learning for medical imaging. *NeurIPS 2019*.
30. Rajkomar, A., Oren, E., Chen, K., Dai, A. M., Hajaj, N., et al. (2018). Scalable and accurate deep learning with electronic health records. *npj Digital Medicine*, 1, 18.
31. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV 2017*.
32. Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. *ICML 2017*.
33. Tanana, M., Hallgren, K. A., Imel, Z. E., Atkins, D. C., & Srikumar, V. (2016). A comparison of natural language processing methods for automated coding of motivational interviewing. *Journal of Substance Abuse Treatment*, 65, 43–50.
34. U.S. Department of Health and Human Services. HIPAA Privacy Rule, 45 CFR Parts 160 and 164; Confidentiality of Substance Use Disorder Patient Records, 42 CFR Part 2.
35. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *NeurIPS 2017*.
36. Wu, Z., Balloccu, S., Kumar, V., Helaoui, R., Reiter, E., Reforgiato Recupero, D., & Riboni, D. (2022a). Anno-MI: a dataset of expert-annotated counselling dialogues. *ICASSP 2022*, 6177–6181.
37. Wu, Z., Helaoui, R., Reforgiato Recupero, D., & Riboni, D. (2022b). Towards automated counselling decision-making: remarks on therapist action forecasting on the AnnoMI dataset. *Interspeech 2022*.
38. Wu, Z., Balloccu, S., Kumar, V., Helaoui, R., Reforgiato Recupero, D., & Riboni, D. (2023). Creation, analysis and evaluation of AnnoMI, a dataset of expert-annotated counselling dialogues. *Future Internet*, 15(3), 110.

<div class="appendix">

## Appendix A. Reproducibility

The appendix covers the code, the commands, the environment and the hardware.

**Code.** All results are produced by the code in the repository at tag `v1.0-medical-final`:
- `src/transfer.py`, `src/medical_preprocessing.py`, `src/medical_metrics.py`, `src/interpretability.py` and `src/evaluate_medical.py`;
- `src/baselines.py` and `src/gan_balancing.py`;
- the resumable queue `scripts/run_transfer_grid.sh`.

**Commands.**
1. `scripts/run_transfer_grid.sh` trains every configuration with seeds 42–44 (about one hour on the GPU).
2. `python -m src.evaluate_medical` rebuilds every table and figure in Sections 6–9 from the saved predictions.
3. `python -m src.interpretability --checkpoint checkpoints/final_rbase_full_ctx0_s43.pt` regenerates Section 8.

**Checkpoint and split.** The selected checkpoint reproduces its run exactly (test macro-F1 0.5857). The transcript-level split is versioned in `splits/annomi_transcript_splits.json`.

**Environment and hardware.**
- Training: AMD Radeon RX 9060 XT, ROCm 7.2, PyTorch 2.14.1, bfloat16 autocast.
- Analysis: Python 3.14, transformers 5.x, scikit-learn 1.9.

</div>
