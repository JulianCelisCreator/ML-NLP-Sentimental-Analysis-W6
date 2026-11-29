# Qualitative review: Integrated Gradients on test utterances

Model: `final_rbase_full_ctx0_s43.pt`. Colours: blue = pushes towards the predicted class, red = against it.

## Case 1: correct, confident

- **Topic**: smoking cessation (high-quality MI)
- **Context**: (none)
- **Client**: Let me think. Well, I just enjoy it. I think it's, uh-- it's not good for me, I know, but I'm so used to smoking. I don't really think about quitting too much.
- **True / predicted**: sustain / **sustain** (p = 1.00)
- **Attribution on context**: 0%
- **Most influential words**: `enjoy` (client, +0.097), `me,` (client, +0.087), `smoking.` (client, +0.084), `Well,` (client, +0.082), `it.` (client, +0.079), `just` (client, +0.064)
- ![case 1](figures/case_01.png)

**Reading**: Aligned with MI knowledge. The attribution sits on the client's reasons for keeping the behaviour (`enjoy`, `just`, `smoking`), which is how MI defines sustain talk: desire for, and reasons favouring, the status quo. The topic word `smoking` also contributes, which is acceptable here but is the same feature behind the topic shortcut seen in the EDA.

## Case 2: correct, typical

- **Topic**: reducing alcohol consumption (high-quality MI)
- **Context**: (none)
- **Client**: -so, I can't really say that I like that feeling or not, but, it's just like-- I mean, you're just in a good mood.
- **True / predicted**: sustain / **sustain** (p = 0.93)
- **Attribution on context**: 0%
- **Most influential words**: `just` (client, +0.148), `like--` (client, +0.097), `that` (client, +0.082), `you're` (client, +0.078), `in` (client, +0.061), `can't` (client, +0.055)
- ![case 2](figures/case_02.png)

**Reading**: Right answer, weak reasons. The client describes a positive effect of drinking ("you're just in a good mood"), which is genuine sustain talk, but the attribution concentrates on hedges (`just`, `like--`, `can't`) rather than on the content (`good mood`). The model has learned that hesitant, hedged speech co-occurs with sustain talk (EDA: fillers in 43% of sustain utterances).

## Case 3: error, confident

- **Topic**: more exercise / increasing activity (high-quality MI)
- **Context**: (none)
- **Client**: I'll really fall and hurt myself, and this way, if I don't move around so much, there's less chance that I will.
- **True / predicted**: sustain / **change** (p = 0.99)
- **Attribution on context**: 0%
- **Most influential words**: `I'll` (client, +0.195), `will.` (client, +0.158), `fall` (client, +0.157), `really` (client, +0.055), `there's` (client, +0.052), `if` (client, +0.041)
- ![case 3](figures/case_03.png)

**Reading**: Failure mode: modal-verb shortcut. The client argues against exercising ("if I don't move around so much, there's less chance that I will [fall]"), but the future-tense modals `I'll` and `will` carry most of the attribution towards change. The model learned commitment language as a surface cue (I'll, will, could are the top change words) without checking what the client commits to. Clinical impact: it overstates the client's readiness; a supervisor reading the sentence would catch it immediately.

## Case 4: correct, confident

- **Topic**: taking medicine / following medical procedure (high-quality MI)
- **Context**: (none)
- **Client**: Um, I don't know. I don't, um, have that many people-
- **True / predicted**: neutral / **neutral** (p = 0.99)
- **Attribution on context**: 0%
- **Most influential words**: `people-` (client, +0.051), `know.` (client, +0.045), `many` (client, +0.032), `um,` (client, -0.032), `don't` (client, +0.029), `I` (client, +0.018)
- ![case 4](figures/case_04.png)

**Reading**: Correct by default. All attributions are small; the prediction is driven by the absence of change or sustain cues, which is how the model treats neutral (64% of the data). `don't know` and `um` do not push towards either pole.

## Case 5: correct, typical

- **Topic**: completion of community service (high-quality MI)
- **Context**: (none)
- **Client**: Okay.
- **True / predicted**: neutral / **neutral** (p = 0.81)
- **Attribution on context**: 0%
- **Most influential words**: `Okay.` (client, +0.047)
- ![case 5](figures/case_05.png)

**Reading**: Backchannel. "Okay." is neutral in 82 of its 95 occurrences in AnnoMI, so the prior alone gives the right answer; the explanation is a single token and carries no extra information.

## Case 6: error, confident

- **Topic**: smoking cessation (high-quality MI)
- **Context**: (none)
- **Client**: Not gonna worked for me.
- **True / predicted**: neutral / **sustain** (p = 1.00)
- **Attribution on context**: 0%
- **Most influential words**: `Not` (client, +0.639), `gonna` (client, +0.247), `worked` (client, +0.129), `for` (client, +0.076), `me.` (client, -0.002)
- ![case 6](figures/case_06.png)

**Reading**: Failure mode: negation shortcut, plus label ambiguity. `Not` alone carries +0.64 of the probability for sustain (in the EDA, 50% of sustain utterances contain a negation). The previous therapist turn reflects that the client "tried a lot of things", so "Not gonna work for me" is plausibly sustain talk about ability; the experts chose neutral. This is the kind of item on which annotators disagree (client kappa 0.47), so the error is low-harm.

## Case 7: correct, confident

- **Topic**: smoking cessation (high-quality MI)
- **Context**: (none)
- **Client**: What I'd like to do is maybe go down to five cigarettes, in other words, another three a day.
- **True / predicted**: change / **change** (p = 1.00)
- **Attribution on context**: 0%
- **Most influential words**: `do` (client, +0.215), `I'd` (client, +0.186), `to` (client, +0.085), `day.` (client, +0.072), `like` (client, +0.068), `go` (client, +0.064)
- ![case 7](figures/case_07.png)

**Reading**: Aligned with MI knowledge. The client states a desire and a concrete plan ("What I'd like to do is maybe go down to five cigarettes"); attribution sits on `do`, `I'd`, `like`, `go`, i.e. the desire and commitment components of change talk (DARN-CAT).

## Case 8: correct, typical

- **Topic**: managing life (high-quality MI)
- **Context**: (none)
- **Client**: I just want something that is- is gonna be steady and where I can be, you know, even if my kids are in childcare during the day, that I can be home every night and spending time with them and, um, know you really like to get something where, um, I'm just making good money and- and I don't have to worry all the time about money.
- **True / predicted**: change / **change** (p = 0.88)
- **Attribution on context**: 0%
- **Most influential words**: `I` (client, +0.090), `know,` (client, +0.064), `want` (client, +0.061), `and-` (client, -0.050), `can` (client, +0.047), `something` (client, -0.045)
- ![case 8](figures/case_08.png)

**Reading**: Aligned. A long utterance about wanting a steady job: `want`, `can` and `I` (desire, ability, self-reference) push towards change, while fillers (`and-`, `something`) push slightly against. The prediction rests on the client's own motivational language.

## Case 9: error, confident

- **Topic**: managing life (high-quality MI)
- **Context**: (none)
- **Client**: And then, um, I mean-- I guess getting into some type of- some type of a training program that's, you know, short-
- **True / predicted**: change / **neutral** (p = 0.97)
- **Attribution on context**: 0%
- **Most influential words**: `mean--` (client, -0.101), `training` (client, +0.090), `short-` (client, +0.075), `then,` (client, +0.066), `type` (client, -0.058), `into` (client, +0.052)
- ![case 9](figures/case_09.png)

**Reading**: Failure mode: hedged plans without modals. "I guess getting into some type of a training program" is a tentative plan (change talk), but it has no explicit modal verb and starts with hedges (`I mean--` pushes against change). The model misses change talk phrased as a noun phrase. Clinical impact: under-counting change talk would make a session look less productive than it was.

## Case 10: backchannel labelled sustain

- **Topic**: smoking cessation (high-quality MI)
- **Context**: (none)
- **Client**: Right.
- **True / predicted**: sustain / **neutral** (p = 0.94)
- **Attribution on context**: 0%
- **Most influential words**: `Right.` (client, +0.177)
- ![case 10](figures/case_10.png)

**Reading**: Irreducible without context. The previous therapist turn is "You were forced to-" (the client stopped smoking only because they had to), so agreeing with it is sustain talk. A model that sees only "Right." cannot recover this; the context model also fails on this item (see the context model's case 10).

## Case 11: backchannel labelled change

- **Topic**: reducing alcohol consumption (high-quality MI)
- **Context**: (none)
- **Client**: Yes.
- **True / predicted**: change / **neutral** (p = 0.68)
- **Attribution on context**: 0%
- **Most influential words**: `Yes.` (client, -0.082)
- ![case 11](figures/case_11.png)

**Reading**: Irreducible without context. "Yes." agrees with the reflection "you do have sort of a vague plan to make some adjustments in your drinking", which makes it change talk. Without the previous turn the model can only fall back on the prior (neutral).

## Case 12: backchannel labelled neutral

- **Topic**: taking medicine / following medical procedure (high-quality MI)
- **Context**: (none)
- **Client**: Mm-hmm.
- **True / predicted**: neutral / **neutral** (p = 0.85)
- **Attribution on context**: 0%
- **Most influential words**: `Mm-hmm.` (client, -0.036)
- ![case 12](figures/case_12.png)

**Reading**: Backchannel correctly labelled neutral. As with case 5, the decision reflects the class prior for a one-word acknowledgement.
