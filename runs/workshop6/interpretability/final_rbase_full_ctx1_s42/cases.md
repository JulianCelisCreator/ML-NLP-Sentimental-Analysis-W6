# Qualitative review: Integrated Gradients on test utterances

Model: `final_rbase_full_ctx1_s42.pt`. Colours: blue = pushes towards the predicted class, red = against it.

## Case 1: correct, confident

- **Topic**: smoking cessation (high-quality MI)
- **Context**: Therapist: Thanks for coming in and talking with me for a couple of minutes. I understand you don't have very much time, but I really appreciate you stopping by.
- **Client**: Well, I came today because my daughter's in the hospital as well. I think it's important to quit, but I enjoy smoking. I'm not ready to give it up right now. My life is too much in turmoil.
- **True / predicted**: sustain / **sustain** (p = 1.00)
- **Attribution on context**: 15%
- **Most influential words**: `now.` (client, +0.088), `quit,` (client, +0.070), `life` (client, +0.050), `hospital` (client, +0.050), `smoking.` (client, +0.046), `up` (client, +0.043)
- ![case 1](figures/case_01.png)

**Reading**: Aligned with MI knowledge. With the context available, the model still relies on the client (85% of the attribution): `now`, `quit`, `life`, `hospital` capture "I'm not ready to give it up right now. My life is too much in turmoil", a textbook sustain statement about readiness.

## Case 2: correct, typical

- **Topic**: smoking cessation (high-quality MI)
- **Context**: Therapist: So Sandra, what's good about smoking? What do you like about it?
- **Client**: It's very enjoyable, relaxing, you know, a stress reliever. When I'm at work, we all go out and smoke and chit chat and, you know, talk about things. I would hate to not smoke, really. I'd be left out.
- **True / predicted**: sustain / **sustain** (p = 0.95)
- **Attribution on context**: 9%
- **Most influential words**: `left` (client, -0.210), `really.` (client, +0.181), `smoke,` (client, +0.157), `not` (client, -0.125), `work,` (client, +0.102), `hate` (client, -0.100)
- ![case 2](figures/case_02.png)

**Reading**: Correct prediction, unreliable explanation. "I would hate to not smoke" is a double negation in favour of smoking, but `hate` and `not` each receive negative attribution (against sustain) while `really` and `smoke` receive positive. Token-level Integrated Gradients cannot represent compositional negation, so the highlighted words would mislead a clinician even though the label is right.

## Case 3: error, confident

- **Topic**: reducing alcohol consumption (high-quality MI)
- **Context**: Therapist: So, you mentioned, you pretty much will like hold a drink or maybe have a drink or two. What do you thinks is the most alcohol you've ever had in-in one day?
- **Client**: Not more than two drinks.
- **True / predicted**: sustain / **neutral** (p = 0.99)
- **Attribution on context**: 88%
- **Most influential words**: `mentioned,` (context, +0.071), `drink` (context, +0.060), `day?` (context, +0.056), `Not` (client, -0.049), `will` (context, -0.049), `two.` (context, +0.044)
- ![case 3](figures/case_03.png)

**Reading**: Failure mode: the context as a shortcut. 88% of the attribution is on the therapist's question about drinking quantities (`mentioned`, `drink`, `day?`); the model treats the answer as factual information (neutral). The client's minimisation "Not more than two drinks" is sustain talk, and the client's own `Not` actually pushes against the predicted class.

## Case 4: correct, confident

- **Topic**: asthma management (high-quality MI)
- **Context**: Therapist: Hi, I'm Bruce Berger. I work in the clinic and, uh, I noticed that you're in to pick up a prescription for Sarah's, uh, rescue inhaler-
- **Client**: Mm-hmm.
- **True / predicted**: neutral / **neutral** (p = 0.99)
- **Attribution on context**: 90%
- **Most influential words**: `I'm` (context, +0.120), `work` (context, -0.083), `inhaler-` (context, +0.081), `Therapist:` (context, +0.073), `Hi,` (context, +0.064), `for` (context, -0.048)
- ![case 4](figures/case_04.png)

**Reading**: Right for a spurious reason. "Mm-hmm" is neutral, but 90% of the attribution sits on the therapist's greeting (`Hi`, `I'm`, `Therapist:`, `inhaler`). The model has learned the phase of the conversation (session openings are neutral) rather than anything the client said.

## Case 5: correct, typical

- **Topic**: taking medicine / following medical procedure (high-quality MI)
- **Context**: Therapist: What was-- what was your partner's name?
- **Client**: Uh, Kirsty.
- **True / predicted**: neutral / **neutral** (p = 0.92)
- **Attribution on context**: 72%
- **Most influential words**: `name?` (context, +0.064), `Kirsty.` (client, +0.047), `what` (context, -0.028), `partner's` (context, +0.023), `was--` (context, -0.015), `Therapist:` (context, +0.014)
- ![case 5](figures/case_05.png)

**Reading**: Aligned. The therapist asks a closed, factual question ("what was your partner's name?") and `name?` drives the neutral prediction. This matches the EDA: closed questions and information-giving are followed by neutral talk (lift 1.09-1.26).

## Case 6: error, confident

- **Topic**: anxiety management (high-quality MI)
- **Context**:  quite a lot of thoughts rushing through your head then at the point where you get that invitation and you think, "People will look, people will stare, people will think I'm a weirdo." So there's quite a lot about what you- what you think other the people will think. And how does that make you feel?
- **Client**: Um, just makes me feel like an idiot, makes me feel like I just shouldn't even bother trying to do it anymore. I should just go home and I just-- I think I just don't want to be in that situation. I just feel like everyone else is fine and they're normal and I'm just the freak, you can't, like do normal things and --
- **True / predicted**: neutral / **sustain** (p = 1.00)
- **Attribution on context**: 12%
- **Most influential words**: `situation.` (client, +0.131), `home` (client, +0.123), `anymore.` (client, -0.065), `fine` (client, +0.062), `don't` (client, +0.062), `want` (client, +0.057)
- ![case 6](figures/case_06.png)

**Reading**: Failure mode: emotional valence mistaken for resistance (unseen topic). The topic, anxiety management, is not in the training split. The client describes distress and avoidance ("I just shouldn't even bother trying", "I don't want to be in that situation"); the experts label it neutral because it describes feelings, not a stance on the target behaviour. The model maps negative affect to sustain with p = 1.00: exactly the confusion between sentiment and motivation that transfer from review sentiment invites.

## Case 7: correct, confident

- **Topic**: smoking cessation (high-quality MI)
- **Context**: Therapist: Sure.
- **Client**: What I'd like to do is maybe go down to five cigarettes, in other words, another three a day.
- **True / predicted**: change / **change** (p = 0.99)
- **Attribution on context**: 5%
- **Most influential words**: `I'd` (client, +0.130), `like` (client, +0.116), `down` (client, +0.105), `go` (client, +0.077), `do` (client, +0.073), `to` (client, +0.045)
- ![case 7](figures/case_07.png)

**Reading**: Aligned (same utterance as the selected model's case 7). Desire and plan words (`I'd`, `like`, `down`, `go`) carry the decision; the context ("Sure.") is ignored, which is correct.

## Case 8: correct, typical

- **Topic**: smoking cessation (high-quality MI)
- **Context**: Therapist: Okay. So, you-you wanna look good, you know, and she's proud of you I'm sure anyway and then this just would be an added benefit. Yeah.
- **Client**: Right right, yeah.
- **True / predicted**: change / **change** (p = 0.85)
- **Attribution on context**: 85%
- **Most influential words**: `proud` (context, +0.149), `look` (context, +0.084), `Right` (client, +0.080), `good,` (context, +0.071), `she's` (context, +0.060), `I'm` (context, -0.058)
- ![case 8](figures/case_08.png)

**Reading**: Context used well. "Right right, yeah" is change talk only because it agrees with a change-oriented reflection ("you wanna look good ... she's proud of you"). The model puts 85% of the attribution on `proud`, `look`, `good` in the therapist turn. This is the mechanism that motivated adding context.

## Case 9: error, confident

- **Topic**: more exercise / increasing activity (high-quality MI)
- **Context**: Therapist: Mm-hmm.
- **Client**: Like I don't wanna go back to the hospital, right? I really don't. Do I have to?
- **True / predicted**: change / **sustain** (p = 1.00)
- **Attribution on context**: 15%
- **Most influential words**: `hospital,` (client, +0.235), `have` (client, +0.104), `to?` (client, +0.103), `Mm-hmm.` (context, +0.101), `the` (client, +0.092), `Do` (client, +0.080)
- ![case 9](figures/case_09.png)

**Reading**: Failure mode: avoidance motivation read as resistance. "I don't wanna go back to the hospital ... Do I have to?" is a reason to change (avoid hospitalisation), but the negated desire and the question are read as resistance; `hospital` alone adds +0.24 towards sustain. Clinical impact: the model would flag a motivated client as resistant.

## Case 10: backchannel labelled sustain

- **Topic**: smoking cessation (high-quality MI)
- **Context**: Therapist: You were forced to-
- **Client**: Right.
- **True / predicted**: sustain / **neutral** (p = 0.98)
- **Attribution on context**: 77%
- **Most influential words**: `You` (context, +0.043), `Right.` (client, +0.038), `were` (context, +0.022), `Therapist:` (context, +0.018), `forced` (context, -0.018), `to-` (context, +0.016)
- ![case 10](figures/case_10.png)

**Reading**: Context attended but not understood. 77% of the attribution is on "You were forced to-", yet the magnitudes are tiny and the model predicts neutral. Inferring that agreeing to "forced" means sustain requires pragmatic reasoning the model does not have.

## Case 11: backchannel labelled change

- **Topic**: reducing alcohol consumption (high-quality MI)
- **Context**: Therapist: Okay. All right. Well, kind of keeping that in mind, it sounds like, um, you do have sort of a-a vague plan to make some adjustments in your drinking at some point-
- **Client**: Yes.
- **True / predicted**: change / **neutral** (p = 0.85)
- **Attribution on context**: 92%
- **Most influential words**: `a-a` (context, +0.283), `make` (context, -0.141), `Yes.` (client, -0.080), `adjustments` (context, -0.073), `some` (context, -0.073), `plan` (context, -0.072)
- ![case 11](figures/case_11.png)

**Reading**: Spurious feature in the context. The therapist's reflection contains the change cue (`plan`, `make`, `adjustments`), and those words do push towards change (negative attribution for the predicted neutral), but the disfluency `a-a` (+0.28) outweighs them. The explanation exposes that a transcription artefact drove the error.

## Case 12: backchannel labelled neutral

- **Topic**: taking medicine / following medical procedure (high-quality MI)
- **Context**: Therapist: Okay. I see you've had a bit of experience with, uh, coming to prevention services.
- **Client**: Mm-hmm.
- **True / predicted**: neutral / **neutral** (p = 0.99)
- **Attribution on context**: 74%
- **Most influential words**: `Mm-hmm.` (client, +0.033), `you've` (context, +0.014), `bit` (context, +0.014), `had` (context, +0.013), `Okay.` (context, +0.012), `Therapist:` (context, +0.011)
- ![case 12](figures/case_12.png)

**Reading**: Backchannel after an information statement; neutral is correct, and the attribution is spread thinly over the therapist turn.
