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

**Reading**: _to be written by the team._

## Case 2: correct, typical

- **Topic**: reducing alcohol consumption (high-quality MI)
- **Context**: (none)
- **Client**: -so, I can't really say that I like that feeling or not, but, it's just like-- I mean, you're just in a good mood.
- **True / predicted**: sustain / **sustain** (p = 0.93)
- **Attribution on context**: 0%
- **Most influential words**: `just` (client, +0.148), `like--` (client, +0.097), `that` (client, +0.082), `you're` (client, +0.078), `in` (client, +0.061), `can't` (client, +0.055)
- ![case 2](figures/case_02.png)

**Reading**: _to be written by the team._

## Case 3: error, confident

- **Topic**: more exercise / increasing activity (high-quality MI)
- **Context**: (none)
- **Client**: I'll really fall and hurt myself, and this way, if I don't move around so much, there's less chance that I will.
- **True / predicted**: sustain / **change** (p = 0.99)
- **Attribution on context**: 0%
- **Most influential words**: `I'll` (client, +0.195), `will.` (client, +0.158), `fall` (client, +0.157), `really` (client, +0.055), `there's` (client, +0.052), `if` (client, +0.041)
- ![case 3](figures/case_03.png)

**Reading**: _to be written by the team._

## Case 4: correct, confident

- **Topic**: taking medicine / following medical procedure (high-quality MI)
- **Context**: (none)
- **Client**: Um, I don't know. I don't, um, have that many people-
- **True / predicted**: neutral / **neutral** (p = 0.99)
- **Attribution on context**: 0%
- **Most influential words**: `people-` (client, +0.051), `know.` (client, +0.045), `many` (client, +0.032), `um,` (client, -0.032), `don't` (client, +0.029), `I` (client, +0.018)
- ![case 4](figures/case_04.png)

**Reading**: _to be written by the team._

## Case 5: correct, typical

- **Topic**: completion of community service (high-quality MI)
- **Context**: (none)
- **Client**: Okay.
- **True / predicted**: neutral / **neutral** (p = 0.81)
- **Attribution on context**: 0%
- **Most influential words**: `Okay.` (client, +0.047)
- ![case 5](figures/case_05.png)

**Reading**: _to be written by the team._

## Case 6: error, confident

- **Topic**: smoking cessation (high-quality MI)
- **Context**: (none)
- **Client**: Not gonna worked for me.
- **True / predicted**: neutral / **sustain** (p = 1.00)
- **Attribution on context**: 0%
- **Most influential words**: `Not` (client, +0.639), `gonna` (client, +0.247), `worked` (client, +0.129), `for` (client, +0.076), `me.` (client, -0.002)
- ![case 6](figures/case_06.png)

**Reading**: _to be written by the team._

## Case 7: correct, confident

- **Topic**: smoking cessation (high-quality MI)
- **Context**: (none)
- **Client**: What I'd like to do is maybe go down to five cigarettes, in other words, another three a day.
- **True / predicted**: change / **change** (p = 1.00)
- **Attribution on context**: 0%
- **Most influential words**: `do` (client, +0.215), `I'd` (client, +0.186), `to` (client, +0.085), `day.` (client, +0.072), `like` (client, +0.068), `go` (client, +0.064)
- ![case 7](figures/case_07.png)

**Reading**: _to be written by the team._

## Case 8: correct, typical

- **Topic**: managing life (high-quality MI)
- **Context**: (none)
- **Client**: I just want something that is- is gonna be steady and where I can be, you know, even if my kids are in childcare during the day, that I can be home every night and spending time with them and, um, know you really like to get something where, um, I'm just making good money and- and I don't have to worry all the time about money.
- **True / predicted**: change / **change** (p = 0.88)
- **Attribution on context**: 0%
- **Most influential words**: `I` (client, +0.090), `know,` (client, +0.064), `want` (client, +0.061), `and-` (client, -0.050), `can` (client, +0.047), `something` (client, -0.045)
- ![case 8](figures/case_08.png)

**Reading**: _to be written by the team._

## Case 9: error, confident

- **Topic**: managing life (high-quality MI)
- **Context**: (none)
- **Client**: And then, um, I mean-- I guess getting into some type of- some type of a training program that's, you know, short-
- **True / predicted**: change / **neutral** (p = 0.97)
- **Attribution on context**: 0%
- **Most influential words**: `mean--` (client, -0.101), `training` (client, +0.090), `short-` (client, +0.075), `then,` (client, +0.066), `type` (client, -0.058), `into` (client, +0.052)
- ![case 9](figures/case_09.png)

**Reading**: _to be written by the team._

## Case 10: backchannel labelled sustain

- **Topic**: smoking cessation (high-quality MI)
- **Context**: (none)
- **Client**: Right.
- **True / predicted**: sustain / **neutral** (p = 0.94)
- **Attribution on context**: 0%
- **Most influential words**: `Right.` (client, +0.177)
- ![case 10](figures/case_10.png)

**Reading**: _to be written by the team._

## Case 11: backchannel labelled change

- **Topic**: reducing alcohol consumption (high-quality MI)
- **Context**: (none)
- **Client**: Yes.
- **True / predicted**: change / **neutral** (p = 0.68)
- **Attribution on context**: 0%
- **Most influential words**: `Yes.` (client, -0.082)
- ![case 11](figures/case_11.png)

**Reading**: _to be written by the team._

## Case 12: backchannel labelled neutral

- **Topic**: taking medicine / following medical procedure (high-quality MI)
- **Context**: (none)
- **Client**: Mm-hmm.
- **True / predicted**: neutral / **neutral** (p = 0.85)
- **Attribution on context**: 0%
- **Most influential words**: `Mm-hmm.` (client, -0.036)
- ![case 12](figures/case_12.png)

**Reading**: _to be written by the team._
