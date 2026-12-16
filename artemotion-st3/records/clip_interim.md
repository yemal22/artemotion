# ArtEmotion-28 ST3: advanced research benchmark

Selection used grouped out-of-fold predictions within training, never development labels.
Development is a diagnostic. This is not a public leaderboard submission.
Generic pretrained vision encoders other than the official reference are research candidates pending competition-rules confirmation.

Candidates scored: 33. Yoruba uses 59 unchanged development pairs.

| Selection rule | Model | Dev contrast ↑ | Dev Yoruba log loss ↓ |
|---|---|---:|---:|
| reference | clip_logistic_1.0_0.3 | 0.4482 | 0.8519 |
| contrast | yoruba_top3_yoruba_cal | 0.4603 | 0.8544 |
| yoruba | yoruba_top3_yoruba_cal | 0.4603 | 0.8544 |
| balanced | yoruba_top3_yoruba_cal | 0.4603 | 0.8544 |
| reference_encoder_only | yoruba_top3_yoruba_cal | 0.4603 | 0.8544 |

## Important limits

- Best observed dev contrast: **0.4603** (yoruba_top3_yoruba_cal); lowest observed Yoruba dev loss: **0.8519** (clip_logistic_1.0_0.3). These are exploratory maxima/minima, not selection rules.
- Even with advance knowledge of every observed voting proportion, Yoruba development loss is **0.6765 bits** under the official clipping. This empirical oracle is a bound, not a usable predictor or a test-set estimate.
- Uniformly higher odds do not necessarily improve the contrast: it compares languages for each painting. More compute cannot resolve the variability of individual votes.
- The balanced rule maximizes the OOF contrast gain plus 0.75 times the OOF Yoruba loss reduction, both relative to the reference.
- Some ensembles are calibrated against OOF training predictions. Their OOF fit scores are not an independent assessment of ensemble selection. Development is the separate diagnostic.
