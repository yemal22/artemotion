# ArtEmotion-28 ST3: advanced research benchmark

The primary models were selected on grouped training-fold predictions. Development labels were used only for scoring and explicitly labelled exploratory rankings.
Development is a diagnostic. This is not a public leaderboard submission.
Generic pretrained vision encoders other than the official reference are research candidates pending competition-rules confirmation.

Candidates scored: 200. Yoruba uses 59 unchanged development pairs.
Rows explicitly labelled exploratory are selected on development and are not independent estimates.

| Selection rule | Model | Dev contrast ↑ | Dev Yoruba log loss ↓ | External encoder? |
|---|---|---:|---:|---|
| reference | clip_logistic_1.0_0.3 | 0.4482 | 0.8519 | No |
| contrast | balanced_top6 | 0.4665 | 0.8685 | Yes |
| yoruba | balanced_top6_yoruba_cal | 0.4628 | 0.8684 | Yes |
| balanced | yoruba_top6 | 0.4628 | 0.8718 | Yes |
| reference_encoder_only | clip_hybrid_yoruba_1.0 | 0.4585 | 0.8544 | No |
| exploratory_dev_contrast | siglip_mlp_0.0_early | 0.4700 | 0.8871 | Yes |
| exploratory_dev_yoruba | aux_yoruba_clip_logistic_1.0_0.3_clip_emotion_0.15_0.5 | 0.4444 | 0.8463 | No |
| exploratory_dev_joint | aux_yoruba_balanced_top6_clip_emotion_0.15_0.5 | 0.4655 | 0.8515 | Yes |

## Important limits

- Best observed dev contrast: **0.4700** (siglip_mlp_0.0_early); lowest observed Yoruba dev loss: **0.8463** (aux_yoruba_clip_logistic_1.0_0.3_clip_emotion_0.15_0.5). These are exploratory maxima/minima, not selection rules.
- Even with advance knowledge of every observed voting proportion, Yoruba development loss is **0.6765 bits** under the official clipping. This empirical oracle is a bound, not a usable predictor or a test-set estimate.
- Uniformly higher odds do not necessarily improve the contrast: it compares languages for each painting. More compute cannot resolve the variability of individual votes.
- The balanced rule maximizes the OOF contrast gain plus 0.75 times the OOF Yoruba loss reduction, both relative to the reference.
- Some ensembles are calibrated against OOF training predictions. Their OOF fit scores are not an independent assessment of ensemble selection. Development is the separate diagnostic.

## Paired development uncertainty

Nominal 95% paired painting-bootstrap intervals versus the reference, estimated from 10,000 resamples. They describe sensitivity to this development sample, not performance guarantees or corrections for comparing many models. For Yoruba, each of the 59 filtered pairs corresponds to one painting.

| Model rule | Metric | Dev difference | 95% interval |
|---|---|---:|---:|
| balanced | contrast | +0.0146 | [-0.0096, +0.0393] |
| balanced | Yoruba log loss | +0.0199 | [-0.0011, +0.0417] |
| contrast | contrast | +0.0184 | [-0.0049, +0.0441] |
| contrast | Yoruba log loss | +0.0166 | [-0.0039, +0.0375] |
| exploratory_dev_contrast | contrast | +0.0218 | [-0.0147, +0.0598] |
| exploratory_dev_contrast | Yoruba log loss | +0.0352 | [+0.0007, +0.0723] |
| exploratory_dev_joint | contrast | +0.0174 | [-0.0104, +0.0469] |
| exploratory_dev_joint | Yoruba log loss | -0.0004 | [-0.0194, +0.0173] |
| exploratory_dev_yoruba | contrast | -0.0037 | [-0.0114, +0.0041] |
| exploratory_dev_yoruba | Yoruba log loss | -0.0057 | [-0.0199, +0.0068] |
| reference_encoder_only | contrast | +0.0103 | [-0.0049, +0.0260] |
| reference_encoder_only | Yoruba log loss | +0.0025 | [-0.0132, +0.0177] |
| yoruba | contrast | +0.0146 | [-0.0108, +0.0417] |
| yoruba | Yoruba log loss | +0.0165 | [-0.0057, +0.0389] |

## What to take forward

The most promising two-metric experiment uses a six-model probability ensemble for all languages, then averages its Yoruba probability 50:50 with a CLIP head trained to distinguish the eight original emotions. That head estimates positive sentiment by summing the four positive emotion probabilities. This combination beats the reference on both development point estimates, but the Yoruba difference is small and neither difference is established by the paired intervals. It was selected after looking at development outcomes, so compare this fixed method with the reference on fresh paintings before claiming a gain. The stronger result from training-fold-only selection was a contrast gain with worse Yoruba loss.

Four feature banks were actually evaluated: the official CLIP ViT-B/32, DINOv2-small, SigLIP-base, and a 112-pixel CLIP ViT-L/14 variant. Full-resolution CLIP-L extraction was not completed and is not part of these results. All methods used the official training split only for fitting and no additional human annotations.

`ST3_exploratory_dev_joint_predictions.zip` is the two-metric research candidate. `ST3_contrast_predictions.zip` is the higher-contrast candidate selected on training folds only. Keep the reference model as the explainable control. All archives are for development, not the January test phase.
