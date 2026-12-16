# ArtEmotion-28 ST3: What would move the score substantially?
Yemalin Morel KPAVODE · AIMS South Africa · Development audit · 7 December 2026

## Result

All development comparisons use the same 849 official painting–language pairs, including 59 Yoruba pairs. Only the official training annotations were used. New image descriptors were extracted from all 1,658 paintings without reading development labels. Models and blend weights were screened on three painting-disjoint training folds before official development scoring. The training-fold screening estimates are not independent.

Each row is the within-family choice by training-fold contrast minus 0.75 × Yoruba loss. Additional contrast- and loss-ranked candidates were evaluated separately; none is an independent test.

| Family | Train OOF contrast ↑ | Train OOF Yoruba bits ↓ | Official dev contrast ↑ | Official dev Yoruba bits ↓ | Dev macro bits ↓ |
|---|---:|---:|---:|---:|---:|
| Current published model | 0.4472 | 0.8551 | 0.4700 | 0.8485 | 0.7430 |
| Color and composition | 0.4471 | 0.8565 | 0.4653 | 0.8484 | 0.7444 |
| DINOv2 with registers | 0.4469 | 0.8549 | 0.4679 | 0.8475 | 0.7428 |
| Direct contrast head, legacy features | 0.4471 | 0.8547 | 0.4642 | 0.8546 | 0.7436 |
| Direct contrast head, DINOv2 features | 0.4463 | 0.8548 | 0.4673 | 0.8532 | 0.7433 |
| Two- versus eight-emotion heads, DINOv2 features | 0.4529 | 0.8542 | 0.4680 | 0.8541 | 0.7414 |
| DINOv2 and SigLIP 2 | 0.4472 | 0.8525 | 0.4714 | 0.8528 | 0.7427 |
| Direct contrast head, two new encoders | 0.4471 | 0.8547 | 0.4674 | 0.8538 | 0.7431 |
| 54 image-only concept probes | 0.4503 | 0.8528 | 0.4693 | 0.8516 | 0.7406 |
| Two- versus eight-emotion heads, both new encoders | 0.4537 | 0.8509 | 0.4705 | 0.8512 | 0.7416 |
| Learned probability blend | 0.4536 | 0.8530 | 0.4742 | 0.8494 | 0.7402 |
| 112 px DINOv2 last-block LoRA and control | 0.4449 | 0.8648 | 0.4776 | 0.8578 | 0.7430 |

No screened visual candidate improved both target metrics on official development. The current notebook and prediction CSV remain the reproducible release.

The low-resolution pilot has a matched frozen control. Both predict distributions over the eight official emotion classes with vote-count weighting. The adapted model places rank-8 updates on the query and value projections inside the final DINOv2 block (12,288 encoder parameters). The other visual layers are frozen. Both candidates use the same blend-selection procedure on training folds.

| 112 px control | Development contrast ↑ | Development Yoruba loss ↓ |
|---|---:|---:|
| Frozen visual block | 0.4776 | 0.8578 |
| Rank-8 last-block LoRA | 0.4810 | 0.8575 |

Highest screened development contrast: 0.4810 (112 px DINOv2 last-block LoRA and control; Yoruba 0.8575). Lowest screened development Yoruba loss: 0.8473 (Color and composition; contrast 0.4675).

## Where the headroom is

- The largest 15 of the 59 Yoruba errors account for 66.1% of the excess log loss above the empirical observed-vote floor. The 14 observed-unanimous pairs account for a disproportionate share; unanimity is not an inference input.
- In a descriptive median split, mean contrast is 0.3835 for paintings with lower observed cross-language variation and 0.5565 for those with higher variation. These groups are defined using development outcomes for diagnosis only, not model selection or inference.
- The 0.6765-bit empirical floor is specific to this development sample. A zero loss target is not meaningful on mixed votes.

## Next high-upside controlled experiment

1. **Adapt the visual encoder, not just its final predictor.** Start from a generic SigLIP 2 or DINO checkpoint. Move beyond the 112 px pilot: compare 224 px frozen features with low-rank adaptation of two to four late visual blocks, using vote-weighted eight-emotion targets and a separate Yoruba calibration check. Select all training choices on painting-disjoint folds.
2. **Pretrain on art affect for the Evaluation phase.** After the January 10 official test file appears, exclude every listed painting from ArtEmis and original ArtELingo before any supervised use. Match stable artwork IDs and verify image duplicates, quarantine uncertain matches, and keep a clean manifest. Restart from the generic checkpoint rather than an affect model with unknown provenance. Train the art-affect stage, then adapt to official train and validation as permitted for Evaluation. No external or validation labels were used in this Development report.
3. **Separate the two jobs.** Preserve an absolute probability head for log loss and share language-specific contrast features. Compare the two target metrics and macro loss, with paired painting resampling. Do not promote a variant solely because it improves one noisy development estimate.

A useful stretch target for a larger gain would be roughly **0.52 contrast and 0.82 Yoruba bits** on a fresh evaluation, not a forecast.

## Sources

- [ArtEmotion-28 organizer clarification, 7 December 2026](https://github.com/artemotion-28/artemotion-28/issues/2#issuecomment-7488277210).
- [DINOv2 with registers](https://arxiv.org/abs/2309.16588) and [checkpoint](https://huggingface.co/facebook/dinov2-with-registers-small).
- [SigLIP 2](https://arxiv.org/abs/2502.14786) and [checkpoint](https://huggingface.co/google/siglip2-base-patch16-224).
- [ArtEmis: Affective Language for Visual Art](https://openaccess.thecvf.com/content/CVPR2021/html/Achlioptas_ArtEmis_Affective_Language_for_Visual_Art_CVPR_2021_paper.html).

## Evaluation exclusion checklist

The exclusion helper was dry-run on the current official development input as a fixture. It identified a matching ID, a renamed and recompressed copy, a different image, and an unavailable file. It wrote no training CSV in dry-run mode. Use the actual January Evaluation inputs before any external training. A near-duplicate hash is a screening aid, not proof that differently cropped or partial images are unrelated; resolve these uncertain matches conservatively.

## Post-hoc diagnostic

Retrospective check: use LoRA blend for non-Yoruba pairs but keep the current Yoruba probabilities. Development contrast 0.4774, Yoruba log loss 0.8485, and training-fold contrast 0.4393 (current 0.4472). The paired development interval on the contrast difference was [-0.0111, +0.0273]. This was not used to choose the released model.

## 224 px follow-up

The pure DINOv2 GPU notebook uses full 224 px patches. CPU variants concatenate a second frozen representation; compact variants pool patch tokens only after the 224 px frozen prefix. For each encoder and patch setting, the rank-0 control is matched to the rank-8 visual fine-tuning arm. Comparisons across hardware regimes are not controlled ablations.

| Stand-alone estimator | Training-fold contrast ↑ | Training-fold Yoruba bits ↓ | Official dev contrast ↑ | Official dev Yoruba bits ↓ |
|---|---:|---:|---:|---:|
| full224 DINOv2 / rank 0 | 0.4308 | 0.8732 | 0.4326 | 0.8744 |
| full224 DINOv2 / rank 8 | 0.4335 | 0.8738 | 0.4287 | 0.8816 |
| compact224 DINOv2 / rank 0 | 0.4299 | 0.8726 | 0.4368 | 0.8927 |
| compact224 DINOv2 / rank 8 | 0.4309 | 0.8757 | 0.4247 | 0.8916 |
| compact224 SigLIP 2 / rank 0 | 0.4312 | 0.8719 | 0.4185 | 0.8859 |
| compact224 SigLIP 2 / rank 8 | 0.4332 | 0.8705 | 0.4337 | 0.8849 |

Each estimator is fitted on official training annotations only with three painting-disjoint folds and a count-weighted eight-emotion objective.

Selected by the same training-fold utility as before: **compact224 siglip2 r8**. The blend uses challenger weight 0.20 outside Yoruba and 0.40 in Yoruba. Official development: contrast **0.4639**, Yoruba log loss **0.8560**. The current released reference is 0.4700 / 0.8485.

Nested model-family selection was not repeated inside each training fold; development results remain descriptive.

Kaggle version 1 was canceled and produced no GPU results. The table reports the completed CPU trials only. The released model and CSV are unchanged.

## Generated image descriptions

Florence-2 base-ft and Qwen3-VL 2B produced descriptions from the painting pixels alone. No human captions, painting titles, or target-language identities were passed to either model. A separate sentiment model learned from official training votes. The text channel uses frozen MiniLM sentence embeddings, plus optional word and character TF–IDF/SVD fitted inside the training fold.

| Generator | Configuration | Training-fold contrast ↑ | Training-fold Yoruba bits ↓ | Dev contrast ↑ | Dev Yoruba bits ↓ |
|---|---|---:|---:|---:|---:|
| — | Current released model | 0.4472 | 0.8551 | 0.4700 | 0.8485 |
| Florence-2 base-ft | caption configuration | 0.4511 | 0.8512 | 0.4611 | 0.8536 |
| Florence-2 base-ft | matched image-only control | 0.4476 | 0.8552 | 0.4705 | 0.8484 |
| Qwen3-VL 2B | caption configuration | 0.4515 | 0.8508 | 0.4686 | 0.8448 |
| Qwen3-VL 2B | matched image-only control | 0.4476 | 0.8552 | 0.4705 | 0.8484 |

Only the variant chosen by the training-fold objective is shown for each caption/control lane. All official development comparisons use the same 849 painting–language pairs, including 59 Yoruba pairs. There is no independent competition test score here.

Sources: [Florence-2 checkpoint](https://huggingface.co/florence-community/Florence-2-base-ft), [Qwen3-VL checkpoint](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), [MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

The Qwen blend applied only to Yoruba reached 0.4716 contrast and 0.8448 Yoruba bits. Its paired intervals against the incumbent include zero for both metrics. The released predictions are unchanged.

## Supervised domain adaptation with train-only explanations

This is an adaptation of a task adapter, **not** continued language-model pretraining. SigLIP 2 encoded up to three official training explanations per painting and language in English and Yorùbá (8,213 explanations, 2,754 aggregated targets). An auxiliary head learned their visual–semantic alignment while the primary head learned official vote distributions. The explanations were unavailable at inference. Every holdout split remained painting-disjoint. The shuffled condition uses only training-fold explanations with shuffled painting correspondence and the same minibatch order.

| Adaptation | Train OOF contrast ↑ | Train OOF Yoruba bits ↓ | Dev contrast ↑ | Dev Yoruba bits ↓ |
|---|---:|---:|---:|---:|
| Released model | 0.4472 | 0.8551 | 0.4700 | 0.8485 |
| control | 0.4528 | 0.8512 | 0.4693 | 0.8458 |
| contrastive | 0.4536 | 0.8509 | 0.4603 | 0.8498 |
| cosine | 0.4535 | 0.8511 | 0.4639 | 0.8471 |
| yoruba-only | 0.4523 | 0.8502 | 0.4651 | 0.8483 |
| shuffled | 0.4525 | 0.8499 | 0.4621 | 0.8441 |

Per-row mixing weights were selected by the same training-fold contrast/Yorùbá objective. These modest validation differences are not an independent test result. The main notebook and predictions remain unchanged.

The separate supervised Qwen3-VL-4B QLoRA pilot compares the same 4-bit model before and after fitting the actual positive-vote fraction. It uses a fixed painting-disjoint training holdout and the 59 official development Yorùbá pairs. The run completed on an NVIDIA T4. Yorùbá log loss fell from 2.383694 to 0.920689 bits on the 391-painting training holdout and from 2.419117 to 0.933829 bits on official development. Replacing the 59 Yorùbá predictions of the main ensemble with the adapted model lowered development contrast from 0.469973 to 0.438772, so this pilot was not promoted.

Method references: [Gururangan et al., DAPT and TAPT](https://aclanthology.org/2020.acl-main.740/), [ArtEmis](https://arxiv.org/abs/2101.07396), [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://papers.nips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract-Conference.html).


## Explicit within-painting objective: incumbent-head ablation

The jointly trained binomial head in the released ensemble was refit with two additional objectives: squared error on within-painting language probability differences, and a variance-stabilized within-painting Pearson reward. Visual representations, language covariance regularization, the other half of the ensemble, and the three painting-disjoint folds were unchanged. The zero-penalty control matched the archived training-fold head to a maximum probability difference below 2 × 10⁻⁹.

Each objective was screened at three positive weights and three interpolation levels with the incumbent, giving 18 training-fold comparisons. Promotion required higher out-of-fold contrast, no worse out-of-fold Yorùbá loss, macro loss no more than 0.0005 bits worse, and a contrast gain on at least two folds. No candidate qualified. The single training-fold contrast leader was nevertheless scored as a diagnostic, without selecting on official development.

| System | Training-fold contrast ↑ | Training-fold Yorùbá bits ↓ | Official dev contrast ↑ | Official dev Yorùbá bits ↓ |
|---|---:|---:|---:|---:|
| Released ensemble | 0.447208 | 0.855060 | 0.469973 | 0.848470 |
| Pearson diagnostic | 0.447346 | 0.855221 | 0.470662 | 0.848580 |

The paired painting-bootstrap 95% intervals on diagnostic minus released development scores were [−0.001294, 0.002909] for contrast and [−0.001017, 0.001260] bits for Yorùbá. These development differences do not establish an improvement. The released notebook and its predictions were not modified.

## Overnight comparison (8 December 2026)

Three frozen visual encoders were evaluated: CLIP-L/14 at 224 px, DINOv2-B with registers, and SigLIP2-SO400M at 384 px. Global image representations and pooled spatial features were extracted for all 1,658 paintings. Multilingual retrieval, joint regression, neural mixtures, tree models, and auxiliary art-style/genre supervision were evaluated. The final screen included 78 fitted candidates and 2,680 blends. Fitting and blend selection used only official training annotations, with three painting-disjoint folds. Those folds were used for selection and do not constitute independent confirmation. The official development audit contained 849 ordered painting–language pairs, including 59 Yorùbá pairs.

| System | Development contrast ↑ | Macro log loss ↓ (bits) | Yorùbá log loss ↓ (bits) |
|---|---:|---:|---:|
| Current notebook | 0.469973 | 0.743022 | 0.848470 |
| Final training-selected ensemble (spatial CLIP-L/14 + SigLIP2-SO400M) | 0.478665 | 0.738868 | 0.849364 |
| Earlier training-selected spatial CLIP-L/14 blend, before adding SigLIP2-SO400M to the screen | 0.480273 | 0.739255 | 0.847285 |

The final ensemble's contrast change was +0.008692 (paired 95% painting-bootstrap interval: −0.010882 to +0.028662); the Yorùbá loss change was +0.000893 bits (−0.014319 to +0.016770). The earlier CLIP-L/14 blend improved all three point estimates, but its contrast and Yorùbá intervals also included zero (−0.003076 to +0.023816 and −0.012587 to +0.010390, respectively). These development comparisons do not support a decisive improvement or a change to the final notebook. No test or leaderboard result was measured.

The candidate CSV was checked against the official ordered development keys during the run (SHA-256: `c80f03b0a4a7eb18be6ed192d78a217666678aad4bfb5965eb1fd5448590a8d2`). After the overnight environment restarted, the experimental scripts and prediction files were no longer available in the workspace. The figures above come from the verified run record.
