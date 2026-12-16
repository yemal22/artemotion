# ArtEmotion-28 · SemEval 2027 Task 12

I started with the differences in positive votes across languages. The harder question was whether I could predict those differences for a new painting. ST1 gives me a caption, ST2 gives me votes from other groups, and ST3 leaves me with just the painting and the target language.

[Task and data](https://github.com/artemotion-28/artemotion-28) · [Development checks](checks/development.ipynb)

| Paper | Experiments | Retained Development result |
| --- | --- | --- |
| §3.1 / Table 2 | [ST1 · captions and visual fusion](artemotion-st1/) | 0.6319 text and 0.6369 multimodal macro-F1 |
| §3.2 / Table 3 | [ST2 · revealed votes](artemotion-st2/) | 0.6860 bits, 34/265 reversals |
| §3.3 / Table 4 | [ST3 · image only](artemotion-st3/) | 0.4979 contrast, 0.7317 bits, 184/1,116 reversals |

## What I kept

**ST1.** [The Kaggle draft](artemotion-st1/01_caption_runs.ipynb) grew from MiniLM into several training runs, including translation, XLM-R, XLM-V, language specialists and Qwen. [Supervised XLM-R](artemotion-st1/02_xlmr.ipynb) and [region fusion](artemotion-st1/03_grounded_regions.ipynb) are separate runs. I also tried moving an [ST3-style visual head](artemotion-st1/transfer/) into a smaller text model. It gained 0.0032 in training folds and lost 0.0006 on the matched dev subset. The final stacker and its out-of-fold scores are still missing. The 4B and 8B attempts are separate from the 2B comparison in Table 2.

**ST2.** I used an [early source model](artemotion-st2/01_source_votes.ipynb), a [joint panel](artemotion-st2/02_joint_panel.ipynb), [SigLIP2 on Colab](artemotion-st2/03_siglip_colab.ipynb) and [larger encoders](artemotion-st2/04_backbones.ipynb). The reference changed between runs. [Qwen transfer](artemotion-st2/06_qwen_transfer.ipynb) and [retrieval](artemotion-st2/retrieval/) are alternatives. The retained shift improved loss by 0.000848 bits without changing the ordering. The calibration experiments in this folder do not yet reproduce the complete retained fit from scratch.

**ST3.** [Yorùbá](artemotion-st3/ST3_Yoruba.ipynb) was my early diagnostic. I moved to [multilingual comparisons](artemotion-st3/02_clip_fusion.ipynb), [architecture searches](artemotion-st3/search/) and [regional attention](artemotion-st3/ST3_Regional_Attention.ipynb). The retained configuration is flat16. I compared it with top2_16 and top2_64. [Single-image inference](artemotion-st3/ST3_Inference.ipynb) uses fitted archives. [Older Drive records](artemotion-st3/records/) include intermediate runs with different selection criteria.

## Scope

These are working notebooks from Kaggle, a saved Colab experiment, earlier GitHub work and local CPU runs. I grouped them by question. Numbering is for navigation. Some notebooks overwrite scripts or resume from caches, so a fresh run of every cell in sequence may differ from the recorded session. I kept the errors and outcomes in short notes where available. The training outputs, embedded prediction arrays, private links, annotations, images and model weights stay outside this repository.

The [score checks](checks/development.ipynb) use Python, pandas, NumPy, SciPy and scikit-learn. ARTEMOTION_DATA points to the official repository and ARTEMOTION_RUNS to the local ZIP files named in the notebook. The saved check outputs come from those archives. The full pairing for the ST1 image test remains unresolved. The 0.0476 value assumes the paper's counts. Only 7,946 pairs could be checked independently.

The GPU notebooks have separate runtime requirements. ST2 uses local reference files including reference.npz, artist_reference.npz, current_st2.npy, st2_best_now.npy, st2_dev_inputs.csv and ST2_SigLIP2_Donnees_Reference.zip. The archived Qwen evaluation also imports st2_artemis_metric, st2_fuse_levels, st2_local_covariance and st2_pair_likelihood, which are missing here. Scores are from Development. External supervision needs a fresh painting exclusion check before Evaluation.

## Colab records

The [XLM-V launcher](artemotion-st1/06_xlm_v_colab.ipynb) records held-out F1 at epochs 3 and 4. Its uploaded trainer is absent. The [ST3 grid notebook](artemotion-st3/07_grid_colab.ipynb) includes the original routing comparison at the end. The printed losses for top-two routing on the 4×4 and 8×8 grids were 0.732685 and 0.733574 bits. These are saved log values. The two routing prediction files have not been separately rescored.
