# Leak-free cover/stego experiment

A self-contained redo of the detection experiment. No file outside
`experiments/` is changed; the app and the old training scripts work as before.

## Design

| | |
|---|---|
| Covers | 77 images in `dataset/Balanced_Dataset/Clean_Images`, converted to 8-bit grayscale, cut into 470 non-overlapping 256×256 tiles |
| Embedding | LSB replacement and HUGO (`conseal` simulator), both at 0.1, 0.2, 0.4 bpp on the same tiles |
| Features | SPAM-686 (second order, T=3), and the repository's existing 364-D extractor |
| Classifiers | shrinkage LDA, random forest |
| Protocol | 5×5-fold cross-validation grouped by source image, so tiles and cover/stego pairs never cross folds |
| Metrics | AUC and P_E = (P_FA + P_MD)/2 at threshold 0.5; 95% bootstrap interval over source images |
| Controls | positive: LSB at 1.0 bpp; negative: cover/stego swapped in half of the pairs |

## Run

```bash
pip install -r experiments/requirements.txt
python -m pytest experiments/tests
python experiments/run.py   # writes experiments/results/results.csv
```

## Results

AUC, best of the two classifiers per feature set (chosen after seeing the
results, so slightly optimistic). Every row is in `results/results.csv`.

| Embedding | bpp | Pixels changed | SPAM-686 | Repo 364-D |
|---|---|---|---|---|
| LSB | 0.1 | 5.0% | 0.57 | 0.58 |
| LSB | 0.2 | 10.0% | 0.59 | 0.68 |
| LSB | 0.4 | 20.0% | 0.65 | 0.81 |
| HUGO | 0.1 | 1.5% | 0.50 | 0.51 |
| HUGO | 0.2 | 3.4% | 0.51 | 0.52 |
| HUGO | 0.4 | 7.8% | 0.51 | 0.53 |
| Positive control (LSB) | 1.0 | 50% | 0.88 | 0.99 |
| Negative control | 0.4 | – | 0.50 | 0.50 |

## What this supports

- **HUGO is essentially not detected here** (AUC 0.50–0.53). Do not claim
  HUGO detection on the basis of this project.
- **LSB replacement is only partly detected**, and mainly at 0.4 bpp
  (best AUC 0.81, P_E 0.28).
- The controls behave as expected, so the pipeline finds a strong signal and
  does not invent one.
- The existing 364-D features do better than SPAM-686 on LSB. This experiment
  does not show which of its feature groups is responsible.

## Limitations

- 470 tiles from only 77 source images of very mixed content. Tiling adds
  samples, not variety. The weak HUGO result may partly be due to this small
  set; it was not tested on a larger one.
- Sources with more tiles weigh more (a 1024×1024 image gives 16 tiles).
- Color sources were converted to grayscale, which is itself a processing step.
- Images are grouped by file name; related pictures under different names
  could still fall in different folds.
- Classifier settings were not tuned. P_E uses a fixed 0.5 threshold.
- The bootstrap interval covers the choice of source images, not retraining
  variability.
- The Streamlit app does not use this code or these results. It still has its
  own embedding methods and model.

## LSB: detectors built for the job

The classifiers above learn from general-purpose features. Weighted Stego (WS)
and Sample Pairs measure the asymmetry that LSB replacement itself leaves, need
no training, and do far better. An image is called stego when the estimated
payload exceeds 0.05 bpp (`python experiments/run_lsb.py`).

WS on the 77 full images:

| bpp | AUC | Stego detected | Clean wrongly flagged |
|---|---|---|---|
| 0.05 | 0.83 | 45% | 9% |
| 0.1 | 0.89 | 88% | 9% |
| 0.2 | 0.94 | 96% | 9% |
| 0.4 | 0.97 | 97% | 9% |
| 1.0 | 1.00 | 100% | 9% |

It is not perfect: a few clean, heavily textured images look like they carry a
payload. These results apply to LSB replacement only, not to HUGO or other
+-1 embedding.

## HUGO: also tried with SRM

SRM features (34,671-D, `sealwatch` 2026.6) with its FLD ensemble (50 base
learners, subspace 600), same tiles and source-grouped 5-fold split, one run:
AUC 0.54 at 0.4 bpp and 0.60 at 1.0 bpp. So the stronger standard method does
not detect HUGO on this data either. The likely reason is the small, very mixed
training set; that has not been tested on a larger one.
