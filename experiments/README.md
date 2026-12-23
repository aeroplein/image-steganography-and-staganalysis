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

## Sequential LSB (how the app embeds)

When the message is written pixel after pixel from the top left, a WS variant
that searches for the message length does much better on short messages
(AUC, 77 full images):

| Pixels used | Sequential WS | Plain WS |
|---|---|---|
| 100 | 0.57 | 0.50 |
| 500 | 0.69 | 0.51 |
| 1,000 | 0.76 | 0.54 |
| 4,000 | 0.88 | 0.65 |
| 16,000 | 0.94 | 0.82 |
| 64,000 | 0.95 | 0.93 |

It assumes the embedding order is known. Some textured clean images get large
length estimates, which is what keeps it below 1.0.

## How the detectors work

### The trace LSB replacement leaves

Replacing the lowest bit can turn 154 into 155 but never into 153, and 155 into
154 but never into 156. Even values only go up, odd values only go down. A
natural image has no reason to behave like this.

### Weighted Stego (WS)

1. **Predict the cover.** Guess each pixel from its 8 neighbours.
2. **Take the difference** between the pixel `s` and the guess `p`.
3. **Check its direction** against `s - s'`, where `s'` is `s` with the lowest
   bit flipped. In a clean image `(s - s') * (s - p)` averages to zero. Every
   replaced pixel pushes it upward.
4. **Weight** by `1 / (5 + local variance)`: predictions are reliable in smooth
   areas and poor in texture.
5. Twice the weighted average estimates the payload in bits per pixel.

Example: neighbours suggest `p = 154.0` and the pixel is `s = 155`. Then
`s' = 154`, `s - s' = +1`, `s - p = +1`, product `+1`: a small piece of
evidence. One pixel proves nothing; the average over thousands does.

### Sequential WS

A changed pixel gets closer to the guess when its bit is flipped back, an
untouched one moves away. Only about half the pixels inside a message were
changed, so the detector compares the midpoint `(s + s') / 2` with `s`: inside
the message the midpoint fits better on average, outside it fits worse. The
prefix length with the largest total improvement is the estimate.

### Sample Pairs

Looks at adjacent pixel pairs and sorts them by whether the values are equal,
differ only in the lowest bit, or differ more, and by the parity of the larger
one. In natural images certain groups are about equally large. LSB replacement
moves pairs between groups in a predictable way, so the imbalance gives the
payload by solving a quadratic equation.

### SPAM and SRM

Both filter the image down to noise-like residuals (differences between
neighbours), clip them to a small range and count which values follow which.
SPAM uses one kind of difference (686 numbers), SRM dozens of filters (34,671).
A classifier then learns what embedding does to these counts.

### Why HUGO is hard

HUGO assigns every pixel a cost: how much a +1 or -1 change there would disturb
SPAM-like statistics. It then changes mostly the cheap pixels, in textured
areas. It also uses +1 and -1, so the even/odd trace above never appears, and
WS and Sample Pairs do not apply.

## Where to go next

| Step | Expected effect | Needs |
|---|---|---|
| Train on a large standard set (BOSSbase 1.01, 10,000 images) | The main gain for HUGO | The data |
| Use a CNN built for steganalysis (SRNet, script in [`gpu/`](gpu/README.md)) | Better than hand-made features | The data and a GPU |
| Pretrain or fine-tune from a steganalysis model | Helps training converge | Published weights |

For scale: the [GBRAS-Net repository](https://github.com/BioAITeam/Steganalysis)
reports 74.6% accuracy on HUGO at 0.2 bpp and 84.5% at 0.4 bpp on BOSSbase 1.01.
No published result found here reaches 100%.

Method sources (located by search; the papers themselves were not opened):
Fridrich and Goljan, weighted stego image, 2004;
[Ker and Boehme, 2008](http://www.cs.ox.ac.uk/andrew.ker/docs/ADK30B.pdf);
[Ker, WS for sequential replacement](http://www.cs.ox.ac.uk/andrew.ker/docs/ADK27C.pdf);
Dumitrescu, Wu and Wang, Sample Pairs, 2003.
