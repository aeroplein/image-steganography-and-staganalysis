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
