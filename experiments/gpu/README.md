# HUGO detection with a CNN (needs a GPU)

Trains SRNet on BOSSbase 1.01 (10,000 images, resized to 256×256) to tell cover
images from HUGO stego images. Split: 4,000 train, 1,000 validation, 5,000 test.

## Setup

1. Install PyTorch **with CUDA** using the command from
   https://pytorch.org/get-started/locally/
2. Then:

```bash
pip install -r experiments/gpu/requirements.txt
```

## Run

```bash
python experiments/gpu/train_srnet.py
```

The first run downloads BOSSbase (about 1.7 GB), reads the images straight from
the zip, caches the resized arrays (about 1.3 GB) under
`experiments/gpu/boss_work/` and deletes the zip. Peak use is about 3 GB. Each
further payload adds about 1.3 GB. Stopping is safe: the same command continues
from the last finished epoch. Delete `boss_work/` when you are done.

| Option | Use |
|---|---|
| `--batch-pairs 8` | the GPU runs out of memory (default 16 pairs = 32 images) |
| `--epochs 300` | train longer (default 200; give the same value when resuming) |
| `--boss-dir PATH` | you already have the `.pgm` files |
| `--workers 2` | `WinError 1455` or another out-of-memory error while embedding (default 4) |
| `--alpha 0.2 --init experiments/gpu/boss_work/run_0.4_256/best.pt` | lower payload, starting from the 0.4 model |

**If `val_auc` stays near 0.50 after about 30 epochs**, the network has not found
the signal. Train on an easier payload first, then move down:

```bash
python experiments/gpu/train_srnet.py --alpha 1.0 --epochs 50
```

```bash
python experiments/gpu/train_srnet.py --alpha 0.4 --init experiments/gpu/boss_work/run_1.0_256/best.pt
```

The result on the test images is printed at the end and saved to
`experiments/gpu/boss_work/run_0.4_256/result.json`.

## Status

The code is tested on CPU with a few images. A full training run has not been
done, so there are no results for this model yet.

For comparison, the [GBRAS-Net repository](https://github.com/BioAITeam/Steganalysis)
reports 84.5% accuracy for HUGO at 0.4 bpp. Its resizing and training schedule
may differ from these, so the numbers are not directly comparable.
