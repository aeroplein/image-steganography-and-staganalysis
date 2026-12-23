"""Train SRNet to detect HUGO on BOSSbase: python experiments/gpu/train_srnet.py"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from boss_data import cached_covers, download, prepare, split

# torch is imported inside the functions: on Windows every embedding worker
# re-runs this file, and loading the CUDA libraries in each one runs out of memory.


def augment(cover, stego, generator):
    """Random flip and quarter turns, the same for both images of each pair."""
    import torch

    both = torch.stack([cover, stego])  # (2, batch, 1, h, w)
    out = both.clone()
    for i in range(cover.shape[0]):
        turns = int(torch.randint(0, 4, (1,), generator=generator))
        flip = bool(torch.randint(0, 2, (1,), generator=generator))
        pair = torch.rot90(both[:, i], turns, dims=(-2, -1))
        out[:, i] = torch.flip(pair, dims=(-1,)) if flip else pair
    return out[0], out[1]


def p_error(clean, stego):
    """min over thresholds of (false alarms + misses) / 2."""
    values = np.unique(np.concatenate([clean, stego]))
    thresholds = np.concatenate([[-np.inf], values, [np.inf]])
    clean, stego = np.sort(clean), np.sort(stego)
    false_alarm = 1 - np.searchsorted(clean, thresholds) / len(clean)
    miss = np.searchsorted(stego, thresholds) / len(stego)
    return float(np.min(false_alarm + miss) / 2)


def batch(array, index, device):
    import torch

    return torch.from_numpy(array[index]).unsqueeze(1).to(device).float()


def evaluate(model, cover, stego, index, size, device):
    import torch
    from sklearn.metrics import roc_auc_score

    model.eval()
    scores = []
    with torch.no_grad():
        for array in (cover, stego):
            out = [torch.softmax(model(batch(array, index[i:i + size], device)), 1)[:, 1]
                   for i in range(0, len(index), size)]
            scores.append(torch.cat(out).float().cpu().numpy())
    clean, marked = scores
    labels = np.repeat([0, 1], len(index))
    return {"auc": float(roc_auc_score(labels, np.concatenate(scores))),
            "p_e": p_error(clean, marked),
            "accuracy": float((np.mean(clean < 0.5) + np.mean(marked >= 0.5)) / 2)}


def main(argv=None):
    import torch
    from torch import nn

    from srnet import SRNet

    p = argparse.ArgumentParser()
    p.add_argument("--work", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "boss_work"),
                   help="data, cache and checkpoints")
    p.add_argument("--boss-dir", help="folder of BOSSbase .pgm files; downloaded if omitted")
    p.add_argument("--alpha", type=float, default=0.4, help="payload in bpp")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=200, help="total, including earlier runs")
    p.add_argument("--batch-pairs", type=int, default=16, help="lower it if the GPU runs out of memory")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--init", help="start from the weights of another run's best.pt")
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1),
                   help="processes for embedding (each one needs memory)")
    p.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    args = p.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("PyTorch cannot see a CUDA GPU. Install the CUDA build from "
                 "https://pytorch.org/get-started/locally/")
    torch.manual_seed(0)
    device = torch.device(args.device)

    cache = os.path.join(args.work, "cache")
    source, downloaded = args.boss_dir, None
    if source is None and cached_covers(cache, args.size) is None:
        source = downloaded = download(args.work)
    cover, stego = prepare(source, cache, args.alpha, args.size, args.workers)
    if downloaded:  # everything needed is cached now
        os.remove(downloaded)
        print(f"removed {downloaded} to save disk space")
    train, val, test = split(len(cover))

    run = os.path.join(args.work, f"run_{args.alpha}_{args.size}")
    os.makedirs(run, exist_ok=True)
    last, best = os.path.join(run, "last.pt"), os.path.join(run, "best.pt")

    model = SRNet().to(device)
    optimizer = torch.optim.Adamax(model.parameters(), lr=args.lr, weight_decay=2e-4)
    start, best_pe = 0, 1.0
    if os.path.exists(last):
        state = torch.load(last, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best_pe = state["epoch"], state["best_pe"]
        print(f"resuming after epoch {start}")
    elif args.init:
        model.load_state_dict(
            torch.load(args.init, map_location=device, weights_only=True)["model"])

    amp = args.device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(start, args.epochs):
        # learning rate drops tenfold for the last fifth of training
        for group in optimizer.param_groups:
            group["lr"] = args.lr * (0.1 if epoch >= 0.8 * args.epochs else 1)
        rng = np.random.default_rng(epoch)
        flips = torch.Generator().manual_seed(epoch)
        order = rng.permutation(train)
        model.train()
        began, total, steps = time.time(), 0.0, 0
        for i in range(0, len(order) - args.batch_pairs + 1, args.batch_pairs):
            index = order[i:i + args.batch_pairs]
            a, b = augment(batch(cover, index, "cpu"), batch(stego, index, "cpu"), flips)
            x = torch.cat([a, b]).to(device)
            y = torch.tensor([0] * len(index) + [1] * len(index), device=device)
            optimizer.zero_grad()
            with torch.autocast(args.device, enabled=amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total, steps = total + loss.item(), steps + 1
        scores = evaluate(model, cover, stego, val, 2 * args.batch_pairs, device)
        print(f"epoch {epoch + 1}/{args.epochs} loss {total / max(steps, 1):.4f} "
              f"val_auc {scores['auc']:.4f} val_pe {scores['p_e']:.4f} "
              f"{time.time() - began:.0f}s", flush=True)
        improved = scores["p_e"] < best_pe or not os.path.exists(best)
        best_pe = min(best_pe, scores["p_e"])
        state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "epoch": epoch + 1, "best_pe": best_pe}
        torch.save(state, last)
        if improved:
            torch.save(state, best)

    state = torch.load(best, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    result = {"alpha": args.alpha, "size": args.size,
              "epochs_done": max(start, args.epochs), "best_epoch": state["epoch"],
              "test_images": len(test),
              **evaluate(model, cover, stego, test, 2 * args.batch_pairs, device)}
    with open(os.path.join(run, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("TEST", result)
    return result


if __name__ == "__main__":
    main()
