"""Fine-tune one model with one seed on the shared APTOS split.

    python -m dr.train --config vit_b16 --seed 0
    python -m dr.train --config effnet_b3 --seed 0
    python -m dr.train --config effnet_b3 --seed 0 --set train.epochs=1 --limit 64   # smoke test

Protocol (shared): AdamW, linear warmup (1 epoch) then cosine decay, batch 16, max 30 epochs,
inverse-sqrt-frequency sampling, early stopping when validation QWK has not improved for 5 epochs.
Thresholds are re-tuned on validation each epoch and stored with the best checkpoint.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import load_config, save_config
from .data import load_split_frames, make_dataset, make_loader
from .engine import device, predict, to_grades
from .hardware import amp_dtype, setup_backend, to_channels_last
from .metrics import qwk
from .models import build_model, loss_fn, norm_stats, param_groups
from .thresholds import DEFAULT_THRESHOLDS, optimize_thresholds
from .utils import save_json, seed_everything


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def run_dir_for(cfg: dict, seed: int) -> Path:
    return Path(cfg["paths"]["out_dir"]) / cfg["name"] / f"seed{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="experiment name from dr/config.py, e.g. vit_b16")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. train.num_workers=0")
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N images per subset")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    cfg["seed"] = args.seed
    seed_everything(args.seed)
    setup_backend()
    dev = device()
    head = cfg["model"]["head"]
    tcfg = cfg["train"]
    out = run_dir_for(cfg, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.json")

    model = build_model(cfg).to(dev)
    mean, std = norm_stats(model)
    channels_last = dev.type == "cuda" and tcfg.get("channels_last", True) and not cfg["model"]["arch"].startswith(("vit_", "deit_"))
    model = to_channels_last(model, channels_last)
    fwd = torch.compile(model) if tcfg.get("compile") else model  # needs Triton; off by default
    frames = load_split_frames(cfg)
    if args.limit:
        frames = {k: v.sample(min(args.limit, len(v)), random_state=0).reset_index(drop=True) for k, v in frames.items()}
    train_loader = make_loader(make_dataset(cfg, "aptos_train", frames["aptos_train"], mean, std, True), cfg, True, args.seed)
    val_loader = make_loader(make_dataset(cfg, "aptos_val", frames["aptos_val"], mean, std, False), cfg, False)

    opt = torch.optim.AdamW(param_groups(model, cfg), fused=dev.type == "cuda")
    steps_per_epoch = len(train_loader)
    total = tcfg["epochs"] * steps_per_epoch
    warm = tcfg["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, warm, total))
    use_amp = tcfg["amp"] and dev.type == "cuda"
    dtype = amp_dtype(dev, tcfg.get("amp_dtype", "float16"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and dtype == torch.float16)  # bf16 needs no scaling
    criterion = loss_fn(cfg)

    best_qwk, best_epoch, bad_epochs, history = -np.inf, -1, 0, []
    for epoch in range(tcfg["epochs"]):
        model.train()
        t0, n = time.time(), 0
        running = torch.zeros((), device=dev)  # summed on GPU: no per-step sync
        for x, y, _ in train_loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=dev.type, dtype=dtype, enabled=use_amp):
                outp = fwd(x)
            loss = criterion(outp.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tcfg.get("grad_clip"):
                scaler.unscale_(opt)  # clip the true (unscaled) gradient norm
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.detach() * len(y)
            n += len(y)

        running = running.item()
        pred = predict(fwd, val_loader, dev, head, tcfg["amp"], channels_last)
        if head == "regression":
            th = optimize_thresholds(pred["score"], pred["y"])
        else:
            th = DEFAULT_THRESHOLDS  # unused for softmax
        val_qwk = qwk(pred["y"], to_grades(pred, head, th))
        val_qwk = -np.inf if np.isnan(val_qwk) else val_qwk
        history.append({"epoch": epoch, "train_loss": running / max(n, 1), "val_qwk": val_qwk,
                        "lr_backbone": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        print(f"[{cfg['name']} s{args.seed}] epoch {epoch:02d} loss {running / max(n, 1):.4f} "
              f"val QWK {val_qwk:.4f} ({time.time() - t0:.0f}s)", flush=True)

        if val_qwk > best_qwk or best_epoch < 0:
            best_qwk, best_epoch, bad_epochs = val_qwk, epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch}, out / "best.pt")
            save_json({"thresholds": th, "val_qwk": val_qwk, "epoch": epoch}, out / "thresholds.json")
            pd.DataFrame({"image_id": frames["aptos_val"].image_id, "grade": pred["y"],
                          "score": pred["score"]}).to_csv(out / "val_preds.csv", index=False)
        else:
            bad_epochs += 1
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if bad_epochs >= tcfg["patience"]:
            print(f"early stop: no val QWK gain for {tcfg['patience']} epochs (best epoch {best_epoch})")
            break

    print(f"done: best val QWK {best_qwk:.4f} at epoch {best_epoch}; outputs in {out}")


if __name__ == "__main__":
    main()
