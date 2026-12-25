import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

import sr_lib as S


def load_pairs(train_dir, lr_dir, scale, limit=0):
    hr_files = S.list_images(train_dir)
    if limit:
        hr_files = hr_files[:limit]

    def one(f):
        hr = S.crop_to_scale(S.load_rgb(f), scale)
        cand = os.path.join(lr_dir, f"x{scale}", os.path.basename(f)) if lr_dir else ""
        if cand and os.path.exists(cand):
            lr = S.load_rgb(cand)
            if lr.shape[0] * scale == hr.shape[0] and lr.shape[1] * scale == hr.shape[1]:
                return lr, hr
        return S.downscale(hr, scale), hr

    with ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(one, hr_files))


def quick_val(model, val_dir, scale, device, n):
    model.eval()
    rows = S.evaluate_folder(lambda lr: S.super_resolve(model, lr, device), val_dir, scale, device,
                             max_images=n, max_side=384)
    model.train()
    return float(np.mean([r["psnr"] for r in rows]))


def pixel_loss(sr, hr, kind):
    if kind == "l2":
        return F.mse_loss(sr, hr)
    if kind == "charb":
        return torch.sqrt((sr - hr) ** 2 + 1e-6).mean()
    return F.l1_loss(sr, hr)


def fft_l1_loss(sr, hr):
    fs = torch.view_as_real(torch.fft.rfft2(sr, norm="ortho"))
    fh = torch.view_as_real(torch.fft.rfft2(hr, norm="ortho"))
    return F.l1_loss(fs, fh)


def run_training(cfg, pairs=None):
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg["out"], exist_ok=True)

    model = S.build_model(cfg["model"], cfg["scale"], cfg["blocks"], cfg["feats"]).to(device)
    if cfg["init"]:
        model.load_state_dict(torch.load(cfg["init"], map_location=device))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["iters"], eta_min=cfg["lr"] * 0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    lp = None
    if cfg["lpips_w"] > 0:
        import lpips
        lp = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for q in lp.parameters():
            q.requires_grad_(False)

    if pairs is None:
        pairs = load_pairs(cfg["train_dir"], cfg["lr_dir"], cfg["scale"], cfg["n_train"])
    ds = S.AlignedPatchDataset(pairs, cfg["scale"], cfg["lr_patch"], cfg["iters"] * cfg["batch"])
    dl = torch.utils.data.DataLoader(
        ds, batch_size=cfg["batch"], num_workers=cfg["workers"],
        persistent_workers=cfg["workers"] > 0, drop_last=True,
        pin_memory=device == "cuda",
        worker_init_fn=lambda w: random.seed(cfg["seed"] * 100 + w),
    )

    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    log = []
    best = -1.0
    run_loss = 0.0
    steps_since = 0
    t0 = time.time()
    model.train()
    for it, (lr_b, hr_b) in enumerate(dl, 1):
        lr_b = lr_b.to(device, non_blocking=True)
        hr_b = hr_b.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            sr = model(lr_b)
        sr = sr.float()
        loss = pixel_loss(sr, hr_b, cfg["loss"])
        if cfg["fft_w"] > 0:
            loss = loss + cfg["fft_w"] * fft_l1_loss(sr, hr_b)
        if lp is not None:
            loss = loss + cfg["lpips_w"] * lp(sr.clamp(0, 1) * 2 - 1, hr_b * 2 - 1).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss += loss.item()
        steps_since += 1
        if it % cfg["val_every"] == 0 or it == cfg["iters"]:
            val = quick_val(model, cfg["val_dir"], cfg["scale"], device, cfg["val_images"])
            entry = dict(iter=it, loss=run_loss / max(steps_since, 1), val_psnr=val, elapsed=time.time() - t0)
            log.append(entry)
            run_loss = 0.0
            steps_since = 0
            print(json.dumps(dict(run=os.path.basename(cfg["out"]), **entry)), flush=True)
            if val > best:
                best = val
                torch.save(model.state_dict(), os.path.join(cfg["out"], "best.pt"))
        if it >= cfg["iters"]:
            break
    torch.save(model.state_dict(), os.path.join(cfg["out"], "last.pt"))
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device == "cuda" else 0.0
    info = dict(
        model=cfg["model"], scale=cfg["scale"], iters=cfg["iters"], batch=cfg["batch"],
        lr_patch=cfg["lr_patch"], blocks=cfg["blocks"], feats=cfg["feats"],
        loss=cfg["loss"], fft_w=cfg["fft_w"], lpips_w=cfg["lpips_w"],
        init=cfg["init"], best_val_psnr=best, train_seconds=time.time() - t0,
        params=S.count_params(model), peak_train_vram_mb=peak_mb, log=log,
    )
    with open(os.path.join(cfg["out"], "train_log.json"), "w") as f:
        json.dump(info, f, indent=1)
    del model, opt, sched, lp
    if device == "cuda":
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--scale", type=int, required=True)
    p.add_argument("--train_dir", required=True)
    p.add_argument("--lr_dir", default="")
    p.add_argument("--val_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=18000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr_patch", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--feats", type=int, default=64)
    p.add_argument("--n_train", type=int, default=0)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--val_images", type=int, default=10)
    p.add_argument("--init", default="")
    p.add_argument("--loss", default="l1", choices=["l1", "l2", "charb"])
    p.add_argument("--fft_w", type=float, default=0.0)
    p.add_argument("--lpips_w", type=float, default=0.0)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    run_training(vars(a))


if __name__ == "__main__":
    main()
