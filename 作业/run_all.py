import argparse
import gc
import os

import train as T


def build_plan(iters, ft_iters):
    plan = []
    for s in (4, 2, 3):
        for m in ("srcnn", "fsrcnn", "espcn", "vdsr", "edsr", "rcan"):
            plan.append((f"{m}_x{s}", m, s, iters, "l1", 0.0, 0.0, "", 2e-4))
        plan.append((f"ours_x{s}", "ours", s, iters, "l1", 0.05, 0.0, "", 2e-4))
        if s == 4:
            for m in ("abl_naive", "abl_skip", "abl_mshf", "abl_cca", "abl_hfa"):
                plan.append((f"{m}_x4", m, 4, iters, "l1", 0.0, 0.0, "", 2e-4))
            plan.append(("loss_l2_x4", "loss_l2", 4, iters, "l2", 0.0, 0.0, "", 2e-4))
            plan.append(("loss_charb_x4", "loss_charb", 4, iters, "charb", 0.0, 0.0, "", 2e-4))
            plan.append(("loss_lpips_x4", "loss_lpips", 4, ft_iters, "l1", 0.0, 0.1, "abl_hfa_x4", 5e-5))
    return plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_dir", required=True)
    p.add_argument("--lr_dir", default="")
    p.add_argument("--val_dir", required=True)
    p.add_argument("--run_root", required=True)
    p.add_argument("--iters", type=int, default=18000)
    p.add_argument("--ft_iters", type=int, default=3600)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--feats", type=int, default=64)
    p.add_argument("--n_train", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr_patch", type=int, default=48)
    p.add_argument("--val_every", type=int, default=2000)
    p.add_argument("--val_images", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", nargs="*", default=[])
    a = p.parse_args()

    plan = build_plan(a.iters, a.ft_iters)
    if a.only:
        allowed = set(a.only)
        plan = [item for item in plan if item[0] in allowed]

    cur_scale = None
    pairs = None
    for run_name, model, s, iters, loss, fft_w, lpips_w, init_from, lr in plan:
        out = os.path.join(a.run_root, run_name)
        if os.path.exists(os.path.join(out, "train_log.json")) and os.path.exists(os.path.join(out, "best.pt")):
            print("done, skip", run_name, flush=True)
            continue
        init_ckpt = ""
        if init_from:
            init_ckpt = os.path.join(a.run_root, init_from, "best.pt")
            if not os.path.exists(init_ckpt):
                print("missing init", init_ckpt, flush=True)
                continue
        if cur_scale != s:
            pairs = None
            gc.collect()
            print(f"loading DIV2K pairs for x{s}...", flush=True)
            pairs = T.load_pairs(a.train_dir, a.lr_dir, s, a.n_train)
            cur_scale = s
        val_ev = min(a.val_every, max(iters // 4, 1))
        cfg = dict(
            model=model, scale=s, train_dir=a.train_dir, lr_dir=a.lr_dir, val_dir=a.val_dir,
            out=out, iters=iters, batch=a.batch, lr_patch=a.lr_patch, lr=lr,
            blocks=a.blocks, feats=a.feats, n_train=a.n_train,
            val_every=val_ev, val_images=a.val_images, init=init_ckpt,
            loss=loss, fft_w=fft_w, lpips_w=lpips_w, workers=0, seed=a.seed,
        )
        print("start", run_name, flush=True)
        T.run_training(cfg, pairs=pairs)


if __name__ == "__main__":
    main()
