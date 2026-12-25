import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image

import sr_lib as S

TRAD = {"nearest": S.nearest_up, "bilinear": S.bilinear_up, "bicubic": S.bicubic_up}
MAIN_METHODS = ["nearest", "bilinear", "bicubic", "srcnn", "fsrcnn", "espcn", "vdsr", "edsr", "rcan", "ours"]
ABL_LOSS_METHODS = ["bicubic", "edsr", "abl_naive", "abl_skip", "abl_mshf", "abl_cca", "abl_hfa", "ours",
                    "loss_l2", "loss_charb", "loss_lpips"]
ROBUST_METHODS = ["bicubic", "srcnn", "vdsr", "edsr", "rcan", "ours"]
DEGRADATIONS = [
    ("clean", 0.0, 0.0, 0),
    ("noise_2", 2.0, 0.0, 0),
    ("noise_5", 5.0, 0.0, 0),
    ("noise_10", 10.0, 0.0, 0),
    ("blur_0.6", 0.0, 0.6, 0),
    ("blur_1.2", 0.0, 1.2, 0),
    ("jpeg_80", 0.0, 0.0, 80),
    ("jpeg_60", 0.0, 0.0, 60),
]
SAVE_WHITELIST = {
    "Set5": {"img_002", "img_003", "img_005"},
    "Set14": {"img_001", "img_005", "img_013", "img_014"},
    "BSD100": {"img_019", "img_078", "img_086"},
    "Urban100": {"img_004", "img_012", "img_062", "img_092"},
}


def make_fn(method, scale, run_root, device, blocks, feats):
    if method in TRAD:
        up = TRAD[method]

        def fn(lr):
            return up(S.to_tensor(lr).unsqueeze(0).to(device), scale)[0]

        return fn, None
    ckpt = os.path.join(run_root, f"{method}_x{scale}", "best.pt")
    if not os.path.exists(ckpt):
        return None, None
    model = S.build_model(method, scale, blocks, feats).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return (lambda lr: S.super_resolve(model, lr, device)), model


def save_selected(fn, test_root, out_root, scale, dataset, method):
    wanted = SAVE_WHITELIST.get(dataset, set())
    if not wanted:
        return
    folder = os.path.join(test_root, dataset)
    dst_dir = os.path.join(out_root, "sr_images", f"x{scale}", dataset, method)
    os.makedirs(dst_dir, exist_ok=True)
    for name in sorted(wanted):
        p = os.path.join(folder, name + ".png")
        if os.path.exists(p):
            hr = S.crop_to_scale(S.load_rgb(p), scale)
            lr = S.downscale(hr, scale)
            sr = S.to_uint8(fn(lr))
            Image.fromarray(sr).save(os.path.join(dst_dir, name + ".png"))


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test_root", default="测试图")
    p.add_argument("--run_root", default="结果图/runs")
    p.add_argument("--out", default="结果图")
    p.add_argument("--sets", nargs="+", default=["Set5", "Set14", "BSD100", "Urban100"])
    p.add_argument("--scales", nargs="+", type=int, default=[2, 3, 4])
    p.add_argument("--methods", nargs="+", default=MAIN_METHODS)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--feats", type=int, default=64)
    p.add_argument("--max_images", type=int, default=0)
    p.add_argument("--skip_extra", action="store_true")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    lp_alex = S.LPIPSMeter(device, "alex")
    max_im = a.max_images or None

    per_image = []
    summary = []
    for scale in a.scales:
        for method in a.methods:
            fn, model = make_fn(method, scale, a.run_root, device, a.blocks, a.feats)
            if fn is None:
                print("skip", method, scale, flush=True)
                continue
            if model is not None:
                S.evaluate_folder(fn, os.path.join(a.test_root, a.sets[0]), scale, device, max_images=1)
                params = S.count_params(model)
                macs = S.count_macs(model, 720 // scale, 1280 // scale, device)
                vram_mb = S.measure_vram_mb(model, 720 // scale, 1280 // scale, device)
            else:
                params, macs, vram_mb = 0, 0, 0.0
            for ds_name in a.sets:
                folder = os.path.join(a.test_root, ds_name)
                if not os.path.isdir(folder):
                    continue
                rows = S.evaluate_folder(fn, folder, scale, device, lpips_alex=lp_alex, max_images=max_im)
                save_selected(fn, a.test_root, a.out, scale, ds_name, method)
                for r in rows:
                    per_image.append(dict(method=method, scale=scale, dataset=ds_name, **r))
                summary.append(dict(
                    method=method, scale=scale, dataset=ds_name, n=len(rows),
                    psnr=float(np.mean([r["psnr"] for r in rows])),
                    ssim=float(np.mean([r["ssim"] for r in rows])),
                    lpips=float(np.mean([r["lpips"] for r in rows])),
                    time_ms=float(np.mean([r["time_ms"] for r in rows])),
                    params=params, gmacs_720p=macs / 1e9, vram_720p_mb=vram_mb,
                ))
                print("MAIN", method, scale, ds_name, round(summary[-1]["psnr"], 3), round(summary[-1]["lpips"], 4), flush=True)

    write_csv(os.path.join(a.out, "per_image.csv"), per_image)
    write_csv(os.path.join(a.out, "summary.csv"), summary)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)

    if a.skip_extra or 4 not in a.scales:
        return

    lp_vgg = S.LPIPSMeter(device, "vgg")
    abl_rows = []
    spec_profiles = {}
    for method in ABL_LOSS_METHODS:
        fn, model = make_fn(method, 4, a.run_root, device, a.blocks, a.feats)
        if fn is None:
            continue
        params = S.count_params(model) if model is not None else 0
        macs = S.count_macs(model, 180, 320, device) if model is not None else 0
        vram_mb = S.measure_vram_mb(model, 180, 320, device) if model is not None else 0.0
        for ds_name in a.sets:
            folder = os.path.join(a.test_root, ds_name)
            if not os.path.isdir(folder):
                continue
            rows, prof = S.evaluate_folder(fn, folder, 4, device, lpips_alex=lp_alex, lpips_vgg=lp_vgg,
                                           max_images=max_im, collect_spec=True)
            save_selected(fn, a.test_root, a.out, 4, ds_name, method)
            if ds_name == "Urban100":
                spec_profiles[method] = prof
            abl_rows.append(dict(
                method=method, scale=4, dataset=ds_name, n=len(rows),
                psnr=float(np.mean([r["psnr"] for r in rows])),
                ssim=float(np.mean([r["ssim"] for r in rows])),
                lpips_alex=float(np.mean([r["lpips"] for r in rows])),
                lpips_vgg=float(np.mean([r["lpips_vgg"] for r in rows])),
                spec_low=float(np.mean([r["spec_low"] for r in rows])),
                spec_mid=float(np.mean([r["spec_mid"] for r in rows])),
                spec_high=float(np.mean([r["spec_high"] for r in rows])),
                time_ms=float(np.mean([r["time_ms"] for r in rows])),
                params=params, gmacs_720p=macs / 1e9, vram_720p_mb=vram_mb,
            ))
            print("ABL", method, ds_name, round(abl_rows[-1]["psnr"], 3), round(abl_rows[-1]["lpips_vgg"], 4), flush=True)

    for method in ("srcnn", "fsrcnn", "espcn", "vdsr", "rcan"):
        fn, _ = make_fn(method, 4, a.run_root, device, a.blocks, a.feats)
        uk = os.path.join(a.test_root, "Urban100")
        if fn is not None and os.path.isdir(uk):
            _, prof = S.evaluate_folder(fn, uk, 4, device, max_images=max_im, collect_spec=True)
            spec_profiles[method] = prof

    write_csv(os.path.join(a.out, "summary_ablation_loss.csv"), abl_rows)
    with open(os.path.join(a.out, "spectral_profiles.json"), "w") as f:
        json.dump(spec_profiles, f, indent=1)

    rob_rows = []
    rob_sets = [s for s in ("Set14", "BSD100") if s in a.sets and os.path.isdir(os.path.join(a.test_root, s))]
    for method in ROBUST_METHODS:
        fn, _ = make_fn(method, 4, a.run_root, device, a.blocks, a.feats)
        if fn is None:
            continue
        for deg_name, n_sig, b_sig, jq in DEGRADATIONS:
            for ds_name in rob_sets:
                folder = os.path.join(a.test_root, ds_name)
                rows = S.evaluate_folder(fn, folder, 4, device, lpips_alex=lp_alex, max_images=max_im,
                                         noise_sigma=n_sig, blur_sigma=b_sig, jpeg_q=jq)
                rob_rows.append(dict(
                    method=method, degradation=deg_name, dataset=ds_name, n=len(rows),
                    psnr=float(np.mean([r["psnr"] for r in rows])),
                    ssim=float(np.mean([r["ssim"] for r in rows])),
                    lpips=float(np.mean([r["lpips"] for r in rows])),
                ))
                if ds_name == "Set14" and deg_name in ("noise_5", "blur_1.2", "jpeg_60"):
                    p_im = os.path.join(folder, "img_014.png")
                    if os.path.exists(p_im):
                        hr = S.crop_to_scale(S.load_rgb(p_im), 4)
                        lr = S.degrade_lr(hr, 4, noise_sigma=n_sig, blur_sigma=b_sig, jpeg_q=jq, seed=1013)
                        d_out = os.path.join(a.out, "sr_robust", deg_name)
                        os.makedirs(d_out, exist_ok=True)
                        Image.fromarray(S.to_uint8(fn(lr))).save(os.path.join(d_out, f"{method}_img_014.png"))
                print("ROB", method, deg_name, ds_name, round(rob_rows[-1]["psnr"], 3), flush=True)
    write_csv(os.path.join(a.out, "summary_robustness.csv"), rob_rows)


if __name__ == "__main__":
    main()
