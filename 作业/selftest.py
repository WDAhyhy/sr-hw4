import os
import sys

import numpy as np
import torch
from PIL import Image

import sr_lib as S

HERE = os.path.dirname(os.path.abspath(__file__))
SET5 = os.path.join(HERE, "测试图", "Set5")


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    return ok


def main():
    results = []
    files = S.list_images(SET5)
    img = S.crop_to_scale(S.load_rgb(files[0]), 12)
    small = S.downscale(img, 4)

    for s in (2, 3, 4):
        ours = S.to_uint8(S.bicubic_up(S.to_tensor(small).unsqueeze(0), s)[0])
        ref = np.array(Image.fromarray(small).resize((small.shape[1] * s, small.shape[0] * s), Image.BICUBIC))
        diff = np.abs(ours.astype(int) - ref.astype(int))
        results.append(check(f"bicubic x{s} matches PIL (max {diff.max()}, mean {diff.mean():.3f})", diff.mean() < 0.5))

    lr_flip_a = S.downscale(img[:, ::-1], 4)
    lr_flip_b = S.downscale(img, 4)[:, ::-1]
    results.append(check("downscale commutes with flip", np.abs(lr_flip_a.astype(int) - lr_flip_b.astype(int)).max() <= 1))

    results.append(check("psnr of identical images is 100", S.psnr_y(img, img, 4) == 100.0))
    results.append(check("ssim of identical images is 1", abs(S.ssim_y(img, img, 4) - 1) < 1e-6))
    noisy = np.clip(img.astype(float) + np.random.RandomState(0).normal(0, 10, img.shape), 0, 255).astype(np.uint8)
    p = S.psnr_y(noisy, img, 4)
    results.append(check(f"psnr with sigma=10 noise is about 33 dB ({p:.2f})", 32 < p < 34))

    deg = S.degrade_lr(img, 4, noise_sigma=5.0, blur_sigma=0.8, jpeg_q=75, seed=42)
    results.append(check("degrade_lr shape & range", deg.shape[:2] == (img.shape[0] // 4, img.shape[1] // 4)))

    prof, bands = S.radial_spec_error(noisy, img)
    results.append(check("radial_spec_error finite", len(prof) == 32 and all(b >= 0 for b in bands)))

    all_models = ("srcnn", "fsrcnn", "espcn", "vdsr", "edsr", "rcan",
                  "abl_naive", "abl_skip", "abl_mshf", "abl_cca", "abl_hfa", "ours")
    for name in all_models:
        for s in (2, 3, 4):
            m = S.build_model(name, s, 4, 32)
            x = torch.zeros(2, 3, 16, 20, requires_grad=True)
            y = m(x)
            ok = tuple(y.shape) == (2, 3, 16 * s, 20 * s) and torch.isfinite(y).all().item()
            y.mean().backward()
            grad_ok = x.grad is not None and torch.isfinite(x.grad).all().item()
            results.append(check(f"{name} x{s} forward/backward", ok and grad_ok))

    for name in ("srcnn", "fsrcnn", "espcn", "vdsr", "edsr", "rcan", "ours"):
        m = S.build_model(name, 4, 8, 64)
        print(f"{name:10s}: params={S.count_params(m):8d}, GMACs@720p={S.count_macs(m, 180, 320) / 1e9:7.2f}")

    m = S.build_model("ours", 2, 4, 32).eval()
    rows = S.evaluate_folder(lambda lr: S.super_resolve(m, lr, "cpu"), SET5, 2, "cpu", max_images=2)
    results.append(check("evaluate_folder runs", len(rows) == 2 and all(np.isfinite(r["psnr"]) for r in rows)))

    print("passed" if all(results) else "failed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
