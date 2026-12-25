import argparse
import os

import torch
from PIL import Image

import sr_lib as S

TRAD = {"nearest": S.nearest_up, "bilinear": S.bilinear_up, "bicubic": S.bicubic_up}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--method", default="ours")
    p.add_argument("--ckpt", default="")
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument("--feats", type=int, default=64)
    p.add_argument("--degrade", action="store_true")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = S.load_rgb(a.input)
    if a.degrade:
        hr = S.crop_to_scale(img, a.scale)
        lr = S.downscale(hr, a.scale)
    else:
        hr, lr = None, img

    if a.method in TRAD:
        sr_t = TRAD[a.method](S.to_tensor(lr).unsqueeze(0).to(device), a.scale)[0]
    else:
        ckpt = a.ckpt or os.path.join("结果图", "runs", f"{a.method}_x{a.scale}", "best.pt")
        model = S.build_model(a.method, a.scale, a.blocks, a.feats).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        sr_t = S.super_resolve(model, lr, device)

    sr = S.to_uint8(sr_t)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    Image.fromarray(sr).save(a.output)
    if hr is not None:
        print(f"PSNR: {S.psnr_y(sr, hr, a.scale):.2f} dB, SSIM: {S.ssim_y(sr, hr, a.scale):.4f}")


if __name__ == "__main__":
    main()
