"""Vary the final RGB correction from A1 on Set14 without changing its weights."""
import csv
from pathlib import Path

from PIL import Image
import torch

import sr_lib as sr

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "结果图"
CASES = {"clean": {}, "noise_5": {"noise_sigma": 5}, "noise_10": {"noise_sigma": 10},
         "blur_1.2": {"blur_sigma": 1.2}, "jpeg_60": {"jpeg_q": 60}}
GAINS = (0, 0.25, 0.5, 0.75, 1, 1.25, 1.5)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    model = sr.build_model("abl_skip", 4)
    model.load_state_dict(torch.load(OUT / "runs/abl_skip_x4/best.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    with (OUT / "residual_gain.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "degradation", "gain", "psnr_y", "ssim_y"])
        for i, path in enumerate(sorted((ROOT / "测试图/Set14").glob("*.png"))):
            hr = sr.crop_to_scale(sr.load_rgb(path), 4)
            for case, args in CASES.items():
                lr = sr.degrade_lr(hr, 4, seed=1000 + i, **args)
                x = sr.to_tensor(lr)[None]
                base = sr.bicubic_up(x, 4)[0]
                full = model(x)[0]
                for g in GAINS:
                    y = sr.to_uint8(full if g == 1 else base + g * (full - base))
                    writer.writerow([path.stem, case, g, sr.psnr_y(y, hr, 4), sr.ssim_y(y, hr, 4)])
                    if path.stem == "img_013" and case in ("clean", "noise_10") and g in (0, 0.5, 1, 1.5):
                        folder = OUT / "gain_crops"
                        folder.mkdir(exist_ok=True)
                        Image.fromarray(y).save(folder / f"{case}_{g}.png")
            f.flush()
            print(path.stem, flush=True)


if __name__ == "__main__":
    main()
