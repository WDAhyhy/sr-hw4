"""Evaluate the saved A1 and A5 weights and Keys interpolation on CPU."""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import sr_lib as sr


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "结果图"
FILTERS = {"bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR,
           "box": Image.Resampling.BOX, "lanczos": Image.Resampling.LANCZOS}


def interpolate(lr, a):
    x = sr.to_tensor(lr)
    h, w = lr.shape[:2]
    wh = sr.bicubic_matrix(h, 4*h, a)
    ww = sr.bicubic_matrix(w, 4*w, a)
    return sr.to_uint8(wh @ x @ ww.T)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    models = {}
    for tag, key in (("A1", "abl_skip"), ("A5", "ours")):
        model = sr.build_model(key, 4)
        path = OUT / "runs" / (key + "_x4") / "best.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models[tag] = model.eval()
    with (OUT / "test_x4.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "image", "downsample", "method", "psnr_y", "ssim_y"])
        for ds in ("Set14", "Set5", "BSD100", "Urban100"):
            for i, path in enumerate(sorted((ROOT / "测试图" / ds).glob("*.png")), 1):
                hr = sr.crop_to_scale(sr.load_rgb(path), 4)
                h, w = hr.shape[:2]
                for name, kernel in FILTERS.items():
                    if ds != "Set14" and name != "bicubic":
                        continue
                    lr = np.array(Image.fromarray(hr).resize((w//4, h//4), kernel))
                    outputs = {"Keys -0.5": interpolate(lr, -0.5)}
                    if name == "bicubic":
                        for a in (-1.0, -0.75, -0.25, 0.0):
                            outputs[f"Keys {a}"] = interpolate(lr, a)
                    for tag, net in models.items():
                        outputs[tag] = sr.to_uint8(sr.super_resolve(net, lr, "cpu"))
                    for tag, image in outputs.items():
                        writer.writerow([ds, path.stem, name, tag, sr.psnr_y(image, hr, 4),
                                         sr.ssim_y(image, hr, 4)])
                sr._weight_cache.clear()
                f.flush()
                if i % 10 == 0 or i in (1, 5, 14):
                    print(ds, i, flush=True)


if __name__ == "__main__":
    main()
