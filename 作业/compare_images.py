"""Reproduce Table XIII using only the standard library."""
import csv
from pathlib import Path
from statistics import mean, median


def compare(path):
    pairs = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["scale"] != "4" or row["method"] not in ("ours", "vdsr"):
                continue
            key = (row["dataset"], row["image"])
            methods = pairs.setdefault(key, {})
            if row["method"] in methods:
                raise ValueError(f"Duplicate row for {key} and {row['method']}")
            methods[row["method"]] = tuple(float(row[col]) for col in ("psnr", "ssim", "lpips"))
    output = []
    for name, size in (("Set5", 5), ("Set14", 14), ("BSD100", 100), ("Urban100", 100)):
        group = {img: m for (ds, img), m in pairs.items() if ds == name}
        if len(group) != size or any(set(m) != {"ours", "vdsr"} for m in group.values()):
            raise ValueError(f"Missing or unexpected image pairs in {name}")
        differences = {}
        for img, m in group.items():
            p, s, l = m["ours"]
            vp, vs, vl = m["vdsr"]
            differences[img] = p - vp, s - vs, vl - l
        psnr, ssim, lpips = zip(*differences.values())
        counts = [sum(d > 0 for d in col) for col in (psnr, ssim, lpips)]
        all_three = sum(min(values) > 0 for values in differences.values())
        output.append((name, size, mean(psnr), median(psnr), *counts, all_three))
        print(name, "PSNR lower but LPIPS better", sum(p < 0 and l > 0 for p, s, l in differences.values()))
        print(name, "PSNR higher but LPIPS worse", sum(p > 0 and l < 0 for p, s, l in differences.values()))
        for select in (min, max):
            img = select(differences, key=lambda im: differences[im][0])
            print(" ", img, "PSNR difference (dB)", round(differences[img][0], 4))
    return output


if __name__ == "__main__":
    table = compare(Path(__file__).resolve().parent / "结果图" / "per_image.csv")
    print("Dataset N Mean_dB Median_dB PSNR SSIM LPIPS All")
    for name, n, avg, mid, *counts in table:
        print(name, n, f"{avg:.3f}", f"{mid:.3f}", *counts)
