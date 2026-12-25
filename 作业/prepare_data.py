import argparse
import os
import shutil
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

import sr_lib as S

DIV2K = {
    "train": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "valid": "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
}
SELFEX = "https://github.com/jbhuang0604/SelfExSR/archive/refs/heads/master.zip"


def fetch(url, dst):
    if not os.path.exists(dst):
        print("download", url, flush=True)
        urllib.request.urlretrieve(url, dst)


def build_lr_cache(hr_dir, lr_root, scales=(2, 3, 4)):
    files = S.list_images(hr_dir)
    for sc in scales:
        out_dir = os.path.join(lr_root, f"x{sc}")
        os.makedirs(out_dir, exist_ok=True)
        existing = set(os.listdir(out_dir))
        todo = [f for f in files if os.path.basename(f) not in existing]
        if not todo:
            continue
        print(f"precompute LR x{sc}: {len(todo)} images", flush=True)

        def proc(f):
            hr = S.crop_to_scale(S.load_rgb(f), sc)
            lr = S.downscale(hr, sc)
            Image.fromarray(lr).save(os.path.join(out_dir, os.path.basename(f)))

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(proc, todo))


def prepare_div2k(root, cache_lr=True):
    os.makedirs(root, exist_ok=True)
    for split, url in DIV2K.items():
        zp = os.path.join(root, f"DIV2K_{split}_HR.zip")
        out = os.path.join(root, f"DIV2K_{split}_HR")
        if not (os.path.isdir(out) and os.listdir(out)):
            fetch(url, zp)
            with zipfile.ZipFile(zp) as z:
                z.extractall(root)
            os.remove(zp)
    if cache_lr:
        build_lr_cache(os.path.join(root, "DIV2K_train_HR"), os.path.join(root, "DIV2K_train_LR"))


def prepare_test(root):
    os.makedirs(root, exist_ok=True)
    zp = os.path.join(root, "selfex.zip")
    fetch(SELFEX, zp)
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            parts = n.split("/")
            if len(parts) == 5 and parts[1] == "data" and parts[2] in ("Set5", "Set14", "BSD100", "Urban100"):
                if parts[3] == "image_SRF_2" and n.endswith("_HR.png"):
                    out = os.path.join(root, parts[2])
                    os.makedirs(out, exist_ok=True)
                    fname = parts[4].replace("_SRF_2_HR", "")
                    with z.open(n) as src, open(os.path.join(out, fname), "wb") as dst:
                        shutil.copyfileobj(src, dst)
    os.remove(zp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--div2k", default="")
    p.add_argument("--test", default="")
    a = p.parse_args()
    if a.div2k:
        prepare_div2k(a.div2k)
    if a.test:
        prepare_test(a.test)
