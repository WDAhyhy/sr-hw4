import math
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mplstyle import FILL, EDGE, MARK, HATCH, AXC, grid, headroom, subcaption, tag, legend_in, legend_fig, check_overlap

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(HERE, "结果图")
TEST_ROOT = os.path.join(HERE, "测试图")
OUT_ROOT = os.path.join(HERE, "report_assets")
FIG_DIR = os.path.join(OUT_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

def read_csv_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_all(fig, stem, tight=True):
    out = os.path.join(FIG_DIR, stem)
    kw = dict(bbox_inches="tight", pad_inches=0.04) if tight else {}
    fig.savefig(out + ".pdf", **kw)
    plt.close(fig)


def rgb_to_y(img):
    arr = img.astype(np.float64)
    return (65.481 * arr[..., 0] + 128.553 * arr[..., 1] + 24.966 * arr[..., 2]) / 255.0 + 16.0


def psnr_y(a, b, shave):
    ya, yb = rgb_to_y(a), rgb_to_y(b)
    if shave > 0:
        ya, yb = ya[shave:-shave, shave:-shave], yb[shave:-shave, shave:-shave]
    mse = float(np.mean((ya - yb) ** 2))
    return 100.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def crop_to_scale(img, scale):
    h, w = img.shape[:2]
    return img[: h - h % scale, : w - w % scale]


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def overview_with_box(hr, box, color=(205, 52, 52), lw=3):
    x, y, s = box
    im = Image.fromarray(hr.copy())
    dr = ImageDraw.Draw(im)
    for t in range(lw):
        dr.rectangle([x - t, y - t, x + s + t, y + s + t], outline=color)
    return np.array(im)


def crop_patch(img, box):
    x, y, s = box
    return img[y : y + s, x : x + s]


def pick_best_box(hr, sr_ours, sr_bic, sz=88):
    h, w = hr.shape[:2]
    best_score = -1e9
    best_box = (w // 3, h // 3, sz)
    yh = rgb_to_y(hr)
    yo = rgb_to_y(sr_ours)
    yb = rgb_to_y(sr_bic)
    diff_gain = np.abs(yb - yh) - np.abs(yo - yh)
    grad = np.abs(np.diff(yh, axis=0, prepend=yh[:1])) + np.abs(np.diff(yh, axis=1, prepend=yh[:, :1]))
    step = 16
    for y in range(16, h - sz - 16, step):
        for x in range(16, w - sz - 16, step):
            sc = float(diff_gain[y : y + sz, x : x + sz].mean()) + 0.08 * float(grad[y : y + sz, x : x + sz].mean())
            if sc > best_score:
                best_score = sc
                best_box = (x, y, sz)
    return best_box


def load_all_data():
    main_rows = read_csv_rows(os.path.join(DATA_ROOT, "summary.csv"))
    abl_rows = read_csv_rows(os.path.join(DATA_ROOT, "summary_ablation_loss.csv"))
    rob_rows = read_csv_rows(os.path.join(DATA_ROOT, "summary_robustness.csv"))
    per_rows = read_csv_rows(os.path.join(DATA_ROOT, "per_image.csv"))
    spec_json = json.load(open(os.path.join(DATA_ROOT, "spectral_profiles.json")))

    main = {}
    for r in main_rows:
        main[(r["method"], int(r["scale"]), r["dataset"])] = {
            "n": int(r["n"]),
            "psnr": float(r["psnr"]),
            "ssim": float(r["ssim"]),
            "lpips": float(r["lpips"]),
            "time_ms": float(r["time_ms"]),
            "params": int(float(r["params"])),
            "gmacs": float(r["gmacs_720p"]),
            "vram_mb": float(r["vram_720p_mb"]),
        }

    abl = {}
    for r in abl_rows:
        abl[(r["method"], r["dataset"])] = {
            "psnr": float(r["psnr"]),
            "ssim": float(r["ssim"]),
            "lpips_alex": float(r["lpips_alex"]),
            "lpips_vgg": float(r["lpips_vgg"]),
            "spec_low": float(r["spec_low"]),
            "spec_mid": float(r["spec_mid"]),
            "spec_high": float(r["spec_high"]),
            "time_ms": float(r["time_ms"]),
            "params": int(float(r["params"])),
            "gmacs": float(r["gmacs_720p"]),
            "vram_mb": float(r["vram_720p_mb"]),
        }

    rob = {}
    for r in rob_rows:
        rob[(r["method"], r["degradation"], r["dataset"])] = {
            "psnr": float(r["psnr"]),
            "ssim": float(r["ssim"]),
            "lpips": float(r["lpips"]),
        }

    per = {}
    for r in per_rows:
        per[(r["method"], int(r["scale"]), r["dataset"], r["image"])] = {
            "psnr": float(r["psnr"]),
            "ssim": float(r["ssim"]),
            "lpips": float(r["lpips"]),
            "time_ms": float(r["time_ms"]),
        }

    logs = {}
    runs_dir = os.path.join(DATA_ROOT, "runs")
    for name in sorted(os.listdir(runs_dir)):
        p = os.path.join(runs_dir, name, "train_log.json")
        if os.path.isfile(p):
            logs[name] = json.load(open(p))

    return main, abl, rob, per, spec_json, logs


def make_fig1_arch():
    # Draw in points so the arrowheads and addition nodes keep their proportions.
    width, height = 405.288, 137.707
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(-2.644, 402.644), ylim=(0, height))
    ax.axis("off")
    mid, top, radius = 54, 72, 4.5
    blue, gold, green, rose = (EDGE[k] for k in ("ours", "ref1", "ref2", "ref4"))

    def panel(x, y, w, h, fill, stroke, dashed=False):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=4",
            facecolor=fill, edgecolor=stroke, linewidth=.6 if dashed else .85,
            linestyle="--" if dashed else "-", zorder=1 if dashed else 3))

    def label(x, y, text, fs=5.6, bold=False, color="#1d242c"):
        ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color,
                fontweight="bold" if bold else "normal", zorder=5)

    def line(points, color):
        ax.plot(*zip(*points), color=color, lw=.8, solid_capstyle="butt",
                solid_joinstyle="round", zorder=2)

    def arrow(points, color=AXC):
        # End the shaft inside the head. No automatic shortening on short links.
        start, tip = np.array(points[-2:], dtype=float)
        u = (tip - start) / np.linalg.norm(tip - start)
        side = 1.5 * np.array([-u[1], u[0]])
        tip -= .5 * u
        base = tip - 2.9 * u
        line([*points[:-1], base + .3 * u], color)
        ax.add_patch(Polygon([base + side, tip, base - side], closed=True,
                             facecolor=color, edgecolor="none", zorder=4))

    for left, right, text in [(38.5, 76.5, "Shallow"),
                              (80, 260, "8 residual blocks and feature fusion"),
                              (277, 343, "Reconstruction")]:
        panel(left, 7, right-left, 83, "#f7f8fa", "#b8bec6", dashed=True)
        label((left + right)/2, 14, text, 6, color="#4a525c")

    # Leave the horizontal connectors clear of the dashed stage boundaries.
    ax.plot([2, 398], [mid, mid], lw=4, color="white", zorder=1.5)
    nodes = []
    def block(w, text, fill, border, fs=5.6, bold=False, gap=7):
        left = nodes[-1][1] + gap if nodes else 0
        nodes.append((left, left+w))
        cx = left + w/2
        if text == "+":
            ax.add_patch(Circle((cx, mid), radius, fc="white", ec=AXC, lw=.85, zorder=3))
            ax.plot([cx-1.9, cx+1.9], [mid, mid], color=AXC, lw=.8, zorder=4)
            ax.plot([cx, cx], [mid-1.9, mid+1.9], color=AXC, lw=.8, zorder=4)
        else:
            panel(left, 2*mid-top, w, 2*(top-mid), fill, border)
            label(cx, mid, text, fs, bold)
        return cx

    lr = block(34, "LR Input\n$I_{\\mathrm{LR}}$\n$3{\\times}H{\\times}W$", "#eef1f5", EDGE["ref3"], 5.8, True)
    block(34, "Mean-Shift\nConv $3{\\times}3$\n$H_0$ (64 ch.)", "#e7eef5", blue)
    blocks = [block(28, f"MFERN\nBlock {i}\n($H_{i}$)", "#dbe5f0", blue, 5.7, True,
                    gap=17 if i == 8 else 7) for i in (1, 2, 8)]
    hfa = block(32, "HFA\n512 ch.\nConv $1{\\times}1$", "#f2eadb", gold, 5.6, True)
    block(21, "Body\n$3{\\times}3$", "#e5eee9", green)
    add1 = block(2*radius, "+", "white", AXC)
    block(32, "PixelShuffle\n$\\times s$\nUpsampler", "#e5eee9", green, 5.5)
    block(21, "Tail\n$3{\\times}3$\n($R_{\\theta}$)", "#e7eef5", blue)
    add2 = block(2*radius, "+", "white", AXC)
    block(37, "SR Output\n$\\hat{I}_{\\mathrm{SR}}$\n$3{\\times}sH{\\times}sW$", "#eef1f5", blue, 5.7, True)

    for (_, right), (left, _) in zip(nodes, nodes[1:]):
        if left-right > 7:
            line([(right, mid), (right+4, mid)], AXC)
            for x in (right+5.7, right+8, right+10.3):
                ax.add_patch(Circle((x, mid), .65, fc=AXC, ec="none", zorder=4))
            right += 12
        arrow([(right, mid), (left, mid)])

    tap = nodes[1][1] + 2.5
    arrow([(tap, mid), (tap, 24), (add1, 24), (add1, mid-radius)], green)
    label((tap+add1)/2, 29, "Add initial features ($H_0$)", color=green)

    for cx in blocks[1:]:
        line([(cx, top), (cx, 79)], gold)
    arrow([(blocks[0], top), (blocks[0], 79), (hfa, 79), (hfa, top)], gold)
    label((blocks[0]+hfa)/2, 84.5, "Block outputs $\\{H_1, \\dots, H_8\\}$", color=gold)

    panel(96, 102, 208, 26, "#f3ecee", rose)
    label(200, 115, "Bicubic enlargement    $B_s(I_{\\mathrm{LR}}) = W_h I_{\\mathrm{LR}} W_w^{\\top}$\n"
          "(Keys $a=-0.5$, no learned weights)", 5.9)
    arrow([(lr, top), (lr, 115), (96, 115)], rose)
    arrow([(304, 115), (add2, 115), (add2, mid+radius)], rose)
    save_all(fig, "fig1_arch", tight=False)


def make_fig4_convergence(logs):
    fig, axes = grid(2, 2, h=3.35)
    fig.subplots_adjust(wspace=0.38, hspace=0.58)
    series_cfg = [
        ("ours", "ours", "MFERN"),
        ("rcan", "ref1", "RCAN-lite"),
        ("edsr", "ref2", "EDSR-small"),
        ("vdsr", "ref3", "VDSR"),
        ("srcnn", "ref4", "SRCNN"),
    ]
    for idx, (s, pos, cap) in enumerate([(2, (0, 0), "(a) Scale $\\times 2$"),
                                         (3, (0, 1), "(b) Scale $\\times 3$"),
                                         (4, (1, 0), "(c) Scale $\\times 4$")]):
        ax = axes[pos]
        for i, (m, k, lab) in enumerate(series_cfg):
            lg = logs[f"{m}_x{s}"]["log"]
            xs = [e["iter"] / 1000.0 for e in lg]
            ys = [e["val_psnr"] for e in lg]
            ax.plot(xs, ys, color=EDGE[k], marker=MARK[i], ms=2.6, lw=1.25 if m != "ours" else 1.55,
                    mfc=FILL[k], mec=EDGE[k], mew=0.6, label=lab, zorder=4 if m == "ours" else 3)
        ax.set_xlabel("Iteration ($\\times 10^3$)")
        if pos[1] == 0:
            ax.set_ylabel("DIV2K Val PSNR (dB)")
        ax.set_xticks([2, 6, 10, 14, 18])
        ax.grid(True, zorder=0)
        headroom(ax, 0.14)
        subcaption(ax, cap, dy=-0.42, fs=6.8)

    # (d) Ablation convergence x4
    axd = axes[1, 1]
    abl_cfg = [
        ("ours", "ours", "MFERN (A5)"),
        ("abl_skip", "ref1", "A1 (skip, α=1)"),
        ("edsr", "ref2", "EDSR (A0)"),
        ("abl_naive", "ref4", "Split (A0')"),
    ]
    for i, (m, k, lab) in enumerate(abl_cfg):
        lg = logs[f"{m}_x4"]["log"]
        xs = [e["iter"] / 1000.0 for e in lg]
        ys = [e["val_psnr"] for e in lg]
        axd.plot(xs, ys, color=EDGE[k], marker=MARK[i], ms=2.6, lw=1.25 if m != "ours" else 1.5,
                 mfc=FILL[k], mec=EDGE[k], mew=0.6, label=lab)
    axd.set_xlabel("Iteration ($\\times 10^3$)")
    axd.set_xticks([2, 6, 10, 14, 18])
    axd.set_ylim(27.0, 30.3)
    axd.grid(True, zorder=0)
    axd.legend(loc="lower right", fontsize=5.2, borderpad=0.25, handlelength=1.0, labelspacing=0.2)
    subcaption(axd, "(d) $\\times 4$ Ablation", dy=-0.42, fs=6.8)

    legend_fig(fig, axes[0, 0], ncol=3, gap=0.025)

    save_all(fig, "fig4_convergence")


def make_fig5_scale_scaling(main):
    fig, axes = grid(2, 2, h=3.35)
    fig.subplots_adjust(wspace=0.38, hspace=0.58)
    mcfg = [
        ("srcnn", "ref4", "SRCNN"),
        ("vdsr", "ref3", "VDSR"),
        ("edsr", "ref2", "EDSR-small"),
        ("rcan", "ref1", "RCAN-lite"),
        ("ours", "ours", "MFERN"),
    ]
    x = np.arange(3)
    w = 0.155
    for idx, (ds, pos) in enumerate([("Set5", (0, 0)), ("Set14", (0, 1)), ("BSD100", (1, 0)), ("Urban100", (1, 1))]):
        ax = axes[pos]
        for j, (m, k, lab) in enumerate(mcfg):
            vals = [main[(m, s, ds)]["psnr"] - main[("bicubic", s, ds)]["psnr"] for s in (2, 3, 4)]
            ax.bar(x + (j - 2) * w, vals, w, label=lab, color=FILL[k], edgecolor=EDGE[k],
                   linewidth=0.65, hatch=HATCH[j], zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(["$\\times 2$", "$\\times 3$", "$\\times 4$"])
        if pos[1] == 0:
            ax.set_ylabel("$\\Delta$PSNR vs Bicubic (dB)")
        ax.grid(axis="y", zorder=0)
        headroom(ax, 0.18)
        subcaption(ax, f"({chr(97 + idx)}) {ds}", dy=-0.33, fs=6.8)
    legend_fig(fig, axes[0, 0], ncol=3, gap=0.025)

    save_all(fig, "fig5_scale_scaling")


def make_fig7_spectrum(spec_json, abl):
    fig, axes = grid(1, 2, h=2.08)
    fig.subplots_adjust(wspace=0.40)

    # (a) 32-bin radial FFT error on Urban100 x4
    ax = axes[0, 0]
    freqs = np.linspace(0.0156, 0.9844, 32)
    scfg = [
        ("bicubic", "ref3", ":", "Bicubic"),
        ("srcnn", "ref4", "--", "SRCNN"),
        ("edsr", "ref2", "-.", "EDSR-s"),
        ("rcan", "ref1", "--", "RCAN-l"),
        ("ours", "ours", "-", "MFERN"),
    ]
    for m, k, ls, lab in scfg:
        ax.semilogy(freqs, spec_json[m], color=EDGE[k], ls=ls, lw=1.25 if m != "ours" else 1.6, label=lab, zorder=4 if m == "ours" else 3)
    ax.axvline(0.25, color="#8a929c", lw=0.6, ls=":")
    ax.axvline(0.60, color="#8a929c", lw=0.6, ls=":")
    ax.set_xlabel("Norm. Radial Freq. $r$")
    ax.set_ylabel("$|\\mathcal{F}(\\hat{I}) - \\mathcal{F}(I)|$")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0.0045, 0.28)
    ax.grid(True, which="both", zorder=0)
    ax.legend(loc="upper right", fontsize=5.1, ncol=1, borderpad=0.22, handlelength=1.2, labelspacing=0.18)
    subcaption(ax, "(a) Radial Error Spectrum", dy=-0.33, fs=6.8)

    # (b) Band errors on Urban100 x4
    ax2 = axes[0, 1]
    bmethods = [("bicubic", "ref3", "Bicubic"), ("edsr", "ref2", "EDSR-s"), ("abl_hfa", "ref1", "MFERN($L_1$)"), ("ours", "ours", "MFERN")]
    x = np.arange(3)
    w = 0.19
    for j, (m, k, lab) in enumerate(bmethods):
        r = abl[(m, "Urban100")]
        vals = [r["spec_low"] * 100, r["spec_mid"] * 100, r["spec_high"] * 100]
        ax2.bar(x + (j - 1.5) * w, vals, w, label=lab, color=FILL[k], edgecolor=EDGE[k],
                linewidth=0.65, hatch=HATCH[j], zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Low", "Mid", "High"])
    ax2.set_xlabel("Frequency Band")
    ax2.set_ylabel("Band Error ($\\times 10^{-2}$)")
    ax2.grid(axis="y", zorder=0)
    headroom(ax2, 0.35)
    ax2.legend(loc="upper right", fontsize=5.0, ncol=1, borderpad=0.22, handlelength=1.0, labelspacing=0.18)
    subcaption(ax2, "(b) Band Error (Urban100)", dy=-0.33, fs=6.8)

    
    save_all(fig, "fig7_spectrum")


def make_fig9_robust_eff(rob, main):
    fig, axes = grid(2, 2, h=3.45)
    fig.subplots_adjust(wspace=0.40, hspace=0.58)
    rmcfg = [
        ("ours", "ours", "MFERN"),
        ("rcan", "ref1", "RCAN-l"),
        ("edsr", "ref2", "EDSR-s"),
        ("vdsr", "ref3", "VDSR"),
        ("srcnn", "ref4", "SRCNN"),
    ]
    # (a) Gaussian noise curve (BSD100 x4)
    ax = axes[0, 0]
    sigmas = [0, 2, 5, 10]
    dkeys = ["clean", "noise_2", "noise_5", "noise_10"]
    for i, (m, k, lab) in enumerate(rmcfg):
        ys = [rob[(m, dk, "BSD100")]["psnr"] for dk in dkeys]
        ax.plot(sigmas, ys, color=EDGE[k], marker=MARK[i], ms=3.0, lw=1.25 if m != "ours" else 1.55,
                mfc=FILL[k], mec=EDGE[k], mew=0.6, label=lab, zorder=4 if m == "ours" else 3)
    bic_y = [rob[("bicubic", dk, "BSD100")]["psnr"] for dk in dkeys]
    ax.plot(sigmas, bic_y, color="#555e68", ls=":", lw=1.1, label="Bicubic")
    ax.set_xlabel("Noise level $\\sigma$")
    ax.set_ylabel("BSD100 PSNR (dB)")
    ax.set_xticks(sigmas)
    ax.set_ylim(24.9, 27.6)
    ax.grid(True, zorder=0)
    subcaption(ax, "(a) Gaussian noise", dy=-0.42, fs=6.8)

    # (b) Blur & JPEG bars (BSD100 x4)
    axb = axes[0, 1]
    bkeys = ["blur_0.6", "blur_1.2", "jpeg_80", "jpeg_60"]
    blabs = ["B0.6", "B1.2", "J80", "J60"]
    x = np.arange(len(bkeys))
    w = 0.175
    for j, (m, k, lab) in enumerate([("bicubic", "ref3", "Bic"), ("srcnn", "ref4", "SRCNN"), ("edsr", "ref2", "EDSR"), ("ours", "ours", "MFERN")]):
        vals = [rob[(m, dk, "BSD100")]["psnr"] for dk in bkeys]
        axb.bar(x + (j - 1.5) * w, vals, w, label=lab, color=FILL[k], edgecolor=EDGE[k],
                linewidth=0.6, hatch=HATCH[j], zorder=3)
    axb.set_xticks(x)
    axb.set_xticklabels(blabs, fontsize=6.0)
    axb.set_xlabel("Degradation")
    axb.set_ylim(24.4, 28.25)
    axb.grid(axis="y", zorder=0)
    axb.legend(loc="upper right", fontsize=4.8, ncol=2, borderpad=0.18, handlelength=0.9, columnspacing=0.45)
    subcaption(axb, "(b) Blur and JPEG", dy=-0.42, fs=6.8)

    # (c) Accuracy vs T4 Latency (Urban100 x4)
    axc = axes[1, 0]
    eff_m = [
        ("srcnn", "ref4", "SRCNN", (5, 0)),
        ("fsrcnn", "ref3", "FSRCNN", (2, -7)),
        ("espcn", "ref2", "ESPCN", (-6, 6)),
        ("edsr", "ref2", "EDSR-s", (-31, -2)),
        ("rcan", "ref1", "RCAN-l", (-31, -2)),
        ("vdsr", "ref3", "VDSR", (-15, -11)),
        ("ours", "ours", "MFERN", (-31, 0)),
    ]
    for m, k, lab, (dx, dy) in eff_m:
        r = main[(m, 4, "Urban100")]
        sz = max(18.0, r["params"] / 15000.0)
        axc.scatter(r["time_ms"], r["psnr"], s=sz, facecolor=FILL[k], edgecolor=EDGE[k], lw=0.85,
                    marker="*" if m == "ours" else "o", zorder=4 if m == "ours" else 3)
        axc.annotate(lab, (r["time_ms"], r["psnr"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.2, fontweight="bold" if m == "ours" else "normal")
    axc.set_xlabel("T4 time (ms, log scale)")
    axc.set_ylabel("Urban100 PSNR (dB)")
    axc.set_xscale("log")
    axc.set_xlim(1.0, 62.0)
    axc.set_xticks([1, 2, 5, 10, 20, 50], ["1","2","5","10","20","50"])
    axc.set_ylim(23.35, 24.62)
    axc.grid(True, zorder=0)
    subcaption(axc, "(c) Time per image", dy=-0.42, fs=6.8)

    # (d) Accuracy vs 720p GMACs (log scale)
    axd = axes[1, 1]
    off_g = {
        "fsrcnn": (-7, -8), "espcn": (2, 6), "srcnn": (6, -3),
        "edsr": (-30, 3), "rcan": (-28, 3), "vdsr": (-16, -11), "ours": (-28, 3),
    }
    for m, k, lab, _ in eff_m:
        r = main[(m, 4, "Urban100")]
        sz = max(18.0, r["params"] / 15000.0)
        axd.scatter(r["gmacs"], r["psnr"], s=sz, facecolor=FILL[k], edgecolor=EDGE[k], lw=0.85,
                    marker="*" if m == "ours" else "o", zorder=4 if m == "ours" else 3)
        dx, dy = off_g[m]
        axd.annotate(lab, (r["gmacs"], r["psnr"]), xytext=(dx, dy), textcoords="offset points",
                     fontsize=5.2, fontweight="bold" if m == "ours" else "normal")
    axd.set_xscale("log")
    axd.set_xlabel("720p GMACs (log)")
    axd.set_xlim(0.7, 900.0)
    axd.set_ylim(23.35, 24.62)
    axd.grid(True, which="major", zorder=0)
    subcaption(axd, "(d) Operation count", dy=-0.42, fs=6.8)

    legend_fig(fig, axes[0, 0], ncol=3, gap=0.025)
    save_all(fig, "fig9_robust_eff")


# ==================== QUALITATIVE VISUAL COMPARISONS (FIGS 10-14) ====================

def load_sr(ds, img, scale, method):
    p = os.path.join(DATA_ROOT, "sr_images", f"x{scale}", ds, method, img + ".png")
    return load_rgb(p)


def make_scene_comparison(cases, stem, per):
    methods = [("bicubic", "Bicubic"), ("srcnn", "SRCNN"), ("vdsr", "VDSR"),
               ("edsr", "EDSR-s"), ("rcan", "RCAN-l"), ("ours", "MFERN")]
    nrows = len(cases)
    ncols = 8
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.16, 1.38 * nrows))
    if nrows == 1:
        axes = axes[np.newaxis, :]
    fig.subplots_adjust(wspace=0.06, hspace=0.34)

    for r_i, (ds, img, fixed_box) in enumerate(cases):
        hr = crop_to_scale(load_rgb(os.path.join(TEST_ROOT, ds, img + ".png")), 4)
        sr_ours = load_sr(ds, img, 4, "ours")
        sr_bic = load_sr(ds, img, 4, "bicubic")
        bx = fixed_box if fixed_box is not None else pick_best_box(hr, sr_ours, sr_bic, 88)

        panels = [(f"{ds}\n{img}", overview_with_box(hr, bx)), ("HR Patch", crop_patch(hr, bx))]
        for m, mlab in methods:
            sr = load_sr(ds, img, 4, m)
            st = per[(m, 4, ds, img)]
            panels.append((f"{mlab}\n{st['psnr']:.2f}/{st['ssim']:.3f}", crop_patch(sr, bx)))

        for c_i, (title, arr_im) in enumerate(panels):
            ax = axes[r_i, c_i]
            ax.imshow(arr_im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#4a525c")
                sp.set_linewidth(0.5)
            letter = chr(97 + r_i * ncols + c_i)
            ax.set_xlabel(f"({letter}) {title}", fontsize=5.6, labelpad=2.5,
                          fontweight="bold" if c_i == ncols - 1 else "normal")

    save_all(fig, stem)


def make_fig12_multiscale(per):
    ds, img = "Set5", "img_003"
    hr = crop_to_scale(load_rgb(os.path.join(TEST_ROOT, ds, img + ".png")), 4)
    bx = (136, 132, 84)
    lr4 = np.array(Image.fromarray(hr).resize((hr.shape[1] // 4, hr.shape[0] // 4), Image.BICUBIC))
    lr4_nn = np.array(Image.fromarray(lr4).resize((hr.shape[1], hr.shape[0]), Image.NEAREST))


    grid_items = [
        ("HR Overview", overview_with_box(hr, bx)),
        (f"$\\times 2$ Bicubic ({per[('bicubic',2,ds,img)]['psnr']:.2f})", crop_patch(load_sr(ds, img, 2, "bicubic"), bx)),
        (f"$\\times 2$ MFERN ({per[('ours',2,ds,img)]['psnr']:.2f})", crop_patch(load_sr(ds, img, 2, "ours"), bx)),
        ("HR Patch", crop_patch(hr, bx)),
        (f"$\\times 3$ Bicubic ({per[('bicubic',3,ds,img)]['psnr']:.2f})", crop_patch(load_sr(ds, img, 3, "bicubic"), bx)),
        (f"$\\times 3$ MFERN ({per[('ours',3,ds,img)]['psnr']:.2f})", crop_patch(load_sr(ds, img, 3, "ours"), bx)),
        ("$\\times 4$ LR (NN)", crop_patch(lr4_nn, bx)),
        (f"$\\times 4$ Bicubic ({per[('bicubic',4,ds,img)]['psnr']:.2f})", crop_patch(load_sr(ds, img, 4, "bicubic"), bx)),
        (f"$\\times 4$ MFERN ({per[('ours',4,ds,img)]['psnr']:.2f})", crop_patch(load_sr(ds, img, 4, "ours"), bx)),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(3.5, 3.65))
    fig.subplots_adjust(wspace=0.08, hspace=0.28)
    for idx, (lab, im) in enumerate(grid_items):
        ax = axes[idx // 3, idx % 3]
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#4a525c")
            sp.set_linewidth(0.5)
        ax.set_xlabel(f"({chr(97 + idx)}) {lab}", fontsize=5.3, labelpad=2.0,
                      fontweight="bold" if idx % 3 == 2 else "normal")
    save_all(fig, "fig12_multiscale")


def make_fig13_loss_vis():
    cases = [
        ("Set14", "img_014", (160, 196, 96)),
        ("Set14", "img_005", (88, 80, 96)),
    ]
    loss_cols = [
        ("loss_l2", "$L_2$ (MSE)"),
        ("abl_hfa", "$L_1$ (MAE)"),
        ("loss_charb", "Charb."),
        ("ours", "$L_1$+FFT"),
        ("loss_lpips", "$L_1$+LPIPS"),
    ]
    fig, axes = plt.subplots(2, 7, figsize=(7.16, 2.50))
    fig.subplots_adjust(wspace=0.06, hspace=0.30)
    for r_i, (ds, img, bx) in enumerate(cases):
        hr = crop_to_scale(load_rgb(os.path.join(TEST_ROOT, ds, img + ".png")), 4)
        panels = [(f"{ds}\n{img}", overview_with_box(hr, bx)), ("HR Patch", crop_patch(hr, bx))]
        for m, mlab in loss_cols:
            sr = load_sr(ds, img, 4, m)
            p = psnr_y(sr, hr, 4)
            panels.append((f"{mlab}\n{p:.2f} dB", crop_patch(sr, bx)))
        for c_i, (lab, im) in enumerate(panels):
            ax = axes[r_i, c_i]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#4a525c")
                sp.set_linewidth(0.5)
            letter = chr(97 + r_i * 7 + c_i)
            ax.set_xlabel(f"({letter}) {lab}", fontsize=5.6, labelpad=2.2,
                          fontweight="bold" if c_i in (5, 6) else "normal")
    save_all(fig, "fig13_loss_vis")


def make_fig14_robust_vis():
    ds, img = "Set14", "img_014"
    hr = crop_to_scale(load_rgb(os.path.join(TEST_ROOT, ds, img + ".png")), 4)
    bx = (240, 110, 96)
    degs = [("blur_1.2", "Blur $\\sigma_b{=}1.2$"), ("noise_5", "Noise $\\sigma{=}5$"), ("jpeg_60", "JPEG $Q{=}60$")]
    ms = [("bicubic", "Bicubic"), ("srcnn", "SRCNN"), ("vdsr", "VDSR"),
          ("edsr", "EDSR-s"), ("rcan", "RCAN-l"), ("ours", "MFERN")]

    fig, axes = plt.subplots(3, 7, figsize=(7.16, 3.62))
    fig.subplots_adjust(wspace=0.06, hspace=0.32)
    for r_i, (dk, dlab) in enumerate(degs):
        panels = [(f"{dlab}\nHR Patch", crop_patch(hr, bx))]
        for m, mlab in ms:
            p = os.path.join(DATA_ROOT, "sr_robust", dk, f"{m}_{img}.png")
            sr = load_rgb(p)
            pv = psnr_y(sr, hr, 4)
            panels.append((f"{mlab}\n{pv:.2f} dB", crop_patch(sr, bx)))
        for c_i, (lab, im) in enumerate(panels):
            ax = axes[r_i, c_i]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#4a525c")
                sp.set_linewidth(0.5)
            letter = chr(97 + r_i * 7 + c_i)
            ax.set_xlabel(f"({letter}) {lab}", fontsize=5.5, labelpad=2.2,
                          fontweight="bold" if c_i == 6 else "normal")
    save_all(fig, "fig14_robust_vis")


def main():
    main_d, abl_d, rob_d, per_d, spec_json, logs = load_all_data()

    make_fig1_arch()
    make_fig4_convergence(logs)
    make_fig5_scale_scaling(main_d)
    make_fig7_spectrum(spec_json, abl_d)
    make_fig9_robust_eff(rob_d, main_d)
    make_scene_comparison([("Urban100", "img_092", None), ("Urban100", "img_004", None)], "fig10_urban100", per_d)
    make_scene_comparison([("Set14", "img_013", (180, 76, 96)), ("Set14", "img_005", (72, 168, 96))], "fig11_set14", per_d)
    make_fig12_multiscale(per_d)
    make_fig13_loss_vis()
    make_fig14_robust_vis()


if __name__ == "__main__":
    main()
