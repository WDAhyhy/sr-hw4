import glob
import io
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

RGB_MEAN = (0.4488, 0.4371, 0.4040)


def list_images(folder):
    files = []
    for ext in ("png", "jpg", "jpeg", "bmp"):
        files += glob.glob(os.path.join(folder, "*." + ext))
        files += glob.glob(os.path.join(folder, "*." + ext.upper()))
    return sorted(set(files))


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def crop_to_scale(img, scale):
    h, w = img.shape[:2]
    return img[: h - h % scale, : w - w % scale]


def downscale(img, scale):
    h, w = img.shape[:2]
    return np.array(Image.fromarray(img).resize((w // scale, h // scale), Image.BICUBIC))


def gaussian_blur_rgb(img, sigma):
    r = max(int(math.ceil(3 * sigma)), 1)
    xs = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-(xs ** 2) / (2 * sigma * sigma))
    k /= k.sum()
    kt = torch.from_numpy(k).float()
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
    x = F.pad(x, (r, r, r, r), mode="reflect")
    kh = kt.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    kw = kt.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    x = F.conv2d(F.conv2d(x, kh, groups=3), kw, groups=3)
    return x[0].clamp(0, 255).round().byte().permute(1, 2, 0).numpy()


def degrade_lr(hr, scale, noise_sigma=0.0, blur_sigma=0.0, jpeg_q=0, seed=0):
    src = gaussian_blur_rgb(hr, blur_sigma) if blur_sigma > 0 else hr
    lr = downscale(src, scale)
    if noise_sigma > 0:
        rng = np.random.RandomState(seed)
        lr = np.clip(lr.astype(np.float64) + rng.normal(0.0, noise_sigma, lr.shape), 0, 255).round().astype(np.uint8)
    if jpeg_q > 0:
        buf = io.BytesIO()
        Image.fromarray(lr).save(buf, format="JPEG", quality=int(jpeg_q))
        buf.seek(0)
        lr = np.array(Image.open(buf).convert("RGB"))
    return lr


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255.0)


def to_uint8(t):
    t = t.detach().clamp(0, 1).mul(255.0).round().byte().cpu()
    return t.permute(1, 2, 0).numpy()


_weight_cache = {}


def bicubic_matrix(n_in, n_out, a=-0.5, device="cpu"):
    key = (n_in, n_out, a, str(device))
    if key in _weight_cache:
        return _weight_cache[key]
    scale = n_out / n_in
    x = (torch.arange(n_out, dtype=torch.float64) + 0.5) / scale - 0.5
    x0 = torch.floor(x)
    W = torch.zeros(n_out, n_in, dtype=torch.float64)
    for k in range(-1, 3):
        idx = x0 + k
        d = (x - idx).abs()
        w = torch.where(
            d <= 1,
            (a + 2) * d ** 3 - (a + 3) * d ** 2 + 1,
            torch.where(d < 2, a * d ** 3 - 5 * a * d ** 2 + 8 * a * d - 4 * a, torch.zeros_like(d)),
        )
        idx = idx.clamp(0, n_in - 1).long()
        W.index_put_((torch.arange(n_out), idx), w, accumulate=True)
    W = W.float().to(device)
    _weight_cache[key] = W
    return W


def bicubic_up(x, scale):
    xf = x.float()
    h, w = xf.shape[-2:]
    Wh = bicubic_matrix(h, h * scale, device=xf.device)
    Ww = bicubic_matrix(w, w * scale, device=xf.device)
    return torch.matmul(torch.matmul(Wh, xf), Ww.t()).to(x.dtype)


def nearest_up(x, scale):
    return F.interpolate(x, scale_factor=scale, mode="nearest")


def bilinear_up(x, scale):
    return F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)


def rgb_to_y(img):
    img = img.astype(np.float64)
    return (65.481 * img[..., 0] + 128.553 * img[..., 1] + 24.966 * img[..., 2]) / 255.0 + 16.0


def psnr_y(a, b, shave):
    ya, yb = rgb_to_y(a), rgb_to_y(b)
    if shave > 0:
        ya, yb = ya[shave:-shave, shave:-shave], yb[shave:-shave, shave:-shave]
    mse = np.mean((ya - yb) ** 2)
    if mse == 0:
        return 100.0
    return 10 * math.log10(255.0 ** 2 / mse)


def ssim_y(a, b, shave):
    from skimage.metrics import structural_similarity
    ya, yb = rgb_to_y(a), rgb_to_y(b)
    if shave > 0:
        ya, yb = ya[shave:-shave, shave:-shave], yb[shave:-shave, shave:-shave]
    return structural_similarity(
        ya, yb, data_range=255.0, gaussian_weights=True, sigma=1.5,
        use_sample_covariance=False, win_size=11,
    )


def radial_spec_error(sr, hr, n_bins=32):
    ys, yh = rgb_to_y(sr), rgb_to_y(hr)
    diff = np.abs(np.fft.fftshift(np.fft.fft2(ys - yh))) / ys.size
    h, w = ys.shape
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt(((yy - cy) / (h / 2.0)) ** 2 + ((xx - cx) / (w / 2.0)) ** 2)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    prof = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        m = (rr >= edges[i]) & (rr < edges[i + 1])
        prof[i] = diff[m].mean() if np.any(m) else 0.0
    low = float(diff[rr < 0.25].mean())
    mid = float(diff[(rr >= 0.25) & (rr < 0.6)].mean())
    high = float(diff[(rr >= 0.6) & (rr <= 1.0)].mean())
    return prof, (low, mid, high)


class LPIPSMeter:
    def __init__(self, device, net="alex"):
        import lpips
        self.net = lpips.LPIPS(net=net, verbose=False).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, a, b):
        ta = to_tensor(a).unsqueeze(0).to(self.device) * 2 - 1
        tb = to_tensor(b).unsqueeze(0).to(self.device) * 2 - 1
        return float(self.net(ta, tb).item())


class SRCNN(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 9, padding=4), nn.ReLU(True),
            nn.Conv2d(64, 32, 1), nn.ReLU(True),
            nn.Conv2d(32, 3, 5, padding=2),
        )

    def forward(self, x):
        up = bicubic_up(x, self.scale)
        return up + self.net(up)


class FSRCNN(nn.Module):
    def __init__(self, scale, d=56, s=12, m=4):
        super().__init__()
        self.scale = scale
        layers = [nn.Conv2d(3, d, 5, padding=2), nn.PReLU(d), nn.Conv2d(d, s, 1), nn.PReLU(s)]
        for _ in range(m):
            layers += [nn.Conv2d(s, s, 3, padding=1), nn.PReLU(s)]
        layers += [nn.Conv2d(s, d, 1), nn.PReLU(d)]
        self.body = nn.Sequential(*layers)
        self.deconv = nn.ConvTranspose2d(d, 3, 9, stride=scale, padding=4, output_padding=scale - 1)

    def forward(self, x):
        return bicubic_up(x, self.scale) + self.deconv(self.body(x))


class ESPCN(nn.Module):
    def __init__(self, scale, c=64):
        super().__init__()
        self.scale = scale
        self.net = nn.Sequential(
            nn.Conv2d(3, c, 5, padding=2), nn.ReLU(True),
            nn.Conv2d(c, c // 2, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(c // 2, 3 * scale * scale, 3, padding=1),
            nn.PixelShuffle(scale),
        )

    def forward(self, x):
        return bicubic_up(x, self.scale) + self.net(x)


class VDSR(nn.Module):
    def __init__(self, scale, n_layers=16, c=64):
        super().__init__()
        self.scale = scale
        layers = [nn.Conv2d(3, c, 3, padding=1), nn.ReLU(True)]
        for _ in range(n_layers - 2):
            layers += [nn.Conv2d(c, c, 3, padding=1), nn.ReLU(True)]
        layers.append(nn.Conv2d(c, 3, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        up = bicubic_up(x, self.scale)
        return up + self.net(up)


class SELayer(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, c // r, 1), nn.ReLU(True),
            nn.Conv2d(c // r, c, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ContrastChannelAttention(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(c, c // r, 1), nn.ReLU(True),
            nn.Conv2d(c // r, c, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        xf = x.float()
        mean = xf.mean(dim=(-2, -1), keepdim=True)
        std = (xf.var(dim=(-2, -1), keepdim=True, unbiased=False) + 1e-6).sqrt()
        w = self.fc((mean + std).to(x.dtype))
        return x * w


class Upsampler(nn.Sequential):
    def __init__(self, scale, c):
        layers = []
        if scale in (2, 4):
            for _ in range(int(math.log2(scale))):
                layers += [nn.Conv2d(c, 4 * c, 3, padding=1), nn.PixelShuffle(2)]
        elif scale == 3:
            layers += [nn.Conv2d(c, 9 * c, 3, padding=1), nn.PixelShuffle(3)]
        super().__init__(*layers)


class RCAB(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(True),
            nn.Conv2d(c, c, 3, padding=1), SELayer(c, 16),
        )

    def forward(self, x):
        return x + self.body(x)


class ResidualGroup(nn.Module):
    def __init__(self, c, n_rcab=4):
        super().__init__()
        self.body = nn.Sequential(*[RCAB(c) for _ in range(n_rcab)], nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class RCAN(nn.Module):
    def __init__(self, scale, n_groups=2, n_rcab=4, c=64):
        super().__init__()
        self.register_buffer("mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1))
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.body = nn.Sequential(*[ResidualGroup(c, n_rcab) for _ in range(n_groups)], nn.Conv2d(c, c, 3, padding=1))
        self.up = Upsampler(scale, c)
        self.tail = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x):
        x = x - self.mean
        h = self.head(x)
        h = h + self.body(h)
        return self.tail(self.up(h)) + self.mean


class NaiveSplitBlock(nn.Module):
    def __init__(self, c, res_scale=0.1):
        super().__init__()
        self.b1 = nn.Conv2d(c, c // 2, 3, padding=1)
        self.b2 = nn.Conv2d(c, c // 2, 3, padding=2, dilation=2)
        self.fuse = nn.Conv2d(c, c, 1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.ca = SELayer(c, 16)
        self.res_scale = res_scale

    def forward(self, x):
        u = F.relu(self.fuse(torch.cat([self.b1(x), self.b2(x)], 1)), inplace=True)
        return x + self.ca(self.conv2(u)) * self.res_scale


class NaiveEDSR(nn.Module):
    def __init__(self, scale, n_blocks=8, c=64):
        super().__init__()
        self.register_buffer("mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1))
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.body = nn.Sequential(*[NaiveSplitBlock(c) for _ in range(n_blocks)], nn.Conv2d(c, c, 3, padding=1))
        self.up = Upsampler(scale, c)
        self.tail = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x):
        x = x - self.mean
        h = self.head(x)
        h = h + self.body(h)
        return self.tail(self.up(h)) + self.mean


class MFERNBlock(nn.Module):
    def __init__(self, c, use_mshf=True, use_cca=True, res_scale=1.0):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)
        self.use_mshf = use_mshf
        self.use_cca = use_cca
        self.res_scale = res_scale
        if use_mshf:
            self.dw5 = nn.Conv2d(c, c, 5, padding=2, groups=c)
            self.dw3d2 = nn.Conv2d(c, c, 3, padding=2, dilation=2, groups=c)
            self.ms_pw = nn.Conv2d(c, c, 1)
            self.hf_pw = nn.Conv2d(c, c, 1)
        if use_cca:
            self.cca = ContrastChannelAttention(c, 8)

    def forward(self, x):
        u = F.relu(self.conv1(x), inplace=True)
        out = self.conv2(u)
        if self.use_mshf:
            ctx = self.ms_pw(self.dw5(u) + self.dw3d2(u))
            hf = x - F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
            out = out + ctx + self.hf_pw(hf)
        if self.use_cca:
            out = self.cca(out)
        return x + out * self.res_scale


class MFERN(nn.Module):
    def __init__(self, scale, n_blocks=8, c=64, use_skip=True, use_mshf=True, use_cca=True, use_hfa=True, res_scale=1.0):
        super().__init__()
        self.scale = scale
        self.use_skip = use_skip
        self.use_hfa = use_hfa
        self.register_buffer("mean", torch.tensor(RGB_MEAN).view(1, 3, 1, 1))
        self.head = nn.Conv2d(3, c, 3, padding=1)
        self.blocks = nn.ModuleList([MFERNBlock(c, use_mshf, use_cca, res_scale) for _ in range(n_blocks)])
        if use_hfa:
            self.hfa = nn.Conv2d(n_blocks * c, c, 1)
        self.body_tail = nn.Conv2d(c, c, 3, padding=1)
        self.up = Upsampler(scale, c)
        self.tail = nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, x):
        h0 = self.head(x - self.mean)
        h = h0
        feats = []
        for blk in self.blocks:
            h = blk(h)
            feats.append(h)
        fused = self.hfa(torch.cat(feats, dim=1)) if self.use_hfa else feats[-1]
        body_out = h0 + self.body_tail(fused)
        out = self.tail(self.up(body_out))
        if self.use_skip:
            return bicubic_up(x, self.scale) + out
        return out + self.mean


MFERN_PRESETS = {
    "edsr": dict(use_skip=False, use_mshf=False, use_cca=False, use_hfa=False, res_scale=0.1),
    "abl_skip": dict(use_skip=True, use_mshf=False, use_cca=False, use_hfa=False, res_scale=1.0),
    "abl_mshf": dict(use_skip=True, use_mshf=True, use_cca=False, use_hfa=False, res_scale=1.0),
    "abl_cca": dict(use_skip=True, use_mshf=True, use_cca=True, use_hfa=False, res_scale=1.0),
    "abl_hfa": dict(use_skip=True, use_mshf=True, use_cca=True, use_hfa=True, res_scale=1.0),
    "ours": dict(use_skip=True, use_mshf=True, use_cca=True, use_hfa=True, res_scale=1.0),
}


def resolve_arch(name):
    if name in ("loss_l2", "loss_charb", "loss_lpips"):
        return "ours"
    return name


def build_model(name, scale, n_blocks=8, feats=64):
    arch = resolve_arch(name)
    if arch == "srcnn":
        return SRCNN(scale)
    if arch == "fsrcnn":
        return FSRCNN(scale)
    if arch == "espcn":
        return ESPCN(scale, feats)
    if arch == "vdsr":
        return VDSR(scale, 16, feats)
    if arch == "rcan":
        return RCAN(scale, max(n_blocks // 4, 1), 4, feats)
    if arch == "abl_naive":
        return NaiveEDSR(scale, n_blocks, feats)
    return MFERN(scale, n_blocks, feats, **MFERN_PRESETS[arch])


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(model, lr_h, lr_w, device="cpu"):
    total = [0]

    def hook(m, inp, out):
        k = m.kernel_size[0] * m.kernel_size[1]
        if isinstance(m, nn.ConvTranspose2d):
            ih, iw = inp[0].shape[2], inp[0].shape[3]
            total[0] += ih * iw * m.in_channels * (m.out_channels // m.groups) * k
        else:
            total[0] += out.shape[2] * out.shape[3] * m.out_channels * (m.in_channels // m.groups) * k

    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d))]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, lr_h, lr_w, device=device))
    model.train(was_training)
    for h in handles:
        h.remove()
    return total[0]


@torch.no_grad()
def measure_vram_mb(model, lr_h, lr_w, device):
    if device != "cuda":
        return 0.0
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    x = torch.zeros(1, 3, lr_h, lr_w, device=device)
    _ = model(x)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    return float(max(peak, 0) / (1024.0 * 1024.0))


class AlignedPatchDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, scale, lr_patch, length):
        self.pairs = pairs
        self.scale = scale
        self.lr_patch = lr_patch
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        lr_full, hr_full = random.choice(self.pairs)
        lp = self.lr_patch
        s = self.scale
        lh, lw = lr_full.shape[:2]
        ly = random.randint(0, lh - lp)
        lx = random.randint(0, lw - lp)
        lr = lr_full[ly:ly + lp, lx:lx + lp]
        hr = hr_full[ly * s:(ly + lp) * s, lx * s:(lx + lp) * s]
        if random.random() < 0.5:
            lr, hr = lr[:, ::-1], hr[:, ::-1]
        if random.random() < 0.5:
            lr, hr = lr[::-1], hr[::-1]
        if random.random() < 0.5:
            lr, hr = lr.transpose(1, 0, 2), hr.transpose(1, 0, 2)
        return to_tensor(lr), to_tensor(hr)


@torch.no_grad()
def super_resolve(model, lr_img, device):
    x = to_tensor(lr_img).unsqueeze(0).to(device)
    return model(x)[0]


@torch.no_grad()
def evaluate_folder(model_fn, folder, scale, device, lpips_alex=None, lpips_vgg=None,
                    max_images=None, save_dir=None, max_side=None,
                    noise_sigma=0.0, blur_sigma=0.0, jpeg_q=0, collect_spec=False):
    rows = []
    specs = []
    files = list_images(folder)
    if max_images:
        files = files[:max_images]
    for idx, f in enumerate(files):
        hr = load_rgb(f)
        if max_side:
            h, w = hr.shape[:2]
            y0, x0 = max((h - max_side) // 2, 0), max((w - max_side) // 2, 0)
            hr = hr[y0:y0 + max_side, x0:x0 + max_side]
        hr = crop_to_scale(hr, scale)
        lr = degrade_lr(hr, scale, noise_sigma=noise_sigma, blur_sigma=blur_sigma, jpeg_q=jpeg_q, seed=1000 + idx)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        sr_t = model_fn(lr)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sr = to_uint8(sr_t)
        name = os.path.splitext(os.path.basename(f))[0]
        row = dict(image=name, psnr=psnr_y(sr, hr, scale), ssim=ssim_y(sr, hr, scale), time_ms=dt * 1000)
        if lpips_alex is not None:
            row["lpips"] = lpips_alex(sr, hr)
        if lpips_vgg is not None:
            row["lpips_vgg"] = lpips_vgg(sr, hr)
        if collect_spec:
            prof, (el, em, eh) = radial_spec_error(sr, hr)
            specs.append(prof)
            row["spec_low"] = el
            row["spec_mid"] = em
            row["spec_high"] = eh
        rows.append(row)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            Image.fromarray(sr).save(os.path.join(save_dir, name + ".png"))
    if collect_spec:
        return rows, (np.mean(specs, axis=0).tolist() if specs else [])
    return rows
