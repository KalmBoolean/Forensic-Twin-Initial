"""
depthprior.py - monocular depth prior (Depth Anything V2) for splatjs.py

Depth Anything V2 predicts RELATIVE inverse depth (disparity) with an unknown
per-image scale and shift. COLMAP's sparse points give metric-consistent
inverse depth at a few hundred pixels per image. So per training image:

    1. run DAv2 once (fp16, one image at a time, then the model is freed -
       it never shares VRAM with the trainer),
    2. fit  invZ_colmap ~= a * disparity + b  on the sparse points seen by that
       image (trimmed least squares, so bad tracks / DAv2 mistakes drop out),
    3. reject images where the fit is poor (low correlation, a <= 0, ...),
    4. store target = (a*disparity + b) / median, a validity mask (depth
       discontinuities and extrapolated pixels removed), at <= depthMaxDim px.

The trainer (splatjs.SplatJSTrainer) then adds an L1-style loss between the
rasteriser's inverse depth and this target. Same idea as the depth
regularisation in graphdeco's 3DGS / Hierarchical-3DGS, but with a stronger
prior (DAv2), a robust fit, edge masking and a probe that checks the
rasteriser really returns differentiable depth.

Predictions are cached to <scene>/depth_cache so reruns skip the model.
"""

import gc
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


FALLBACK_MODELS = (
    "depth-anything/Depth-Anything-V2-Base-hf",
    "depth-anything/Depth-Anything-V2-Small-hf",
)


def _Multiple(x, m):
    return max(m, int(round(x / m)) * m)


def _Safe(name):
    return str(name).replace("/", "__").replace("\\", "__")


# --------------------------------------------------------------------------- predictor

class DAv2Predictor:
    """Depth Anything V2 through transformers.
    __call__(uint8 HxWx3 tensor) -> (h, w) float32 relative disparity, bigger = closer."""

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, modelName, device="cuda", inputSize=700, flipTTA=True):
        from transformers import AutoModelForDepthEstimation

        self.device = torch.device(device)
        self.inputSize = int(inputSize)
        self.flipTTA = flipTTA
        self.model = None
        last = None
        for name in dict.fromkeys((modelName,) + FALLBACK_MODELS):
            try:
                self.model = AutoModelForDepthEstimation.from_pretrained(
                    name, torch_dtype=torch.float16).to(self.device).eval()
                self.name = name
                break
            except Exception as e:  # OOM, missing weights, offline ...
                last = e
                print(f"depth model {name} failed to load ({type(e).__name__}: {e})")
                self.model = None
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
        if self.model is None:
            raise RuntimeError(f"no Depth Anything V2 model could be loaded: {last}")
        self.mean = torch.tensor(self.MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(self.STD, device=self.device).view(1, 3, 1, 1)
        print(f"depth prior model: {self.name}")

    @torch.no_grad()
    def __call__(self, img):
        x = img.to(self.device).permute(2, 0, 1).float().div_(255.0)[None]
        H, W = x.shape[-2:]
        s = self.inputSize / max(H, W)
        ih, iw = _Multiple(H * s, 14), _Multiple(W * s, 14)   # ViT patch size 14
        x = F.interpolate(x, (ih, iw), mode="bicubic", align_corners=False,
                          antialias=s < 1.0).clamp_(0, 1)
        x = ((x - self.mean) / self.std).half()
        pred = self.model(pixel_values=x).predicted_depth.float()
        if pred.dim() == 2:
            pred = pred[None]
        if self.flipTTA:
            pf = self.model(pixel_values=x.flip(-1)).predicted_depth.float()
            if pf.dim() == 2:
                pf = pf[None]
            pred = 0.5 * (pred + pf.flip(-1))
        return pred[0]

    def Release(self):
        self.model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- fitting

def FitAffine(d, y, keep=0.8, iters=4, minKeep=8):
    """Trimmed least squares  y ~= a*d + b  (keeps the best `keep` fraction each
    pass, so outlier tracks and wrong DAv2 regions cannot drag the fit).
    Returns (a, b, pearson r on the inliers, inlier count)."""
    d = np.asarray(d, np.float64)
    y = np.asarray(y, np.float64)
    n = len(d)
    idx = np.ones(n, bool)
    a = b = 0.0
    for _ in range(iters):
        A = np.stack([d[idx], np.ones(int(idx.sum()))], 1)
        (a, b), *_ = np.linalg.lstsq(A, y[idx], rcond=None)
        res = np.abs(a * d + b - y)
        k = min(n - 1, max(minKeep, int(n * keep)) - 1)
        thr = np.partition(res, k)[k]
        new = res <= thr
        if new.sum() < minKeep:
            break
        idx = new
    A = np.stack([d[idx], np.ones(int(idx.sum()))], 1)
    (a, b), *_ = np.linalg.lstsq(A, y[idx], rcond=None)
    if idx.sum() > 2 and d[idx].std() > 1e-9 and y[idx].std() > 1e-12:
        r = float(np.corrcoef(d[idx], y[idx])[0, 1])
    else:
        r = 0.0
    return float(a), float(b), r, int(idx.sum())


def _Sample(pred, uv, W, H):
    """Bilinear sample of pred (h,w) at pixel coords uv (M,2) of a WxH image."""
    gx = torch.as_tensor(uv[:, 0] / W * 2 - 1, dtype=torch.float32, device=pred.device)
    gy = torch.as_tensor(uv[:, 1] / H * 2 - 1, dtype=torch.float32, device=pred.device)
    grid = torch.stack([gx, gy], 1).view(1, 1, -1, 2)
    out = F.grid_sample(pred[None, None], grid, mode="bilinear",
                        padding_mode="border", align_corners=False)
    return out[0, 0, 0].cpu().numpy()


def FitPrior(pred, cam, cfg):
    """pred: (h,w) relative disparity on any device. Returns a prior dict or None."""
    uv, z = cam["sparse"]
    W, H = cam["w"], cam["h"]
    d = _Sample(pred, uv, W, H)
    a, b, r, k = FitAffine(d, 1.0 / np.maximum(z, 1e-9))
    if k < cfg.depthMinPoints or not (a > 0) or r < cfg.depthMinCorr:
        return None, dict(a=a, b=b, corr=r, k=k)

    t = a * pred + b                         # inverse depth in COLMAP units
    valid = t > 0                            # pixels the fit extrapolates below 0 are unusable
    if float(valid.float().mean()) < 0.3:
        return None, dict(a=a, b=b, corr=r, k=k)
    t = t.clamp_min(0.0)
    norm = float(t[valid].median())
    if not norm > 0:
        return None, dict(a=a, b=b, corr=r, k=k)
    tn = t / norm                            # scale-free: loss weight independent of scene scale

    # depth discontinuities: DAv2 edges are soft and a pixel-wise L1 there pulls the
    # wrong way, so the sharpest depth_edge_quantile of gradients is masked out
    gx = torch.zeros_like(tn)
    gy = torch.zeros_like(tn)
    gx[:, 1:] = (tn[:, 1:] - tn[:, :-1]).abs()
    gy[1:, :] = (tn[1:, :] - tn[:-1, :]).abs()
    g = torch.maximum(gx, gy)
    thr = torch.quantile(g[valid].float(), cfg.depthEdgeQuantile) if cfg.depthEdgeQuantile < 1 \
        else g.max()
    mask = valid & (g <= thr)

    return dict(target=tn.half().cpu(), mask=mask.to(torch.uint8).cpu(), norm=norm,
                corr=r, a=a, b=b, k=k), None


# --------------------------------------------------------------------------- entry point

def BuildDepthPriors(scene, cfg, device="cuda", cacheDir=None, predictor=None):
    """One prior (or None) per camera in scene["cams"]. `predictor` may be any
    callable uint8 HxWx3 tensor -> (h,w) disparity (used by tests); otherwise
    Depth Anything V2 is loaded and freed again before returning."""
    cams, images = scene["cams"], scene["images"]
    own = predictor is None
    if own:
        predictor = DAv2Predictor(cfg.depthModel, device, cfg.depthInputSize, cfg.depthFlipTTA)
        tag = f"{predictor.name.replace('/', '_')}_{cfg.depthInputSize}_{int(cfg.depthFlipTTA)}"
    else:
        tag = "custom"
    cache = None
    if cacheDir is not None and cfg.depthCache and own:
        cache = Path(cacheDir) / f"{tag}_{cfg.depthMaxDim}"
        cache.mkdir(parents=True, exist_ok=True)

    dev = torch.device(device)
    priors, rejected = [], []
    try:
        for i, (c, im) in enumerate(zip(cams, images)):
            sp = c.get("sparse")
            if sp is None or len(sp[1]) < cfg.depthMinPoints:
                priors.append(None)
                rejected.append((c["name"], "too few sparse points"))
                continue
            W, H = c["w"], c["h"]
            s = min(1.0, cfg.depthMaxDim / max(W, H))
            sw, sh = max(8, int(round(W * s))), max(8, int(round(H * s)))

            pred = None
            cfile = cache / (_Safe(c["name"]) + ".npy") if cache is not None else None
            if cfile is not None and cfile.exists():
                arr = np.load(cfile)
                if arr.shape == (sh, sw):
                    pred = torch.from_numpy(arr.astype(np.float32)).to(dev)
            if pred is None:
                p = predictor(im)
                pred = F.interpolate(p[None, None], (sh, sw), mode="bilinear",
                                     align_corners=False)[0, 0].to(dev)
                if cfile is not None:
                    np.save(cfile, pred.half().cpu().numpy())

            prior, why = FitPrior(pred, c, cfg)
            priors.append(prior)
            if prior is None:
                rejected.append((c["name"], f"poor fit (corr {why['corr']:.2f}, a {why['a']:.3g}, "
                                            f"{why['k']} pts)"))
            if (i + 1) % 25 == 0:
                print(f"depth prior {i + 1}/{len(cams)}")
    finally:
        if own:
            predictor.Release()

    good = [p for p in priors if p is not None]
    if good:
        print(f"depth prior: {len(good)}/{len(cams)} cameras usable, "
              f"mean fit correlation {np.mean([p['corr'] for p in good]):.3f}")
    for name, why in rejected[:5]:
        print(f"  no depth prior for {name}: {why}")
    if len(rejected) > 5:
        print(f"  ... and {len(rejected) - 5} more")
    return priors
