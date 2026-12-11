"""
difix.py - Difix3D+ style artifact cleaning for splatjs.py

Difix3D+ (NVIDIA, CVPR 2025) = Difix, a single-step diffusion model (SD-Turbo
based) that turns an artifact-ridden NOVEL-VIEW render into a clean image, used
two ways:

  1. progressive 3D distillation  - render novel views, clean them with Difix,
     add them to the training set as pseudo ground truth, keep training. The
     splats learn the cleaned appearance, so floaters / holes / smeared regions
     that no training photo constrains get pulled toward plausible content.
  2. render-time post-process     - run Difix on the final render (see
     gaussplat.RenderFixed).

This file provides the pieces; splatjs.SplatJSTrainer drives (1):

    NovelPoses()     perturbed + interpolated camera poses around the training
                     cameras, spread grows each round (the paper's "progressive"
                     schedule: start near the training views, move outward).
    DifixRefiner     lazy-loaded Difix. It is loaded for one round and UNLOADED
                     afterwards, so its ~3 GB never coexists with the trainer's
                     peak memory. fp16 by default, falls back to bf16/fp32 if
                     the output comes back degenerate, CPU-offload when free
                     VRAM is low, and retries at lower resolution on OOM.

Setup:  pip install diffusers transformers accelerate
        git clone https://github.com/nv-tlabs/Difix3D
The folder holding pipeline_difix.py (Difix3D/src) is given as codePath, resolved
against the working directory unless absolute; it is added to sys.path in-process.
Weights: nvidia/difix (single image) or nvidia/difix_ref (also takes a clean
reference training view; set difixRef=True).
"""

import gc
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- pose maths

def _RotToQuat(R):
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], np.float64)
    return q / np.linalg.norm(q)


def _QuatToRot(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _Slerp(q0, q1, a):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = math.acos(min(1.0, d))
        q = (math.sin((1 - a) * th) * q0 + math.sin(a * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


def _AxisAngle(axis, ang):
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


def NovelPoses(cams, count, rng, spread=0.35, rotDeg=2.0, maxDim=1024, interpFrac=0.5):
    """Novel camera poses around the training cameras.

    Half are interpolations between a camera and one of its 5 nearest
    neighbours (slerp + lerp), half start at a training pose; every pose then
    gets a random translation of RMS `spread` x (median nearest-camera spacing)
    and a random rotation of ~`rotDeg` degrees. Intrinsics are copied from the
    base camera and the image size is shrunk to <= maxDim with multiples of 8
    (what Difix's VAE needs), which also makes novel-view rendering cheap.
    Each pose dict has the same keys as a scene camera plus "base" (source index)."""
    N = len(cams)
    Rs = [np.asarray(c["R"], np.float64) for c in cams]
    ts = [np.asarray(c["t"], np.float64) for c in cams]
    C = np.stack([-R.T @ t for R, t in zip(Rs, ts)])
    if N > 1:
        D = np.linalg.norm(C[:, None] - C[None], axis=2)
        np.fill_diagonal(D, np.inf)
        spacing = float(np.median(D.min(1)))
        D[np.isinf(D)] = 0.0
    else:
        D, spacing = np.zeros((1, 1)), 1.0
    spacing = max(spacing, 1e-6)

    out = []
    for k in range(count):
        i = int(rng.integers(N))
        if N > 1 and rng.random() < interpFrac:
            order = np.argsort(D[i])
            order = order[order != i][:min(5, N - 1)]
            j = int(rng.choice(order))
            a = float(rng.uniform(0.25, 0.75))
            Cn = (1 - a) * C[i] + a * C[j]
            R = _QuatToRot(_Slerp(_RotToQuat(Rs[i]), _RotToQuat(Rs[j]), a))
        else:
            Cn, R = C[i].copy(), Rs[i]
        Cn = Cn + rng.normal(size=3) * (spread * spacing / math.sqrt(3.0))
        axis = rng.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-9)
        R = _AxisAngle(axis, math.radians(abs(rng.normal()) * rotDeg)) @ R
        t = -R @ Cn

        c = cams[i]
        W, H = int(c["w"]), int(c["h"])
        s = min(1.0, maxDim / max(W, H))
        w2, h2 = max(8, int(round(W * s / 8)) * 8), max(8, int(round(H * s / 8)) * 8)
        out.append(dict(R=R, t=t, fx=c["fx"] * w2 / W, fy=c["fy"] * h2 / H,
                        cx=c["cx"] * w2 / W, cy=c["cy"] * h2 / H, w=w2, h=h2,
                        name=f"novel_{k}", base=i))
    return out


# --------------------------------------------------------------------------- pipeline code

def _LoadPipelineClass(codePath):
    src = Path(codePath).expanduser().resolve()
    if not (src / "pipeline_difix.py").exists():
        raise FileNotFoundError(f"pipeline_difix.py not found in {src} (set difixPath)")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    from Difix3D.src.pipeline_difix import DifixPipeline
    return DifixPipeline


# --------------------------------------------------------------------------- Difix

class DifixRefiner:
    """Lazy, unloadable Difix. Fix(img (H,W,3) float 0..1, ref=None) -> (H,W,3) float 0..1.
    fixFn(img, ref) may be supplied to replace the model (tests)."""

    def __init__(self, model="nvidia/difix", useRef=False, device="cuda", offload="auto",
                 prompt="remove degradation", timestep=199, fixFn=None, codePath="Difix3D/src"):
        self.model, self.useRef = model, useRef
        self.device = torch.device(device)
        self.offload = offload
        self.prompt, self.timestep = prompt, timestep
        self.fixFn = fixFn
        self.codePath = codePath
        self.pipe = None
        self.dtypes = [torch.float16, torch.bfloat16, torch.float32]
        self.dtypeIdx = 0

    # ---- lifecycle
    def Load(self):
        if self.fixFn is not None or self.pipe is not None:
            return
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self._Build()

    def _Build(self):
        cls = _LoadPipelineClass(self.codePath)
        dtype = self.dtypes[self.dtypeIdx]
        pipe = cls.from_pretrained(self.model, trust_remote_code=True, torch_dtype=dtype)

        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            lowVram = self.offload == "model" or (self.offload == "auto" and free < 6.0e9)
        else:
            lowVram = False
        if lowVram:
            try:
                pipe.enable_model_cpu_offload()   # one component on the GPU at a time
                print(f"Difix: {self.model} ({str(dtype).split('.')[-1]}, model CPU offload)")
            except Exception as e:
                print(f"Difix: CPU offload unavailable ({e}); loading fully on the GPU")
                pipe.to(self.device)
        else:
            pipe.to(self.device)
            print(f"Difix: {self.model} ({str(dtype).split('.')[-1]})")
        # NB: no VAE tiling - Difix's decoder consumes encoder skip activations,
        # which diffusers' tiled path does not carry. maxDim keeps the VAE cheap instead.
        self.pipe = pipe

    def Unload(self):
        self.pipe = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- inference
    @staticmethod
    def _ToPil(img):
        from PIL import Image
        arr = (img.clamp(0, 1) * 255.0).round().byte().cpu().numpy()
        return Image.fromarray(arr)

    def _Run(self, img, ref):
        kw = dict(image=self._ToPil(img), num_inference_steps=1,
                  timesteps=[self.timestep], guidance_scale=0.0)
        if self.useRef and ref is not None:
            if ref.shape[:2] != img.shape[:2]:
                ref = F.interpolate(ref.permute(2, 0, 1)[None], img.shape[:2], mode="bilinear",
                                    align_corners=False)[0].permute(1, 2, 0)
            kw["ref_image"] = self._ToPil(ref)
        out = self.pipe(self.prompt, **kw).images[0]
        arr = np.asarray(out.convert("RGB"), dtype=np.uint8).copy()
        res = torch.from_numpy(arr).to(img.device).float().div_(255.0)
        if res.shape[:2] != img.shape[:2]:
            res = F.interpolate(res.permute(2, 0, 1)[None], img.shape[:2], mode="bilinear",
                                align_corners=False)[0].permute(1, 2, 0)
        return res

    @staticmethod
    def _Degenerate(src, out):
        # fp16 overflow in a VAE shows up as black / flat output
        return bool(out.std() < 1e-3 and src.std() > 2e-2) or not bool(torch.isfinite(out).all())

    @torch.no_grad()
    def Fix(self, img, ref=None):
        if self.fixFn is not None:
            return self.fixFn(img, ref)
        self.Load()
        H, W = img.shape[:2]
        scale = 1.0
        for _ in range(5):
            try:
                if scale == 1.0:
                    x, r = img, ref
                else:
                    h = max(8, int(round(H * scale / 8)) * 8)
                    w = max(8, int(round(W * scale / 8)) * 8)
                    rs = lambda a: F.interpolate(a.permute(2, 0, 1)[None], (h, w), mode="bilinear",
                                                 align_corners=False)[0].permute(1, 2, 0)
                    x, r = rs(img), (rs(ref) if ref is not None else None)
                out = self._Run(x, r)
                if self._Degenerate(x, out):
                    if self.dtypeIdx + 1 >= len(self.dtypes):
                        raise RuntimeError("Difix output is degenerate in every precision")
                    self.dtypeIdx += 1
                    print(f"Difix: degenerate output, retrying in "
                          f"{str(self.dtypes[self.dtypeIdx]).split('.')[-1]}")
                    self.Unload()
                    self._Build()
                    continue
                if scale != 1.0:
                    out = F.interpolate(out.permute(2, 0, 1)[None], (H, W), mode="bilinear",
                                        align_corners=False)[0].permute(1, 2, 0)
                return out.clamp_(0, 1)
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                scale *= 0.75
                print(f"Difix: out of memory, retrying at {scale:.2f}x resolution")
        raise RuntimeError("Difix ran out of memory even at reduced resolution")