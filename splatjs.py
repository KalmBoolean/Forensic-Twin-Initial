"""
splatjs.py - PyTorch port of the Splat.js Gaussian-splat trainer.

Ported from splat.js-main/src (default desktop recipe = engine v1 + the app's
"MCMC set": growRate 0.05, mcmcNoise, scaleReg 0.01, moveCap 0.25, shLr 3e-4,
refineEvery 500):

    Splat.js                                   here
    -----------------------------------------  ----------------------------------
    gs/init.js  initGaussians()                InitGaussians()
    session.js  seed()  (clone count law)      SeedGaussians()
    gs/trainer.js  setup() hyperparameters     SplatJSConfig / SplatJSTrainer.__init__
    gs/trainer.js  stepOnce()                  SplatJSTrainer.Step()
    gs/shaders.js  ADAM_SRC (regs, Langevin)   SplatJSTrainer._Adam() / _Noise()
    gs/trainer.js  _refineLegacy()             SplatJSTrainer._Refine()
    io/ply.js  bakeOpacityCompensation +       SplatJSTrainer.ExportPLY()
               gaussiansToPly

The key difference from densify-and-prune: NOTHING is ever deleted during
training. A splat whose opacity falls below deadThr (0.02) is RELOCATED onto a
healthy donor (opacity > 0.4), and every refine GROWS the model by growRate
(70 % by splitting the largest donors). The count only goes up, to the cap.
Fully transparent splats (alpha < 1/255) are dropped only at export.

Rasterization uses the CUDA diff_gaussian_rasterization you already have
(same call as gaussplat.Render). Colour is evaluated here in PyTorch with
Splat.js's v1 colour model:  c = max(0, sigmoid(dcLogit) + sum_k sh_k Y_k(dir)),
passed in as colors_precomp, so the export is the standard INRIA layout:
f_dc = (sigmoid(logit) - 0.5) / C0, f_rest = sh coefficients.

Deviations from the JS (no WebGPU equivalent, or deliberate):
  * Mip opacity compensation uses the CUDA rasterizer's antialiasing mode
    (dilation 0.3 px^2) instead of Splat.js's 0.1; the export bake uses the
    same 0.3, so the PLY renders right with antialiasing=False (gaussplat.Render).
  * The splat cap never truncates the seed (Splat.js silently drops the tail
    of the seed when seed > cap; here cap = max(cap, seed)).
  * Seed points are shuffled before cloning, so when the 600k init limit
    bites, the dropped points are spread uniformly rather than one region.
  * Within one refine, splits are applied before clones (JS interleaves
    them in random order).

Additions on top of the Splat.js recipe (everything above is unchanged and is
exactly what runs when depthReg=False and difix=False):
  * depthReg  - Depth Anything V2 depth prior (depthprior.py): an L1-style loss
                between the rasteriser's inverse depth and a per-image prior
                fitted to the COLMAP scale, decayed over training.
  * difix     - Difix3D+ progressive distillation (difix.py): a few rounds of
                novel-view render -> Difix clean-up -> pseudo ground truth that
                is mixed into training. Difix is loaded for each round only.
                Rounds are VRAM-capped (difixVramCap): 1 on <5 GiB cards,
                2 on <9 GiB cards, difixRounds otherwise.
  * 2DGS hook - _Rasterize stashes render auxiliaries in self._lastAux and
                Step() adds self._GeomLoss(aux, numel) to the regularisers.
                Both are no-ops for plain 3D Splat.js; splat2d.SplatJS2DTrainer
                overrides them with the 2D Gaussian Splatting ray-splat
                renderer and its depth-distortion / normal-consistency losses.
"""

import math
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch


from gaussian_splatting.diff_gaussian_rasterization import (
        GaussianRasterizationSettings,
        GaussianRasterizer,
    )


try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
         -1.0925484305920792, 0.5462742152960396)
SH_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
         0.3731763325901154, -0.4570457994644658, 1.445305721320277,
         -0.5900435899266435)


def _logit(p):
    return math.log(p / (1.0 - p))


def ShRestCoefs(deg):
    return (deg + 1) ** 2 - 1


# --------------------------------------------------------------------------- config

@dataclass
class SplatJSConfig:
    maxIters: int = 30000            # schedule horizon (Splat.js session default 60000)
    shDeg: int = 3                   # Splat.js default 3; gaussplat passes its sh_degree

    # learning rates (gs/trainer.js setup(), engine v1)
    posLrScale: float = 1.0          # position lr = 3e-4 * sceneRadius * posLrScale
    scaleLr: float = 5e-3
    quatLr: float = 1e-3
    colorLr: float = 1.5e-2          # on sigmoid logits
    opacityLr: float = 2.5e-2
    shLr: float = 3e-4               # MCMC set (trainer default 1.25e-4)
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-15
    lrDecayFrac: float = 0.75        # 100x position decay over min(frac*H, lrDecayMax)
    lrDecayMax: int = 80000

    # clamps
    minScale: float = 1e-5           # x sceneRadius
    maxScale: float = 0.5            # x sceneRadius
    maxAbsLogit: float = 8.0

    # regularizers (added to the gradient in pixel-SUM units, like the shaders)
    opacityReg: float = 0.01
    scaleReg: float = 0.01           # MCMC set
    mcmcNoise: float = 5e5           # MCMC set (3DGS-MCMC NOISE_LR)
    charbonnierDelta: float = 0.03

    # refine (relocation + growth), MCMC set
    refineEvery: int = 500
    refineStart: int = 1500
    growRate: float = 0.05
    growUntilFrac: float = 0.75
    moveCap: float = 0.25
    deadThr: float = 0.02
    relocUntil: int = None           # None = anneal end (Splat.js default)

    # capacity
    capMult: float = 8.0             # app: growth must reach the cap from a lean seed
    maxSplats: int = None            # None = app law: max(150k, min(2M, maxIters * 35))
    initTarget: int = None           # None = min(250k, max(60k, 8 * points))
    maxGaussians: int = 600000       # initGaussians limit

    # render / export
    mipComp: bool = True             # CUDA antialiasing mode (Mip-Splatting compensation)
    bakeOpacity: bool = True         # ply.js bakeOpacityCompensation on export
    znear: float = 0.01
    zfar: float = 100.0

    # monocular depth prior (depthprior.py). Loss is in the same pixel-SUM units as
    # the photometric term, as a fraction of it: weight 0.1 = depth pulls with at
    # most ~10 % of the photometric force per pixel, decaying to depthWeightEnd.
    depthReg: bool = True
    depthModel: str = "depth-anything/Depth-Anything-V2-Large-hf"
    depthInputSize: int = 700        # DAv2 input, long side (rounded to x14)
    depthMaxDim: int = 512           # stored prior resolution, long side
    depthFlipTTA: bool = True
    depthWeight: float = 0.1
    depthWeightEnd: float = 0.01
    depthDecayFrac: float = 0.75     # weight decays (log-linear) over this fraction of maxIters
    depthDelta: float = 0.02         # Charbonnier delta on normalised inverse depth
    depthMinPoints: int = 12         # sparse points needed to fit one image
    depthMinCorr: float = 0.5        # reject an image whose DAv2/COLMAP fit is worse
    depthEdgeQuantile: float = 0.95  # mask the sharpest 5 % of depth gradients
    depthMode: str = "auto"          # "auto" | "invdepth" | "depth": what the rasteriser returns
    depthCache: bool = True

    # Difix3D+ progressive distillation (difix.py)
    difix: bool = True
    difixModel: str = "nvidia/difix"
    difixRef: bool = False           # True + difixModel="nvidia/difix_ref": feed a clean training view
    difixRounds: int = 3             # requested rounds; capped by difixVramCap on small GPUs
    difixVramCap: bool = True        # cap rounds by TOTAL VRAM: <5 GiB -> 1 round,
                                     # <9 GiB -> 2 rounds, else difixRounds (see _SetupDifix).
                                     # False = always use difixRounds exactly as given.
    difixStartFrac: float = 0.5      # first round at this fraction of maxIters ...
    difixEndFrac: float = 0.8        # ... last round here (training continues after it)
    difixViews: int = 24             # novel views per round
    difixMaxViews: int = 96          # pseudo-view pool cap (oldest dropped)
    difixMaxDim: int = 1024          # novel-view / Difix resolution, long side
    difixProb: float = 0.15          # chance a step trains on a pseudo view
    difixWeight: float = 0.5         # per-pixel weight of a pseudo view vs a real one
    difixMinPsnr: float = 16.0       # reject a fix that moved the render further than this
    difixSpread: float = 0.35        # round-0 translation, x median camera spacing
    difixRotDeg: float = 2.0         # round-0 rotation jitter
    difixGrowth: float = 1.8         # spread / rotation multiplier per round
    difixOffload: str = "auto"       # "auto" | "model" | "none"
    difixPath: str = "Difix3D/src"   # folder holding pipeline_difix.py

    # runtime
    seed: int = None
    imagesOnGpu: str = "auto"        # "auto" | True | False
    gpuImageBudgetGB: float = 1.5
    logEvery: int = 100

    @classmethod
    def From(cls, **kw):
        names = {f.name for f in fields(cls)}
        unknown = set(kw) - names
        if unknown:
            raise TypeError(f"unknown SplatJSConfig options: {sorted(unknown)}")
        return cls(**kw)


# --------------------------------------------------------------------------- scene loading

def _Pose(image):
    """world->camera (R, t) across pycolmap versions."""
    cfw = getattr(image, "cam_from_world", None)
    if cfw is not None:
        if callable(cfw):
            cfw = cfw()
        M = np.asarray(cfw.matrix(), dtype=np.float64)
        return M[:, :3], M[:, 3]
    return np.asarray(image.rotation_matrix(), dtype=np.float64), np.asarray(image.tvec, dtype=np.float64)


def _SparseObservations(im, pid2xyz, R, t, fx, fy, cx, cy, w, h):
    """Pixel coords + camera-space depth of the sparse points THIS image observed
    (random-fill seed points have no track, so they never show up here).
    Projected through the undistorted pinhole camera, so it does not depend on
    how pycolmap stored the 2D keypoints."""
    try:
        ids = [p.point3D_id for p in im.points2D]
        ids = [i for i in ids if i in pid2xyz]
    except Exception:
        ids = list(pid2xyz.keys())              # API differs: project everything
    if not ids:
        return None
    X = np.stack([pid2xyz[i] for i in ids])
    Xc = X @ R.T + t
    z = Xc[:, 2]
    ok = z > 1e-6
    zz = np.where(ok, z, 1.0)
    u = fx * Xc[:, 0] / zz + cx
    v = fy * Xc[:, 1] / zz + cy
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if not ok.any():
        return None
    return np.stack([u[ok], v[ok]], 1).astype(np.float32), z[ok].astype(np.float32)


def LoadScene(scenePath):
    """Read an UNDISTORTED COLMAP scene: <scenePath>/sparse/0 + <scenePath>/images.
    Returns {cams, images (uint8 HxWx3 tensors), xyz (N,3), rgb (N,3) 0..1}."""
    import pycolmap
    from PIL import Image

    scenePath = Path(scenePath)
    modelDir = scenePath / "sparse" / "0"
    if not modelDir.exists():
        modelDir = scenePath / "sparse"
    rec = pycolmap.Reconstruction(str(modelDir))
    imageDir = scenePath / "images"

    pid2xyz = {pid: np.asarray(p.xyz, dtype=np.float64) for pid, p in rec.points3D.items()}
    cams, images = [], []
    for imageId in sorted(rec.images.keys()):
        im = rec.images[imageId]
        cam = rec.cameras[im.camera_id]
        modelName = str(getattr(cam.model, "name", cam.model))
        if "PINHOLE" not in modelName:
            print(f"WARNING: camera model {modelName} for {im.name} is not undistorted; "
                  f"distortion is ignored")
        K = np.asarray(cam.calibration_matrix(), dtype=np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        w, h = int(cam.width), int(cam.height)

        path = imageDir / im.name
        if not path.exists():
            print(f"missing image {path}, skipped")
            continue
        pil = Image.open(path).convert("RGB")
        if pil.size != (w, h):
            pil = pil.resize((w, h), Image.BILINEAR)
        images.append(torch.from_numpy(np.asarray(pil, dtype=np.uint8).copy()))

        R, t = _Pose(im)
        cams.append(dict(name=im.name, R=R, t=t, fx=fx, fy=fy, cx=cx, cy=cy, w=w, h=h,
                         sparse=_SparseObservations(im, pid2xyz, R, t, fx, fy, cx, cy, w, h)))

    if not cams:
        raise RuntimeError(f"no usable images in {scenePath}")

    pts = list(rec.points3D.values())
    xyz = np.array([p.xyz for p in pts], dtype=np.float64).reshape(-1, 3)
    rgb = np.array([p.color for p in pts], dtype=np.float64).reshape(-1, 3) / 255.0

    def _trackLen(p):
        """How many images observed this feature point (additive key, used by
        splat2d.SeedGaussians2D to weight the surface-orientation PCA)."""
        try:
            return int(p.track.length())
        except Exception:
            try:
                return len(p.track.elements)
            except Exception:
                return 1

    trackLen = np.array([_trackLen(p) for p in pts], dtype=np.int64)
    print(f"Loaded {len(cams)} cameras, {len(xyz)} SfM points from {scenePath}")
    return dict(cams=cams, images=images, xyz=xyz, rgb=rgb, trackLen=trackLen)


# --------------------------------------------------------------------------- init.js

def _NearestNeighborDist(xyz, cell):
    """init.js nnDist: nearest other point, cell*2 when it has none nearby."""
    n = len(xyz)
    if n < 2:
        return np.full(n, cell * 2)
    if cKDTree is not None:
        d, _ = cKDTree(xyz).query(xyz, k=2)
        d = d[:, 1]
    else:
        t = torch.from_numpy(xyz).float()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        t = t.to(dev)
        d = torch.empty(n, device=dev)
        for s in range(0, n, 1024):
            dd = torch.cdist(t[s:s + 1024], t)
            dd[torch.arange(dd.shape[0]), torch.arange(s, s + dd.shape[0])] = float("inf")
            d[s:s + 1024] = dd.min(1).values
        d = d.cpu().numpy().astype(np.float64)
    # the 3x3x3 hash-grid search only sees ~one cell around a point
    d = np.where(d > cell * math.sqrt(3) * 2, cell * 2, d)
    return d


def InitGaussians(xyz, rgb, clones=2, maxGaussians=600000, seed=777):
    """gs/init.js initGaussians (v1 convention: colour logits, logit(0.35) opacity,
    identity quaternion, isotropic scale = 0.7 x nearest-neighbour distance)."""
    rng = np.random.default_rng(seed)
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.float64)
    nPts = len(xyz)

    center = xyz.mean(0)
    dists = np.linalg.norm(xyz - center, axis=1)
    radius = max(1e-3, float(np.sort(dists)[min(nPts - 1, int(nPts * 0.9))]))

    cell = radius / 24
    nn = _NearestNeighborDist(xyz, cell)

    perPoint = 1 + clones
    n = min(maxGaussians, nPts * perPoint)
    usePts = int(math.ceil(n / perPoint))
    minS, maxS = radius * 3e-4, radius * 0.05

    s = np.clip(nn[:usePts] * 0.7, minS, maxS)                         # (P,)
    pos = np.repeat(xyz[:usePts], perPoint, axis=0)                     # (P*k,3)
    sRep = np.repeat(s, perPoint)
    isClone = np.tile(np.arange(perPoint) > 0, usePts)
    jit = np.where(isClone, sRep * 0.6, 0.0)[:, None]
    pos = pos + (rng.random(pos.shape) - 0.5) * 2 * jit
    logScale = np.log(sRep * np.where(isClone, 0.8, 1.0))
    logScale = np.repeat(logScale[:, None], 3, axis=1)

    col = np.repeat(np.clip(rgb[:usePts], 0.02, 0.98), perPoint, axis=0)
    colorLogit = np.log(col / (1 - col))

    quat = np.zeros((len(pos), 4))
    quat[:, 0] = 1.0
    opa = np.full(len(pos), _logit(0.35))

    pos, logScale, quat, colorLogit, opa = (a[:n] for a in (pos, logScale, quat, colorLogit, opa))
    return dict(xyz=pos, logScale=logScale, quat=quat, colorLogit=colorLogit,
                opaLogit=opa, n=int(n), center=center, radius=radius)


def SeedGaussians(xyz, rgb, initTarget=None, maxGaussians=600000, seed=777):
    """session.js seed(): target = min(250k, max(60k, 8 x points)),
    clones = min(cap, max(2, round(target / points) - 1)), cap 24 (200 for < 5000 points)."""
    nPts = len(xyz)
    if nPts < 8:
        raise RuntimeError(f"only {nPts} seed points - run SfM / glostuff.SeedPoints first")
    order = np.random.default_rng(seed).permutation(nPts)
    xyz, rgb = np.asarray(xyz)[order], np.asarray(rgb)[order]
    target = initTarget or min(250000, max(60000, nPts * 8))
    cloneCap = 200 if nPts < 5000 else 24
    clones = min(cloneCap, max(2, round(target / nPts) - 1))
    model = InitGaussians(xyz, rgb, clones, maxGaussians, seed)
    print(f"initialized {model['n']} Gaussians from {nPts} points "
          f"({clones} clones each, scene radius {model['radius']:.3f})")
    return model


# --------------------------------------------------------------------------- SH

def _ShRest(sh, dirs, deg):
    """View-dependent part of the colour (INRIA eval_sh without the DC band).
    sh: (N, K, 3), dirs: (N, 3) unit. Returns (N, 3)."""
    if deg <= 0 or sh is None:
        return None
    x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
    out = SH_C1 * (-y * sh[:, 0] + z * sh[:, 1] - x * sh[:, 2])
    if deg >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        out = (out
               + SH_C2[0] * xy * sh[:, 3]
               + SH_C2[1] * yz * sh[:, 4]
               + SH_C2[2] * (2.0 * zz - xx - yy) * sh[:, 5]
               + SH_C2[3] * xz * sh[:, 6]
               + SH_C2[4] * (xx - yy) * sh[:, 7])
        if deg >= 3:
            out = (out
                   + SH_C3[0] * y * (3 * xx - yy) * sh[:, 8]
                   + SH_C3[1] * xy * z * sh[:, 9]
                   + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 10]
                   + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 11]
                   + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 12]
                   + SH_C3[5] * z * (xx - yy) * sh[:, 13]
                   + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 14])
    return out


def _DifixRoundsForDevice(device):
    """(round cap, total VRAM in GiB) for a device; cap is None when uncapped
    (large GPU, CPU, or VRAM size unavailable). Difix rounds are the peak-VRAM
    moments - the diffusion model plus its activations sit on top of the live
    trainer buffers - so small cards get fewer, larger cards keep the
    configured difixRounds:
        < 5 GiB total  (4 GB cards)   -> 1 round
        < 9 GiB total  (6-8 GB cards) -> 2 rounds
        otherwise                     -> no cap"""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None, None
    try:
        totalGiB = torch.cuda.get_device_properties(dev).total_memory / 2**30
    except Exception:
        return None, None
    if totalGiB < 5.0:
        return 1, totalGiB
    if totalGiB < 9.0:
        return 2, totalGiB
    return None, totalGiB


# --------------------------------------------------------------------------- trainer

class SplatJSTrainer:
    PARAMS = ("xyz", "logScale", "quat", "colorLogit", "opaLogit")

    def __init__(self, model, cams, images, config=None, device="cuda",
                 depthPriors=None, refiner=None):
        if GaussianRasterizer is None:
            raise ImportError("diff_gaussian_rasterization not found (gaussian_splatting package)")
        self.cfg = config or SplatJSConfig()
        cfg = self.cfg
        self.device = torch.device(device)
        dev = self.device
        self.rng = np.random.default_rng(cfg.seed)
        self.gen = torch.Generator(device=dev)
        self.gen.manual_seed(int(cfg.seed) if cfg.seed is not None else int(time.time() * 1000) % (2 ** 31))

        self.iter = 0
        self.lastRefine = 0
        self.horizon = cfg.maxIters
        self.radius = float(model["radius"])
        self.shDeg = int(cfg.shDeg)
        self.shK = ShRestCoefs(self.shDeg) if self.shDeg > 0 else 0

        # capacity: buffers allocated for cap so refine() can grow without reallocating
        n0 = int(model["n"])
        maxSplats = cfg.maxSplats or max(150000, min(2000000, round(cfg.maxIters * 35)))
        self.cap = int(min(max(math.floor(n0 * cfg.capMult), n0), maxSplats))
        if self.cap < n0:
            print(f"splat cap {self.cap} is below the seed ({n0}); raised to the seed "
                  f"(Splat.js would truncate the seed)")
            self.cap = n0
        self.n = n0

        def buf(arr, width):
            t = torch.zeros((self.cap, width) if width else (self.cap,), device=dev, dtype=torch.float32)
            t[:n0] = torch.as_tensor(np.asarray(arr), dtype=torch.float32, device=dev).reshape(t[:n0].shape)
            return t

        self.xyz = buf(model["xyz"], 3)
        self.logScale = buf(model["logScale"], 3)
        self.quat = buf(model["quat"], 4)
        self.colorLogit = buf(model["colorLogit"], 3)
        self.opaLogit = buf(model["opaLogit"], 0)
        self.sh = torch.zeros((self.cap, self.shK, 3), device=dev) if self.shK else None

        self.m = {k: torch.zeros_like(getattr(self, k)) for k in self.PARAMS}
        self.v = {k: torch.zeros_like(getattr(self, k)) for k in self.PARAMS}
        if self.shK:
            self.m["sh"] = torch.zeros_like(self.sh)
            self.v["sh"] = torch.zeros_like(self.sh)

        r = self.radius
        self.basePosLr = 3e-4 * r * cfg.posLrScale
        self.lr = dict(xyz=self.basePosLr, logScale=cfg.scaleLr, quat=cfg.quatLr,
                       colorLogit=cfg.colorLr, opaLogit=cfg.opacityLr, sh=cfg.shLr)
        self.minLogScale = math.log(r * cfg.minScale)
        self.maxLogScale = math.log(r * cfg.maxScale)

        self.annealEnd = min(cfg.lrDecayFrac * self.horizon,
                             float("inf") if cfg.lrDecayMax == 0 else cfg.lrDecayMax)
        self.relocUntil = cfg.relocUntil if cfg.relocUntil is not None else self.annealEnd
        self.growUntil = cfg.growUntilFrac * self.horizon

        self._SetupCameras(cams)
        self._SetupImages(images)
        self.bg = torch.zeros(3, device=dev)
        self._lastReloc = None
        self._lastAux = None          # render auxiliaries stashed by _Rasterize (2DGS hook)
        self.mipComp = cfg.mipComp
        self.refPixels = float(np.mean([c["w"] * c["h"] for c in self.cams]))
        self._lastStats = (torch.zeros((), device=dev), 0.0)
        self.lastDepthErr = None
        self._SetupDepth(depthPriors)
        self._SetupDifix(refiner)

        print(f"SplatJSTrainer: {self.n} splats, cap {self.cap}, SH degree {self.shDeg}, "
              f"{len(self.cams)} cameras, horizon {self.horizon}")

    # ------------------------------------------------------------- setup

    def _SetupCameras(self, cams):
        self.cams = [self._BuildCam(c) for c in cams]

    def _BuildCam(self, c):
        """One camera dict -> GPU matrices (also used for Difix novel views)."""
        dev, cfg = self.device, self.cfg
        W2C = torch.eye(4, dtype=torch.float64)
        W2C[:3, :3] = torch.as_tensor(c["R"], dtype=torch.float64)
        W2C[:3, 3] = torch.as_tensor(c["t"], dtype=torch.float64)
        w, h = c["w"], c["h"]
        P = torch.zeros(4, 4, dtype=torch.float64)
        P[0, 0] = 2 * c["fx"] / w
        P[1, 1] = 2 * c["fy"] / h
        P[0, 2] = 2 * c["cx"] / w - 1      # off-centre principal point
        P[1, 2] = 2 * c["cy"] / h - 1
        P[2, 2] = cfg.zfar / (cfg.zfar - cfg.znear)
        P[2, 3] = -(cfg.zfar * cfg.znear) / (cfg.zfar - cfg.znear)
        P[3, 2] = 1.0
        view = W2C.T.contiguous()                    # INRIA row-vector convention
        full = (P @ W2C).T.contiguous()
        campos = torch.linalg.inv(W2C)[:3, 3]
        return dict(
            c, view=view.float().to(dev), full=full.float().to(dev),
            campos=campos.float().to(dev),
            tanfovx=w / (2 * c["fx"]), tanfovy=h / (2 * c["fy"]))

    def _SetupImages(self, images):
        cfg = self.cfg
        total = sum(im.numel() for im in images)
        onGpu = cfg.imagesOnGpu
        if onGpu == "auto":
            onGpu = self.device.type == "cuda" and total <= cfg.gpuImageBudgetGB * 1e9
        if onGpu:
            self.images = [im.to(self.device) for im in images]
        else:
            self.images = [im.pin_memory() if self.device.type == "cuda" else im for im in images]
        print(f"training images: {len(images)} ({total / 1e9:.2f} GB uint8, "
              f"{'GPU' if onGpu else 'CPU'})")

    # ------------------------------------------------------------- render

    def _Rasterize(self, cam, xyz, logScale, quat, colorLogit, opaLogit, sh, activeSh,
                   wantDepth=False):
        """Returns (3, H, W); with wantDepth, (image, raw rasteriser depth (1,H,W) or None).
        Colour = max(0, sigmoid(logit) + SH rest)."""
        self._lastAux = None          # 3D path leaves no auxiliaries (2DGS hook)
        col = torch.sigmoid(colorLogit)
        if sh is not None and activeSh > 0:
            dirs = xyz - cam["campos"][None]
            dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-9)
            col = col + _ShRest(sh, dirs, activeSh)
        col = col.clamp_min(0.0)

        kw = dict(
            image_height=int(cam["h"]), image_width=int(cam["w"]),
            tanfovx=cam["tanfovx"], tanfovy=cam["tanfovy"],
            bg=self.bg, scale_modifier=1.0,
            viewmatrix=cam["view"], projmatrix=cam["full"],
            sh_degree=0, campos=cam["campos"],
            prefiltered=False, debug=False,
        )
        settings = None
        if getattr(self, "_aaFlag", True):
            try:
                settings = GaussianRasterizationSettings(antialiasing=self.mipComp, **kw)
            except TypeError:  # older build without the antialiasing flag
                self._aaFlag = False
                if self.mipComp:
                    print("rasterizer has no antialiasing flag - Mip compensation off")
                    self.mipComp = False
        if settings is None:
            settings = GaussianRasterizationSettings(**kw)

        means2D = torch.zeros_like(xyz, requires_grad=True)
        out = GaussianRasterizer(raster_settings=settings)(
            means3D=xyz, means2D=means2D, shs=None,
            colors_precomp=col.contiguous(),
            opacities=torch.sigmoid(opaLogit)[:, None].contiguous(),
            scales=torch.exp(logScale).contiguous(),
            rotations=torch.nn.functional.normalize(quat, dim=1).contiguous(),
            cov3D_precomp=None,
        )
        img = out[0] if isinstance(out, (tuple, list)) else out
        if not wantDepth:
            return img
        depth = out[2] if isinstance(out, (tuple, list)) and len(out) > 2 else None
        return img, depth

    def _Target(self, ci):
        im = self.images[ci]
        if im.device != self.device:
            im = im.to(self.device, non_blocking=True)
        return im.permute(2, 0, 1).float().div_(255.0)

    # ------------------------------------------------------------- step

    def PosLr(self):
        return self.basePosLr * 0.01 ** min(1.0, self.iter / self.annealEnd)

    def Step(self):
        """One training iteration (stepOnce + the session's periodic refine).
        Returns (meanLoss tensor, psnr float)."""
        cfg = self.cfg
        pseudo = bool(self.pseudoCams) and self.rng.random() < cfg.difixProb
        if pseudo:                                       # Difix3D+ cleaned novel view
            ci = int(self.rng.integers(len(self.pseudoCams)))
            cam = self.pseudoCams[ci]
        else:
            ci = int(self.rng.integers(len(self.cams)))
            cam = self.cams[ci]
        activeSh = min(self.shDeg, self.iter // 1000)   # INRIA band ramp
        self.iter += 1
        n = self.n

        leaves = {k: getattr(self, k)[:n].detach().requires_grad_(True) for k in self.PARAMS}
        shLeaf = self.sh[:n].detach().requires_grad_(True) if self.shK else None

        wantDepth = (not pseudo) and self.depthOn and self.depth[ci] is not None
        out = self._Rasterize(cam, leaves["xyz"], leaves["logScale"], leaves["quat"],
                              leaves["colorLogit"], leaves["opaLogit"], shLeaf, activeSh,
                              wantDepth=wantDepth)
        img, rdepth = out if wantDepth else (out, None)
        target = self._PseudoTarget(ci) if pseudo else self._Target(ci)
        err = img - target
        d = cfg.charbonnierDelta
        charb = torch.sqrt(err * err + d * d) - d
        photo = charb.sum()                                 # pixel SUM, as the shaders
        if pseudo:   # same per-pixel force as a real view, times difixWeight
            photo = photo * (cfg.difixWeight * self.refPixels / float(cam["w"] * cam["h"]))

        # regularizers in the same units (shaders.js ADAM_SRC adds them to the raw grad)
        reg = 0.0
        if cfg.opacityReg > 0:
            reg = reg + cfg.opacityReg * torch.sigmoid(leaves["opaLogit"].clamp(-9, 9)).sum()
        if cfg.scaleReg > 0:
            reg = reg + cfg.scaleReg * torch.exp(leaves["logScale"].clamp(-20, 5)).sum()
        if rdepth is not None:                              # monocular depth prior
            reg = reg + self._DepthLoss(ci, rdepth, err.numel())
        if not pseudo and self._lastAux is not None:       # geometric hook (2DGS; 0 in 3D)
            reg = reg + self._GeomLoss(self._lastAux, err.numel())
        (photo + reg).backward()

        with torch.no_grad():
            self._Adam(leaves, shLeaf, n)
            self._Noise(n)
            self.logScale[:n].clamp_(self.minLogScale, self.maxLogScale)
            self.opaLogit[:n].clamp_(-cfg.maxAbsLogit, cfg.maxAbsLogit)
            self.colorLogit[:n].clamp_(-cfg.maxAbsLogit, cfg.maxAbsLogit)
            if pseudo:                  # keep the log about real photos only
                meanLoss, psnr = self._lastStats
            else:
                mse = (err.detach() ** 2).mean()
                psnr = float(-10 * torch.log10(mse.clamp_min(1e-10)))
                meanLoss = charb.detach().mean()
                self._lastStats = (meanLoss, psnr)

        if self.iter > cfg.refineStart and self.iter - self.lastRefine >= cfg.refineEvery:
            self.lastRefine = self.iter
            r = self._Refine()
            if r and (r["moved"] or r["grown"]):
                print(f"refine @{self.iter}: relocated {r['moved']}, grew +{r['grown']} -> "
                      f"{r['n']} splats (dead {r['dead']}, last round "
                      f"{r['survived']}/{r['lastReloc']} survived)")
        if (self.difixRound < len(self.difixIters) and self.iter >= self.difixIters[self.difixRound]):
            # drop this step's graph / grads first: Difix needs the VRAM
            del leaves, shLeaf, out, img, rdepth, target, err, charb, photo, reg
            self._DifixRound()
        return meanLoss, psnr

    def _Adam(self, leaves, shLeaf, n):
        cfg = self.cfg
        b1, b2, eps = cfg.beta1, cfg.beta2, cfg.eps
        t = self.iter
        bc1 = 1.0 / (1.0 - b1 ** t)
        bc2 = 1.0 / (1.0 - b2 ** t)
        lrs = dict(self.lr, xyz=self.PosLr())
        items = [(k, getattr(self, k), leaves[k].grad) for k in self.PARAMS]
        if self.shK:
            items.append(("sh", self.sh, shLeaf.grad))
        for k, p, g in items:
            if g is None:
                continue
            g = torch.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            m, v = self.m[k][:n], self.v[k][:n]
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            p[:n].addcdiv_(m * bc1, (v * bc2).sqrt_().add_(eps), value=-lrs[k])

    def _Noise(self, n):
        """3DGS-MCMC Langevin exploration: near-dead splats random-walk inside
        their own covariance (gate = sigmoid(-100 (opacity - 0.005)))."""
        cfg = self.cfg
        if cfg.mcmcNoise <= 0:
            return
        opa = torch.sigmoid(self.opaLogit[:n].clamp(-9, 9))
        gate = torch.sigmoid(-100.0 * (opa - 0.005))
        idx = torch.nonzero(gate > 1e-4).squeeze(1)
        if idx.numel() == 0:
            return
        q = torch.nn.functional.normalize(self.quat[idx], dim=1)
        R = _QuatToMat(q)
        s2 = torch.exp(2.0 * self.logScale[idx])
        e = torch.randn((idx.numel(), 3), device=self.device, generator=self.gen)
        u = torch.einsum("nij,nj->ni", R, s2 * torch.einsum("nji,nj->ni", R, e))
        self.xyz[idx] += cfg.mcmcNoise * self.PosLr() * gate[idx, None] * u

    # ------------------------------------------------------------- depth prior

    def _SetupDepth(self, priors):
        self.depth, self.depthOn, self.depthInv = None, False, True
        if not self.cfg.depthReg or priors is None:
            return
        if len(priors) != len(self.cams) or not any(p is not None for p in priors):
            print("depth prior: nothing usable - depth regularisation off")
            return
        self.depth = priors
        self.depthOn = self._ProbeDepth()

    def _Pool(self, rd, hw, invert):
        """Rasteriser depth (1,H,W) -> (h,w) inverse depth, area-downsampled to the prior's size."""
        r = rd.reshape(-1, rd.shape[-2], rd.shape[-1])[0]
        if invert:                                   # rasteriser returned depth, not 1/depth
            r = torch.where(r > 1e-6, 1.0 / r.clamp_min(1e-6), torch.zeros_like(r))
        return torch.nn.functional.adaptive_avg_pool2d(r[None, None], hw)[0, 0]

    def _ProbeDepth(self):
        """Before trusting the rasteriser's depth output, check on a few cameras that
        (a) it exists, (b) it is differentiable (older builds return depth with a dead
        backward), (c) whether it is depth or inverse depth. Wrong guesses here would
        silently poison training, so any doubt switches the depth loss off."""
        cfg = self.cfg
        cands = [i for i, p in enumerate(self.depth) if p is not None]
        sel = cands[::max(1, len(cands) // 6)][:6]
        n = self.n
        rhos, gradNorm = [], 0.0
        for k, ci in enumerate(sel):
            cam, pr = self.cams[ci], self.depth[ci]
            leaves = {kk: getattr(self, kk)[:n].detach().requires_grad_(True) for kk in self.PARAMS}
            _, rd = self._Rasterize(cam, leaves["xyz"], leaves["logScale"], leaves["quat"],
                                    leaves["colorLogit"], leaves["opaLogit"], None, 0, wantDepth=True)
            if rd is None:
                print("depth prior: this rasteriser build returns no depth - depth regularisation off")
                return False
            t = pr["target"].to(self.device).float()
            m = pr["mask"].to(self.device).bool()
            r = self._Pool(rd, tuple(t.shape), False)
            use = m & (r.detach() > 1e-8)
            if int(use.sum()) >= 50:
                rhos.append(_Spearman(r.detach()[use], t[use]))
            if k == 0:
                r.sum().backward()
                gradNorm = sum(float(l.grad.abs().sum()) for l in leaves.values()
                               if l.grad is not None)
            del leaves, rd, r
        if not (gradNorm > 0 and math.isfinite(gradNorm)):
            print("depth prior: the rasteriser's depth output has no gradient "
                  "(needs the depth-differentiable diff_gaussian_rasterization) - off")
            return False
        rho = float(np.mean(rhos)) if rhos else 0.0
        if cfg.depthMode == "auto":
            if abs(rho) < 0.2:
                print(f"depth prior: cannot tell depth from inverse depth (rank corr {rho:+.2f}) "
                      f"- off; set depthMode='invdepth' or 'depth' to force")
                return False
            self.depthInv = rho > 0
        else:
            self.depthInv = cfg.depthMode == "invdepth"
        print(f"depth prior: ON for {len(cands)}/{len(self.cams)} cameras, rasteriser returns "
              f"{'inverse depth' if self.depthInv else 'depth'} (rank corr {rho:+.2f}), "
              f"weight {cfg.depthWeight} -> {cfg.depthWeightEnd}")
        return True

    def DepthWeight(self):
        cfg = self.cfg
        f = min(1.0, self.iter / max(1.0, cfg.depthDecayFrac * self.horizon))
        return cfg.depthWeight * (cfg.depthWeightEnd / cfg.depthWeight) ** f

    def _DepthLoss(self, ci, rd, numel):
        """Charbonnier on normalised inverse depth, masked, in pixel-SUM units
        (mean x numel x weight) so depthWeight is a fraction of the photometric force."""
        pr = self.depth[ci]
        t = pr["target"].to(self.device).float()         # already / median
        m = pr["mask"].to(self.device).float()
        r = self._Pool(rd, tuple(t.shape), not self.depthInv) / pr["norm"]
        e = r - t
        d = self.cfg.depthDelta
        l = torch.sqrt(e * e + d * d) - d
        mean = (l * m).sum() / m.sum().clamp_min(1.0)
        self.lastDepthErr = mean.detach()
        return self.DepthWeight() * numel * mean

    def _GeomLoss(self, aux, numel):
        """Extra geometric regularisation hook, in the same pixel-SUM units as
        the photometric term. `aux` is whatever this step's _Rasterize stashed
        in self._lastAux. No-op for 3D Splat.js; SplatJS2DTrainer overrides it
        with the 2DGS depth-distortion + normal-consistency losses."""
        return 0.0

    # ------------------------------------------------------------- Difix3D+

    def _SetupDifix(self, refiner):
        cfg = self.cfg
        self.pseudoCams, self.pseudoImgs = [], []
        self.refiner, self.difixIters, self.difixRound = None, [], 0
        if not cfg.difix or refiner is None:
            return
        if self.horizon < 2000:
            print("difix: fewer than 2000 iterations - skipped")
            return
        R = max(1, cfg.difixRounds)
        if cfg.difixVramCap:
            cap, totalGiB = _DifixRoundsForDevice(self.device)
            if cap is not None and R > cap:
                print(f"difix: {totalGiB:.1f} GiB VRAM caps rounds at {cap} "
                      f"(requested {R}); pass difixVramCap=False to override")
                R = cap
        for r in range(R):
            frac = cfg.difixStartFrac + (cfg.difixEndFrac - cfg.difixStartFrac) * (r / max(1, R - 1))
            self.difixIters.append(max(cfg.refineStart + 1, int(frac * self.horizon)))
        self.refiner = refiner
        print(f"difix: {R} rounds x {cfg.difixViews} views at iterations {self.difixIters}")

    def _PseudoTarget(self, pi):
        return self.pseudoImgs[pi].permute(2, 0, 1).float().div_(255.0)

    def _RefImage(self, base, cam):
        im = self._Target(base)[None]
        im = torch.nn.functional.interpolate(im, (cam["h"], cam["w"]), mode="bilinear",
                                             align_corners=False, antialias=True)[0]
        return im.permute(1, 2, 0).contiguous()

    @torch.no_grad()
    def _DifixRound(self):
        """Render novel views, clean them with Difix, add them as pseudo ground truth.
        Difix lives on the GPU only inside this call."""
        cfg = self.cfg
        r = self.difixRound
        self.difixRound += 1
        t0 = time.time()
        try:
            from difix import NovelPoses
            self.refiner.Load()
        except Exception as e:
            print(f"difix unavailable ({type(e).__name__}: {e}); continuing without it")
            self.difixIters = []
            return
        grow = cfg.difixGrowth ** r
        poses = NovelPoses(self.cams, cfg.difixViews, self.rng, cfg.difixSpread * grow,
                           cfg.difixRotDeg * grow, cfg.difixMaxDim)
        n = self.n
        activeSh = min(self.shDeg, (self.iter - 1) // 1000)
        added = rejected = 0
        try:
            for p in poses:
                cam = self._BuildCam(p)
                img = self._Rasterize(cam, self.xyz[:n], self.logScale[:n], self.quat[:n],
                                      self.colorLogit[:n], self.opaLogit[:n],
                                      self.sh[:n] if self.shK else None, activeSh).clamp(0, 1)
                src = img.permute(1, 2, 0).contiguous()
                ref = self._RefImage(p["base"], cam) if cfg.difixRef else None
                fixed = self.refiner.Fix(src, ref)
                mse = float(((fixed - src) ** 2).mean())
                psnr = -10 * math.log10(max(mse, 1e-10))
                if not math.isfinite(psnr) or psnr < cfg.difixMinPsnr:
                    rejected += 1                  # Difix hallucinated far from the render
                    continue
                if psnr > 50:
                    continue                       # nothing to fix here: no new information
                self.pseudoCams.append(cam)
                self.pseudoImgs.append((fixed.clamp(0, 1) * 255.0).round().to(torch.uint8))
                added += 1
        except Exception as e:
            print(f"difix round {r} stopped early ({type(e).__name__}: {e})")
        finally:
            self.refiner.Unload()
        while len(self.pseudoCams) > cfg.difixMaxViews:
            self.pseudoCams.pop(0)
            self.pseudoImgs.pop(0)
        print(f"difix round {r + 1}/{len(self.difixIters)} @{self.iter}: +{added} pseudo views "
              f"({rejected} rejected), pool {len(self.pseudoCams)}, {time.time() - t0:.0f}s")

    # ------------------------------------------------------------- refine

    @torch.no_grad()
    def _Refine(self):
        """trainer.js _refineLegacy: relocate dead splats onto jittered clones of
        live donors, then grow by growRate (70 % splits of the biggest donors)."""
        cfg = self.cfg
        canReloc = self.iter < self.relocUntil
        canGrow = self.iter < self.growUntil and self.n < self.cap
        if not canReloc and not canGrow:
            return None
        n = self.n
        dev = self.device
        o = torch.sigmoid(self.opaLogit[:n])
        deadMask = o < cfg.deadThr
        deadAll = int(deadMask.sum())
        dead = torch.nonzero(deadMask).squeeze(1) if canReloc else torch.empty(0, dtype=torch.long, device=dev)
        donors = torch.nonzero(o > 0.4).squeeze(1)

        survived = 0
        if self._lastReloc is not None and self._lastReloc.numel():
            lr = self._lastReloc[self._lastReloc < n]
            survived = int((o[lr] >= cfg.deadThr).sum())
        census = dict(dead=deadAll, survived=survived,
                      lastReloc=0 if self._lastReloc is None else int(self._lastReloc.numel()))
        if donors.numel() < 16:
            return dict(moved=0, grown=0, n=n, **census)

        moveCap = math.ceil(n * cfg.moveCap)
        dead = dead[:moveCap]

        meanLS = self.logScale[:n].mean(1)
        order = torch.argsort(meanLS[donors], descending=True)
        big = donors[order[:max(16, donors.numel() >> 2)]]

        # relocation: uniform donors, clone (no split)
        if dead.numel():
            don = donors[torch.randint(donors.numel(), (dead.numel(),), device=dev, generator=self.gen)]
            self._Clone(dead, don)
        self._lastReloc = dead.clone()

        grown = 0
        if self.iter < self.growUntil:
            grown = max(0, min(math.ceil(n * cfg.growRate), self.cap - n))
        if grown > 0:
            dest = torch.arange(n, n + grown, device=dev)
            want = torch.rand(grown, device=dev, generator=self.gen) < 0.7
            splitPos = torch.nonzero(want).squeeze(1)[:max(0, big.numel() - 16)]
            isSplit = torch.zeros(grown, dtype=torch.bool, device=dev)
            isSplit[splitPos] = True
            if splitPos.numel():
                sd = big[torch.randperm(big.numel(), device=dev, generator=self.gen)[:splitPos.numel()]]
                self._Split(dest[isSplit], sd)
            nClone = int((~isSplit).sum())
            if nClone:
                cd = donors[torch.randint(donors.numel(), (nClone,), device=dev, generator=self.gen)]
                self._Clone(dest[~isSplit], cd)
            self.n = n + grown

        return dict(moved=int(dead.numel()), grown=grown, n=self.n, **census)

    def _ZeroMoments(self, rows, sh=True):
        for k in self.PARAMS:
            self.m[k][rows] = 0
            self.v[k][rows] = 0
        if sh and self.shK:
            self.m["sh"][rows] = 0
            self.v["sh"][rows] = 0

    def _Jitter(self, don):
        s = torch.exp(self.logScale[don].mean(1, keepdim=True))
        return self.xyz[don] + torch.randn((don.numel(), 3), device=self.device, generator=self.gen) * s * 0.7

    def _Clone(self, dst, don):
        pos = self._Jitter(don)
        self.xyz[dst] = pos
        self.logScale[dst] = self.logScale[don] + math.log(0.85)
        self.quat[dst] = self.quat[don]
        self.colorLogit[dst] = self.colorLogit[don]
        self.opaLogit[dst] = _logit(0.25)
        if self.shK:
            self.sh[dst] = self.sh[don]
        self._ZeroMoments(dst)

    def _Split(self, dst, don):
        pos = self._Jitter(don)
        shrunk = self.logScale[don] + math.log(1 / 1.6)
        self.xyz[dst] = pos
        self.logScale[dst] = shrunk
        self.logScale[don] = shrunk
        self.quat[dst] = self.quat[don]
        self.colorLogit[dst] = self.colorLogit[don]
        self.opaLogit[dst] = self.opaLogit[don]   # split keeps the donor's opacity
        if self.shK:
            self.sh[dst] = self.sh[don]
        self._ZeroMoments(dst)
        self._ZeroMoments(don)                       # donor changed shape

    # ------------------------------------------------------------- export

    @torch.no_grad()
    def ExportPLY(self, path, bake=None):
        """ply.js: bake the Mip opacity compensation (nearest training camera,
        two largest axes, dilation 0.3) and drop splats below alpha 1/255."""
        from plyfile import PlyData, PlyElement

        bake = self.cfg.bakeOpacity if bake is None else bake
        n = self.n
        xyz = self.xyz[:n]
        logScale = self.logScale[:n]
        opa = self.opaLogit[:n].clone()

        if bake and self.mipComp:
            camPos = torch.stack([c["campos"] for c in self.cams])
            z = torch.empty(n, device=self.device)
            for s in range(0, n, 65536):
                z[s:s + 65536] = torch.cdist(xyz[s:s + 65536], camPos).min(1).values
            z = z.clamp_min(1e-3)
            f = float(self.cams[0]["fx"])
            dilate = 0.3
            top = torch.sort(logScale, dim=1, descending=True).values
            a = f * torch.exp(top[:, 0]) / z
            c2 = f * torch.exp(top[:, 1]) / z
            comp = torch.sqrt((a * a * c2 * c2) / ((a * a + dilate) * (c2 * c2 + dilate)))
            o = (comp * torch.sigmoid(opa)).clamp(1e-6, 1 - 1e-6)
            opa = torch.log(o / (1 - o))

        live = opa > math.log(1 / 254)
        idx = torch.nonzero(live).squeeze(1)
        print(f"export: {idx.numel()} of {n} splats live (alpha >= 1/255)")

        q = torch.nn.functional.normalize(self.quat[idx], dim=1)
        fdc = (torch.sigmoid(self.colorLogit[idx]) - 0.5) / SH_C0
        cols = [xyz[idx], torch.zeros_like(xyz[idx]), fdc]
        names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        if self.shK:
            rest = self.sh[idx].transpose(1, 2).reshape(idx.numel(), -1)  # channel-major
            cols.append(rest)
            names += [f"f_rest_{k}" for k in range(rest.shape[1])]
        cols += [opa[idx, None], logScale[idx], q]
        names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]

        data = torch.cat(cols, dim=1).cpu().numpy().astype(np.float32)
        arr = np.empty(data.shape[0], dtype=[(nm, "f4") for nm in names])
        for i, nm in enumerate(names):
            arr[nm] = data[:, i]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))
        return path


def _Spearman(a, b, maxN=20000):
    """Rank correlation (sign tells depth vs inverse depth; invariant to the affine fit)."""
    n = a.numel()
    if n > maxN:
        idx = torch.randperm(n, device=a.device)[:maxN]
        a, b = a[idx], b[idx]
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp_min(1e-9))


def _QuatToMat(q):
    w, x, y, z = q.unbind(1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=1).reshape(-1, 3, 3)


# --------------------------------------------------------------------------- entry point

def TrainSplatJS(scenePath, outputPly, iterations=30000, sh_degree=3, device="cuda",
                 callback=None, **options):
    """Seed from the scene's sparse cloud, train with the Splat.js recipe, write
    a standard INRIA PLY. scenePath = an undistorted COLMAP scene
    (images/ + sparse/0). options: any SplatJSConfig field."""
    cfg = SplatJSConfig.From(maxIters=iterations, shDeg=sh_degree, **options)
    scene = LoadScene(scenePath)

    depthPriors = None
    if cfg.depthReg:
        try:
            from depthprior import BuildDepthPriors
            depthPriors = BuildDepthPriors(scene, cfg, device,
                                           cacheDir=Path(scenePath) / "depth_cache")
        except Exception as e:      # missing transformers, offline, OOM ...: train without it
            print(f"depth prior unavailable ({type(e).__name__}: {e}); "
                  f"training without depth regularisation")
            depthPriors = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    refiner = None
    if cfg.difix:
        try:
            from difix import DifixRefiner
            refiner = DifixRefiner(cfg.difixModel, cfg.difixRef, device, cfg.difixOffload,
                                   codePath=cfg.difixPath)
        except Exception as e:
            print(f"difix unavailable ({type(e).__name__}: {e}); training without it")

    model = SeedGaussians(scene["xyz"], scene["rgb"], cfg.initTarget, cfg.maxGaussians)
    trainer = SplatJSTrainer(model, scene["cams"], scene["images"], cfg, device,
                             depthPriors=depthPriors, refiner=refiner)
    del scene, depthPriors

    t0 = time.time()
    for i in range(iterations):
        loss, psnr = trainer.Step()
        if callback is not None:
            callback(i, loss)
        if i % cfg.logEvery == 0 or i == iterations - 1:
            extra = ""
            if trainer.depthOn and trainer.lastDepthErr is not None:
                extra += f" | Depth: {trainer.lastDepthErr.item():.4f}"
            if trainer.pseudoCams:
                extra += f" | Pseudo: {len(trainer.pseudoCams)}"
            print(f"Step {i:5d} | Loss: {loss.item():.6f} | PSNR: {psnr:5.2f} | "
                  f"Gaussians: {trainer.n} | {time.time() - t0:6.0f}s{extra}")

    trainer.ExportPLY(outputPly)
    return Path(outputPly), trainer