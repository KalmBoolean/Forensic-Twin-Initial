"""
splat2d.py - 2D Gaussian Splatting (Huang et al., "2D Gaussian Splatting for
Geometrically Accurate Radiance Fields", SIGGRAPH 2024) built on top of the
Splat.js trainer in splatjs.py.

A 2D Gaussian is a flat oriented disc (surfel): a centre p, two tangent axes
(t_u, t_v) with scales (s_u, s_v), a normal n = t_u x t_v, opacity and colour.
There is no thickness along n. Rendering intersects each camera ray with every
disc's plane (ray-splat intersection), evaluates the 2D Gaussian at the hit
point, and alpha-composites front-to-back - exactly the 2DGS formulation,
instead of projecting 3D ellipsoids.

Adherence to the Splat.js logic (splatjs.py is reused, not reinvented):

    Splat.js / splatjs.py                    2DGS here
    ---------------------------------------  ----------------------------------
    SeedGaussians() clone law + jitter       SeedGaussians2D() - same clone law,
                                             jitter restricted to the disc plane
    SplatJSTrainer._Adam / _Noise            inherited; _Noise moves splats only
                                             inside their tangent plane
    _Refine (MCMC relocation + growth,       inherited unchanged - dead discs are
      no pruning, cap law)                   relocated, healthy ones split/clone.
                                             A split shrinks s_u/s_v; the unused
                                             third scale axis stays at the floor.
    Step() Charbonnier photo loss in         inherited, plus (via the _GeomLoss
      pixel-SUM units + opacity/scale regs   hook in splatjs.Step) the two 2DGS
                                             geometric losses, also in pixel-SUM
                                             units: depth distortion and normal
                                             consistency.
    depthReg (Depth Anything V2 prior)       inherited - the ray renderer returns
                                             a differentiable metric depth map.
    difix (novel-view distillation)          inherited - _DifixRound only needs
                                             _Rasterize(cam, ...) -> image.
    ExportPLY (INRIA layout)                 inherited - scale_2 is ~0 (the disc
                                             thickness floor), so a 2DGS PLY is a
                                             standard PLY that the existing 3D
                                             viewer (gaussplat.Render) can load.

Feature extraction: nothing new is needed - and nothing is duplicated. The
SfM stage (glostuff.ExtractFeatures -> COLMAP SIFT -> points3D tracks) already
ran before training; LoadScene() hands us xyz/rgb plus per-point track lengths
(`trackLen`, the number of images that observed each feature point).
SeedGaussians2D() turns those feature points into discs whose initial plane
comes from the features themselves:
  * normal / tangents: weighted local PCA over each point's k nearest SfM
    neighbours (weights = sqrt(track length)), smallest eigenvector = normal,
    principal axes = tangents, so each disc starts aligned with the local
    surface the features triangulated;
  * in-plane scales: Splat.js's 0.7 x nearest-neighbour law, anisotropised by
    sqrt(local covariance eigenvalue ratio) along the tangent axes;
  * clones jitter inside the tangent plane only.
Set initNormal="identity" to reproduce the plain Splat.js init (identity
quaternion, isotropic scale) - the ablation baseline.

Trainer parameters keep the SplatJSTrainer shapes (xyz (N,3), logScale (N,3),
quat (N,4) wxyz, colorLogit (N,3), opaLogit (N,), sh (N,K,3)) so every piece
of Splat.js machinery (capacity buffers, moments, refine, export) works
unchanged. Only logScale[:, :2] is used by the 2D renderer; column 2 is
pinned at log(radius * thicknessFrac) by the usual scale clamp and the
scale regulariser, and is what gets exported as the (near-zero) third scale.

Renderer backends (TwoDGSConfig.backend = "auto" | "surfel" | "torch"):

  * "surfel" - diff-surfel-rasterization (hbb1, the official 2DGS CUDA
    kernel): exact ray-disc intersection in CUDA, returning colour and a
    7-channel auxiliary map (expected depth, alpha, camera-space normals,
    median depth, distortion). Install once per machine (must match your
    torch/CUDA/Python; needs a CUDA toolkit + MSVC on Windows):
        pip install git+https://github.com/hbb1/diff-surfel-rasterization.git
    Note the kernel hard-codes a 0.2 near-plane cull, and its distortion
    channel is a pairwise squared gap in perspective (NDC) depth; the
    wrapper converts it back to an RMS depth gap in scene units (see
    _RenderSurfelCore) so _GeomLoss sees the same contract as the torch
    backend. Quaternions are passed wxyz, unpermuted (verified empirically
    against the kernel).
  * "torch" - a tiled pure-PyTorch ray-splat rasteriser: splats are assigned
    to the image tiles overlapped by their projected disc AABB, sorted per
    tile by camera depth, then composited front-to-back in tile batches
    (optionally gradient-checkpointed). It computes the distortion value

        D = sum_{i<j} w_i w_j (z_j - z_i)   (z sorted front-to-back)

    in O(S) per pixel from cumulative sums, normalised to 2*D / accum^2
    (a weighted mean pairwise depth gap, 0 for a single surface).
    Portable (no compiled extension) but much slower than the CUDA kernel.

"auto" (default) uses "surfel" when the package imports and the tensors are
on CUDA, else falls back to "torch" - so a machine without the extension
still trains, just slower. Both backends return colour, expected depth
(ray-parameter units), the alpha-blended world normal map, accumulated
alpha and distortion in depth units.
"""

import math
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from splatjs import (LoadScene, SH_C0, SplatJSConfig, SplatJSTrainer,
                     _NearestNeighborDist, _QuatToMat, _ShRest, _logit)

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


# --------------------------------------------------------------------------- config

@dataclass
class TwoDGSConfig(SplatJSConfig):
    # 2DGS geometric losses. Terms are added in the same pixel-SUM units as the
    # photometric term:  weight * numel * masked_mean(per-pixel term).
    # distortion per pixel is normalised to be dimensionless by the scene radius.
    distortionWeight: float = 0.01    # 2DGS paper: lambda_d = 0.01
    normalWeight: float = 0.05        # 2DGS paper: lambda_n = 0.05
    normalStartFrac: float = 0.12     # normal consistency ramps in after the
                                      # discs have roughly found their surfaces
                                      # (paper starts it at iter 5000 / 30000)

    # seeding from SfM features (see module docstring)
    initNormal: str = "pca"           # "pca" | "identity"
    pcaNeighbors: int = 16
    thicknessFrac: float = 1e-5       # exported scale_2 = radius * this

    # renderer backend: "surfel" (diff-surfel-rasterization CUDA, if
    # installed) | "torch" (pure-PyTorch tiled renderer) | "auto" (surfel
    # when available on CUDA, else torch)
    backend: str = "auto"

    # --- 4 GB VRAM defaults (slightly trimmed vs the 3D Splat.js defaults;
    # override per call via Train2D(...) options, e.g. on bigger GPUs) ---
    # Training images stay off-GPU unless the whole set is tiny (was: 1.5 GB
    # budget - on a 4 GB card that alone could push a run into paging).
    gpuImageBudgetGB: float = 0.4
    # Seed/buffer ceiling aligned with the 2D cap law in SplatJS2DTrainer
    # (was: 600k seed cap; cap law elsewhere reaches 700k-1.05M splats).
    maxGaussians: int = 450000
    # Difix rounds are the peak-VRAM moments (model + activations + pseudo
    # pool on top of live trainer state): smaller views, smaller pool.
    # (Round count itself is VRAM-capped in SplatJSTrainer._SetupDifix:
    # 1 round on <5 GiB, 2 on <9 GiB - see SplatJSConfig.difixVramCap.)
    difixViews: int = 16        # was 24
    difixMaxDim: int = 768      # was 1024
    difixMaxViews: int = 64     # was 96

    # tiled torch ray-splat renderer (backend="torch" only)
    tileSize: int = 16
    tileBatchElems: int = 2_000_000   # bound on B * pixels-per-tile * splats-per-tile
    rayEps: float = 1e-5
    checkpointTiles: bool = True      # trade compute for autograd memory


# --------------------------------------------------------------------------- orientations from features

def _MatToQuat(R):
    """Rotation matrices (N,3,3) -> quaternions (N,4) wxyz (splatjs convention)."""
    R = np.asarray(R, dtype=np.float64)
    try:
        from scipy.spatial.transform import Rotation
        q = Rotation.from_matrix(R).as_quat()          # xyzw
        return np.column_stack([q[:, 3], q[:, 0], q[:, 1], q[:, 2]])
    except Exception:
        out = np.zeros((len(R), 4))
        for i, m in enumerate(R):
            t = np.trace(m)
            if t > 0:
                s = math.sqrt(t + 1.0) * 2
                out[i] = [0.25 * s, (m[2, 1] - m[1, 2]) / s,
                          (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
            elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
                s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
                out[i] = [(m[2, 1] - m[1, 2]) / s, 0.25 * s,
                          (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
            elif m[1, 1] > m[2, 2]:
                s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
                out[i] = [(m[0, 2] - m[2, 0]) / s, (m[1, 0] + m[2, 1]) / s,
                          0.25 * s, (m[1, 2] + m[2, 1]) / s]
            else:
                s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
                out[i] = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                          (m[1, 2] + m[2, 1]) / s, 0.25 * s]
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n > 0, n, 1.0)


def _Knn(xyz, k):
    """(dist, idx) of the k nearest neighbours (incl. self) for every point."""
    n = len(xyz)
    k = max(1, min(k, n))
    if cKDTree is not None:
        d, idx = cKDTree(xyz).query(xyz, k=k)
        return np.atleast_2d(d), np.atleast_2d(idx)
    t = torch.from_numpy(np.asarray(xyz, dtype=np.float32))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t = t.to(dev)
    idx = torch.empty((n, k), dtype=torch.long)
    dist = torch.empty((n, k))
    for s in range(0, n, 1024):
        d = torch.cdist(t[s:s + 1024], t)
        v, i = d.topk(k, dim=1, largest=False)
        dist[s:s + 1024] = v.cpu()
        idx[s:s + 1024] = i.cpu()
    return dist.numpy().astype(np.float64), idx.numpy()


def _EstimateOrientations(xyz, trackLen=None, neighbors=16):
    """Local surface frame per SfM feature point, from weighted PCA of its
    neighbours. Returns (R (N,3,3) with columns [t_u, t_v, n], aniso (N,2)
    in-plane scale ratios, nnDist (N,)). Degenerate neighbourhoods fall back
    to the identity frame with ratio 1."""
    xyz = np.asarray(xyz, dtype=np.float64)
    n = len(xyz)
    R = np.tile(np.eye(3), (n, 1, 1))
    aniso = np.ones((n, 2))
    if n < 4:
        return R, aniso, np.full(n, 1e-3)
    dist, idx = _Knn(xyz, neighbors + 1)
    nn = dist[:, 1] if dist.shape[1] > 1 else dist[:, 0]
    if trackLen is not None:
        wAll = np.sqrt(np.clip(np.asarray(trackLen, dtype=np.float64), 1.0, None))
    else:
        wAll = np.ones(n)
    block = 8192
    for s in range(0, n, block):
        e = min(n, s + block)
        neigh = xyz[idx[s:e]]                                   # (B,k,3)
        w = wAll[idx[s:e]]                                      # (B,k)
        wsum = np.maximum(w.sum(1, keepdims=True), 1e-12)
        mean = (neigh * w[:, :, None]).sum(1) / wsum
        cen = neigh - mean[:, None, :]
        cov = np.einsum("bk,bki,bkj->bij", w, cen, cen) / wsum[:, :, None]
        evals, evecs = np.linalg.eigh(cov)                      # ascending
        nrm = evecs[:, :, 0]
        u = evecs[:, :, 2] - nrm * (evecs[:, :, 2] * nrm).sum(1, keepdims=True)
        un = np.linalg.norm(u, axis=1, keepdims=True)
        ok = (un[:, 0] > 1e-8) & (evals[:, 2] > 1e-18)
        u = np.where(un > 1e-12, u / np.maximum(un, 1e-12), evecs[:, :, 1])
        v = np.cross(nrm, u)
        lamU = np.einsum("bi,bij,bj->b", u, cov, u)
        lamV = np.einsum("bi,bij,bj->b", v, cov, v)
        meanLam = 0.5 * (lamU + lamV)
        ratio = np.ones((e - s, 2))
        good = ok & (meanLam > 1e-18)
        if good.any():
            ratio[good] = np.clip(np.sqrt(np.stack([lamU[good], lamV[good]], 1)
                                          / meanLam[good][:, None]), 0.3, 3.0)
        Rb = np.stack([u, v, nrm], axis=2)                      # columns
        R[s:e] = np.where(ok[:, None, None], Rb, np.eye(3))
        aniso[s:e] = ratio
    return R, aniso, nn


def SeedGaussians2D(xyz, rgb, trackLen=None, initTarget=None, maxGaussians=600000,
                    seed=777, cfg=None):
    """Splat.js SeedGaussians() clone law, seeding discs instead of ellipsoids:
    same shuffle, same target/clone-cap law, same 0.7*nn scale law and
    logit(0.35) opacity - but quaternions come from the SfM feature geometry
    (_EstimateOrientations), scales are 2D/anisotropic, clones jitter inside
    the tangent plane, and the third scale axis is pinned at the thickness
    floor. Returns the same model dict shape as splatjs.SeedGaussians."""
    cfg = cfg or TwoDGSConfig()
    xyz = np.asarray(xyz, dtype=np.float64)
    rgb = np.asarray(rgb, dtype=np.float64)
    nPts = len(xyz)
    if nPts < 8:
        raise RuntimeError(f"only {nPts} seed points - run SfM / glostuff.SeedPoints first")
    order = np.random.default_rng(seed).permutation(nPts)
    xyz, rgb = xyz[order], rgb[order]
    if trackLen is not None:
        trackLen = np.asarray(trackLen)[order]

    center = xyz.mean(0)
    dists = np.linalg.norm(xyz - center, axis=1)
    radius = max(1e-3, float(np.sort(dists)[min(nPts - 1, int(nPts * 0.9))]))

    if cfg.initNormal == "pca":
        Rall, aniso, nn = _EstimateOrientations(xyz, trackLen, cfg.pcaNeighbors)
    elif cfg.initNormal == "identity":
        Rall = np.tile(np.eye(3), (nPts, 1, 1))
        aniso = np.ones((nPts, 2))
        nn = _NearestNeighborDist(xyz, radius / 24)
    else:
        raise ValueError(f"initNormal must be 'pca' or 'identity', got {cfg.initNormal!r}")

    # session.js seed() law
    # for 4 GB cards (growth refills toward the cap during training anyway)
    target = initTarget or min(240000, max(60000, nPts * 8))
    cloneCap = 200 if nPts < 5000 else 24
    clones = min(cloneCap, max(2, round(target / nPts) - 1))
    perPoint = 1 + clones
    n = min(maxGaussians, nPts * perPoint)
    usePts = int(math.ceil(n / perPoint))

    rng = np.random.default_rng(seed)
    minS, maxS = radius * 3e-4, radius * 0.05
    sIso = np.clip(nn[:usePts] * 0.7, minS, maxS)
    s0 = np.clip(sIso * aniso[:usePts, 0], minS, maxS)
    s1 = np.clip(sIso * aniso[:usePts, 1], minS, maxS)

    pos = np.repeat(xyz[:usePts], perPoint, axis=0)
    s0Rep, s1Rep = np.repeat(s0, perPoint), np.repeat(s1, perPoint)
    Rrep = np.repeat(Rall[:usePts], perPoint, axis=0)
    isClone = np.tile(np.arange(perPoint) > 0, usePts)
    shrink = np.where(isClone, 0.8, 1.0)

    # in-plane jitter for clones: uniform in the tangent plane, 0 along n
    loc = (rng.random((len(pos), 2)) - 0.5) * 2 * 0.6 * np.stack([s0Rep, s1Rep], 1)
    loc = np.where(isClone[:, None], loc, 0.0)
    pos = pos + np.einsum("nij,nj->ni", Rrep,
                          np.column_stack([loc, np.zeros(len(pos))]))

    logScale = np.column_stack([
        np.log(s0Rep * shrink),
        np.log(s1Rep * shrink),
        np.full(len(pos), math.log(radius * cfg.thicknessFrac)),
    ])
    col = np.repeat(np.clip(rgb[:usePts], 0.02, 0.98), perPoint, axis=0)
    colorLogit = np.log(col / (1 - col))
    quat = _MatToQuat(Rrep)
    opa = np.full(len(pos), _logit(0.35))

    pos, logScale, quat, colorLogit, opa = (a[:n] for a in (pos, logScale, quat, colorLogit, opa))
    print(f"initialized {n} 2D Gaussians from {nPts} feature points "
          f"({clones} clones each, scene radius {radius:.3f}, "
          f"initNormal={cfg.initNormal})")
    return dict(xyz=pos, logScale=logScale, quat=quat, colorLogit=colorLogit,
                opaLogit=opa, n=int(n), center=center, radius=radius)


# --------------------------------------------------------------------------- ray-splat renderer

_surfel = None
_surfelTried = False


def _LoadSurfel():
    """Import diff-surfel-rasterization once. Returns (Settings, Rasterizer)
    or None (with a one-time notice) when the extension is not installed."""
    global _surfel, _surfelTried
    if _surfelTried:
        return _surfel
    _surfelTried = True
    try:
        from diff_surfel_rasterization import (GaussianRasterizationSettings,
                                                GaussianRasterizer)
        _surfel = (GaussianRasterizationSettings, GaussianRasterizer)
        print("2DGS backend: diff-surfel-rasterization (CUDA surfel kernel)")
    except Exception as e:
        print(f"2DGS backend: diff-surfel-rasterization unavailable "
              f"({type(e).__name__}: {e}); falling back to the torch renderer. "
              f"Install: pip install git+https://github.com/hbb1/diff-surfel-rasterization.git")
        _surfel = None
    return _surfel


def _SurfelOk(backend, device):
    """Whether to use the CUDA surfel kernel for this call. An explicit
    backend="surfel" that cannot be honoured raises (loud > silent wrong)."""
    if backend == "torch":
        return False
    if not torch.is_tensor(device) and not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type != "cuda":
        if backend == "surfel":
            raise RuntimeError("backend='surfel' needs CUDA tensors (diff-surfel-rasterization is CUDA-only)")
        return False
    ok = _LoadSurfel() is not None
    if backend == "surfel" and not ok:
        raise RuntimeError(
            "backend='surfel' but diff-surfel-rasterization is not installed. "
            "Install: pip install git+https://github.com/hbb1/diff-surfel-rasterization.git "
            "(needs CUDA toolkit + MSVC matching your torch build), or use backend='torch'/'auto'.")
    return ok


def _tile_forward(Pnt, U, V, Col, opa, su, sv, dirs, mask,
                  campos, fwd, bg, znear, zfar, eps):
    """Front-to-back compositing for a batch of tiles.
    Pnt/U/V/Col (B,S,3), opa/su/sv (B,S), dirs (B,P,3), mask (B,S) bool.
    U = t_u*s_u, V = t_v*s_v (scaled tangents). Returns
    rgb, depth, normal, accum, distortion, each (B,P[,3])."""
    NvRaw = torch.cross(U, V, dim=2)
    Nv = NvRaw / NvRaw.norm(dim=2, keepdim=True).clamp_min(1e-12)
    rel = Pnt - campos                                     # centre - camera, (B,S,3)
    denom = torch.einsum("bsi,bpi->bps", Nv, dirs)          # dot(n, ray), (B,P,S)
    num = (Nv * rel).sum(2)                                 # (B,S)
    okD = denom.abs() > eps
    denomSafe = torch.where(okD, denom, torch.ones_like(denom))
    t = num[:, None, :] / denomSafe                         # ray parameter of hit
    hz = t * torch.einsum("bpi,i->bp", dirs, fwd)[:, :, None]   # camera-space z of hit
    valid = (mask[:, None, :] & okD & (hz > znear) & (hz < zfar)
             & torch.isfinite(t))
    t = torch.where(valid, t, torch.zeros_like(t))
    local = t[..., None] * dirs[:, :, None, :] - rel[:, None, :, :]   # hit - centre
    uc = torch.where(valid,
                     (local * U[:, None]).sum(-1) / (su * su)[:, None].clamp_min(1e-24),
                     torch.zeros_like(t))
    vc = torch.where(valid,
                     (local * V[:, None]).sum(-1) / (sv * sv)[:, None].clamp_min(1e-24),
                     torch.zeros_like(t))
    pow2 = uc * uc + vc * vc
    G = torch.exp(-0.5 * pow2) * (pow2 <= 9.0)
    alpha = torch.where(valid, opa[:, None, :] * G, torch.zeros_like(t)).clamp_(0.0, 0.9999)

    Tc = torch.cumprod(1.0 - alpha, dim=2)
    Tbefore = torch.cat([torch.ones_like(alpha[:, :, :1]), Tc[:, :, :-1]], dim=2)
    w = alpha * Tbefore                                     # (B,P,S)
    accum = w.sum(2)                                        # (B,P)
    rgb = torch.einsum("bps,bsc->bpc", w, Col) + (1.0 - accum)[..., None] * bg

    accSafe = accum.clamp_min(1e-6)
    depth = torch.where(accum > 1e-6, (w * t).sum(2) / accSafe, torch.zeros_like(accum))

    nFace = torch.where((denom > 0)[..., None], -Nv[:, None], Nv[:, None])
    nAcc = torch.einsum("bps,bpsc->bpc", w, nFace) / accSafe[..., None]
    normal = torch.where((accum > 1e-6)[..., None],
                         nAcc / nAcc.norm(dim=2, keepdim=True).clamp_min(1e-12),
                         torch.zeros_like(nAcc))

    # depth distortion: sum_{i<j} w_i w_j (z_j - z_i) via cumulative sums, O(S)
    Wex = torch.cumsum(w, dim=2) - w
    Zex = torch.cumsum(w * t, dim=2) - w * t
    Dpair = (w * (t * Wex - Zex)).sum(2)
    distortion = torch.where(accum > 1e-6,
                             2.0 * Dpair / (accum * accum).clamp_min(1e-12),
                             torch.zeros_like(accum)).clamp_min(0.0)
    return rgb, depth, normal, accum, distortion


def _RayMap(fx, fy, cx, cy, W, H, Rwc, device, dtype):
    """Unit world ray directions (H,W,3) for a pinhole camera."""
    ys, xs = torch.meshgrid(torch.arange(H, device=device, dtype=dtype),
                            torch.arange(W, device=device, dtype=dtype),
                            indexing="ij")
    dcam = torch.stack([(xs - cx) / fx, (ys - cy) / fy,
                        torch.ones_like(xs)], dim=-1)
    dcam = dcam / dcam.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return dcam @ Rwc                                       # row-vector form


def _Render2DCore(xyz, quat, logScale, colorLogit, opaLogit, sh, activeSh,
                  fx, fy, cx, cy, W, H, Rwc, twc, campos,
                  tileSize=16, batchElems=2_000_000, checkpoint=True,
                  znear=0.01, zfar=100.0, rayEps=1e-5, rayMap=None):
    """Ray-splat render. Returns (img (3,H,W), aux) where aux has depth
    (1,H,W) metric expected depth along the ray, normal (3,H,W) world-space
    blended normals, accum (1,H,W), distortion (1,H,W), rays (H,W,3),
    campos, radii (N,) approx projected radius in px, visibility (N,)."""
    dev, dtype = xyz.device, xyz.dtype
    W, H = int(W), int(H)
    bg = torch.zeros(3, device=dev, dtype=dtype)
    nAll = xyz.shape[0]
    radii = torch.zeros(nAll, device=dev)
    visibility = torch.zeros(nAll, dtype=torch.bool, device=dev)
    if rayMap is None:
        rayMap = _RayMap(fx, fy, cx, cy, W, H, Rwc, dev, dtype)
    aux0 = dict(depth=torch.zeros(1, H, W, device=dev, dtype=dtype),
                normal=torch.zeros(3, H, W, device=dev, dtype=dtype),
                accum=torch.zeros(1, H, W, device=dev, dtype=dtype),
                distortion=torch.zeros(1, H, W, device=dev, dtype=dtype),
                rays=rayMap, campos=campos, radii=radii, visibility=visibility)
    if nAll == 0:
        return torch.zeros(3, H, W, device=dev, dtype=dtype), aux0

    R = _QuatToMat(F.normalize(quat.float(), dim=1)).to(dtype)
    su = torch.exp(logScale[:, 0].float()).to(dtype)
    sv = torch.exp(logScale[:, 1].float()).to(dtype)
    Uall = R[:, :, 0] * su[:, None]
    Vall = R[:, :, 1] * sv[:, None]

    col = torch.sigmoid(colorLogit.float())
    if sh is not None and activeSh > 0:
        dirsV = xyz - campos[None]
        dirsV = dirsV / dirsV.norm(dim=1, keepdim=True).clamp_min(1e-9)
        col = col + _ShRest(sh.float(), dirsV, activeSh)
    col = col.clamp_min(0.0).to(dtype)
    opaAll = torch.sigmoid(opaLogit.float().reshape(-1)).to(dtype)

    # --- screen-space tile assignment from the projected disc AABB
    centresCam = xyz @ Rwc.T + twc
    zc = centresCam[:, 2]
    fMean = 0.5 * (fx + fy)
    radii = torch.where(zc > znear,
                        3.0 * torch.maximum(su, sv) * fMean / zc.clamp_min(1e-6),
                        torch.zeros_like(zc))
    ext = torch.stack([torch.zeros_like(xyz), 3 * Uall, -3 * Uall,
                       3 * Vall, -3 * Vall], dim=1)                    # (N,5,3)
    extCam = (xyz[:, None, :] + ext) @ Rwc.T + twc
    ez = extCam[..., 2].clamp_min(znear * 0.1)
    px = fx * extCam[..., 0] / ez + cx
    py = fy * extCam[..., 1] / ez + cy
    minx = px.amin(1).floor() - 1
    maxx = px.amax(1).ceil() + 1
    miny = py.amin(1).floor() - 1
    maxy = py.amax(1).ceil() + 1
    inScreen = ((zc > znear) & (zc < zfar) & (maxx >= 0) & (minx < W)
                & (maxy >= 0) & (miny < H))
    visibility = inScreen.clone()
    vidx = torch.nonzero(inScreen).squeeze(1)
    radii = radii.detach()
    if vidx.numel() == 0:
        return torch.zeros(3, H, W, device=dev, dtype=dtype), \
            {**aux0, "radii": radii, "visibility": visibility}

    T = int(tileSize)
    nTX, nTY = (W + T - 1) // T, (H + T - 1) // T
    tx0 = (minx[vidx] / T).floor().long().clamp_(0, nTX - 1)
    tx1 = (maxx[vidx] / T).floor().long().clamp_(0, nTX - 1)
    ty0 = (miny[vidx] / T).floor().long().clamp_(0, nTY - 1)
    ty1 = (maxy[vidx] / T).floor().long().clamp_(0, nTY - 1)
    counts = ((tx1 - tx0 + 1) * (ty1 - ty0 + 1))
    Nv = vidx.numel()

    total = int(counts.sum())
    splatIdx = torch.repeat_interleave(torch.arange(Nv, device=dev), counts)
    starts = torch.zeros(Nv, dtype=torch.long, device=dev)
    starts[1:] = torch.cumsum(counts, 0)[:-1]
    offs = torch.arange(total, device=dev) - torch.repeat_interleave(starts, counts)
    tw = (tx1 - tx0 + 1)
    dxT = offs % tw[splatIdx]
    dyT = offs // tw[splatIdx]
    tileId = (ty0[splatIdx] + dyT) * nTX + (tx0[splatIdx] + dxT)

    zv = zc[vidx]
    rank = torch.empty(Nv, dtype=torch.long, device=dev)
    rank[torch.argsort(zv)] = torch.arange(Nv, device=dev)
    key = tileId * (Nv + 1) + rank[splatIdx]
    order = torch.argsort(key, stable=True)
    splatSorted = splatIdx[order]
    tileSorted = tileId[order]
    tilesUniq, tileCounts = torch.unique_consecutive(tileSorted, return_counts=True)
    tileStarts = torch.zeros(len(tilesUniq), dtype=torch.long, device=dev)
    if len(tilesUniq) > 1:
        tileStarts[1:] = torch.cumsum(tileCounts, 0)[:-1]
    tileCountsL = tileCounts.tolist()
    tileStartsL = tileStarts.tolist()
    tilesL = tilesUniq.tolist()

    # subset splat tensors to the visible ones
    Pnt = xyz[vidx]
    Ug, Vg = Uall[vidx], Vall[vidx]
    Colg, opag = col[vidx], opaAll[vidx]
    sug, svg = su[vidx], sv[vidx]
    fwd = Rwc[2].float()

    HW = H * W
    imgF = torch.zeros(HW, 3, device=dev, dtype=dtype)
    depF = torch.zeros(HW, device=dev, dtype=dtype)
    norF = torch.zeros(HW, 3, device=dev, dtype=dtype)
    accF = torch.zeros(HW, device=dev, dtype=dtype)
    disF = torch.zeros(HW, device=dev, dtype=dtype)
    rayFlat = rayMap.reshape(HW, 3)

    P = T * T
    dyOff = torch.arange(T, device=dev)
    b = 0
    nTiles = len(tilesL)
    while b < nTiles:
        # grow the batch while B * P * S_max stays within the element budget
        e = b
        sMax = 0
        while e < nTiles:
            sMax = max(sMax, tileCountsL[e])
            if (e - b + 1) * P * max(sMax, 1) > batchElems and e > b:
                sMax = max(tileCountsL[b:e + 1])
                break
            e += 1
        e = min(e + 1, nTiles) if e < nTiles else nTiles
        B = e - b
        sMax = max(tileCountsL[b:e])
        idxMat = torch.zeros(B, sMax, dtype=torch.long, device=dev)
        maskMat = torch.zeros(B, sMax, dtype=torch.bool, device=dev)
        for j in range(B):
            st, cn = tileStartsL[b + j], tileCountsL[b + j]
            if cn:
                idxMat[j, :cn] = splatSorted[st:st + cn]
                maskMat[j, :cn] = True
        tids = tilesUniq[b:e]
        tyv, txv = tids // nTX, tids % nTX
        yy = (tyv[:, None] * T + dyOff[None, :])                                # (B,T)
        xx = (txv[:, None] * T + torch.arange(T, device=dev)[None, :])
        pixY = yy.repeat_interleave(T, dim=1)
        pixX = xx.repeat(1, T)
        pixValid = (pixY < H) & (pixX < W)
        pixIdx = (pixY.clamp(max=H - 1) * W + pixX.clamp(max=W - 1))
        dirsB = rayFlat[pixIdx]

        gPnt, gU, gV = Pnt[idxMat], Ug[idxMat], Vg[idxMat]
        gCol, gOpa = Colg[idxMat], opag[idxMat]
        gSu, gSv = sug[idxMat], svg[idxMat]

        def _run(p_, u_, v_, c_, o_, su_, sv_, d_, m_):
            return _tile_forward(p_, u_, v_, c_, o_, su_, sv_, d_, m_,
                                 campos, fwd, bg, znear, zfar, rayEps)

        if checkpoint and torch.is_grad_enabled() and gPnt.requires_grad:
            rgb, dep, nor, acc, dis = torch.utils.checkpoint.checkpoint(
                _run, gPnt, gU, gV, gCol, gOpa, gSu, gSv, dirsB, maskMat,
                use_reentrant=False)
        else:
            rgb, dep, nor, acc, dis = _run(gPnt, gU, gV, gCol, gOpa,
                                           gSu, gSv, dirsB, maskMat)
        sel = pixValid.reshape(-1)
        flatIdx = pixIdx.reshape(-1)[sel]
        imgF = imgF.index_copy(0, flatIdx, rgb.reshape(-1, 3)[sel])
        depF = depF.index_copy(0, flatIdx, dep.reshape(-1)[sel])
        norF = norF.index_copy(0, flatIdx, nor.reshape(-1, 3)[sel])
        accF = accF.index_copy(0, flatIdx, acc.reshape(-1)[sel])
        disF = disF.index_copy(0, flatIdx, dis.reshape(-1)[sel])
        b = e

    img = imgF.reshape(H, W, 3).permute(2, 0, 1).contiguous()
    aux = dict(depth=depF.reshape(1, H, W),
               normal=norF.reshape(H, W, 3).permute(2, 0, 1).contiguous(),
               accum=accF.reshape(1, H, W),
               distortion=disF.reshape(1, H, W),
               rays=rayMap, campos=campos, radii=radii, visibility=visibility)
    return img, aux


def _RenderSurfelCore(xyz, quat, logScale, colorLogit, opaLogit, sh, activeSh,
                      fx, fy, cx, cy, W, H, Rwc, twc, campos,
                      znear=0.01, zfar=100.0, rayMap=None):
    """diff-surfel-rasterization render with the same return contract as
    _Render2DCore: (img (3,H,W), aux). The kernel returns colour plus a
    7-channel map [expected-depth-weighted-sum, alpha, cam-normal(3),
    median depth, distortion]; this converts it to ray-parameter expected
    depth, world normals, and a distortion value in depth units.

    Distortion conversion: the kernel accumulates pairwise squared gaps in
    perspective depth m(z) = far/(far-near) * (1 - near/z) with its
    hard-coded near_n=0.2, far_n=100 (auxiliary.h). Linearising at the
    expected depth z, dm/dz = (100/99.8)*0.2/z^2, so an RMS depth gap is
    sqrt(D/accum^2) * z^2 / 0.2004 - the same units/kind of quantity the
    torch backend reports (L1 mean gap there, RMS gap here)."""
    Settings, Rasterizer = _LoadSurfel()
    dev = xyz.device
    dtype = torch.float32
    W, H = int(W), int(H)
    if rayMap is None:
        rayMap = _RayMap(fx, fy, cx, cy, W, H, Rwc.float(), dev, dtype)
    nAll = xyz.shape[0]
    if nAll == 0:
        aux0 = dict(depth=torch.zeros(1, H, W, device=dev, dtype=dtype),
                    normal=torch.zeros(3, H, W, device=dev, dtype=dtype),
                    accum=torch.zeros(1, H, W, device=dev, dtype=dtype),
                    distortion=torch.zeros(1, H, W, device=dev, dtype=dtype),
                    rays=rayMap, campos=campos.float(),
                    radii=torch.zeros(0, device=dev),
                    visibility=torch.zeros(0, dtype=torch.bool, device=dev))
        return torch.zeros(3, H, W, device=dev, dtype=dtype), aux0

    col = torch.sigmoid(colorLogit.float())
    if sh is not None and activeSh > 0:
        dirsV = xyz.float() - campos.float()[None]
        dirsV = dirsV / dirsV.norm(dim=1, keepdim=True).clamp_min(1e-9)
        col = col + _ShRest(sh.float(), dirsV, activeSh)
    col = col.clamp_min(0.0).contiguous()

    W2C = torch.eye(4, device=dev, dtype=dtype)
    W2C[:3, :3] = Rwc.float()
    W2C[:3, 3] = twc.float()
    P = torch.zeros(4, 4, device=dev, dtype=dtype)
    P[0, 0] = 2 * fx / W
    P[1, 1] = 2 * fy / H
    P[0, 2] = 2 * cx / W - 1
    P[1, 2] = 2 * cy / H - 1
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    P[3, 2] = 1.0
    settings = Settings(
        image_height=H, image_width=W,
        tanfovx=W / (2 * fx), tanfovy=H / (2 * fy),
        bg=torch.zeros(3, device=dev, dtype=dtype), scale_modifier=1.0,
        viewmatrix=W2C.T.contiguous(), projmatrix=(P @ W2C).T.contiguous(),
        sh_degree=0, campos=campos.float(),
        prefiltered=False, debug=False)
    means2D = torch.zeros_like(xyz.float(), requires_grad=True)
    img, radii, allmap = Rasterizer(settings)(
        means3D=xyz.float(), means2D=means2D, shs=None,
        colors_precomp=col,
        opacities=torch.sigmoid(opaLogit.float().reshape(-1))[:, None].contiguous(),
        scales=torch.exp(logScale[:, :2].float()).contiguous(),
        rotations=F.normalize(quat.float(), dim=1).contiguous(),
        cov3D_precomp=None,
    )

    accum = allmap[1:2]                                    # (1,H,W)
    has = accum > 1e-6
    accSafe = accum.clamp_min(1e-6)
    zExp = torch.where(has, allmap[0:1] / accSafe, torch.zeros_like(accum))
    zExp = torch.nan_to_num(zExp, nan=0.0, posinf=0.0, neginf=0.0)
    fwd = Rwc[2].float()
    cosang = (rayMap.float() @ fwd).clamp_min(1e-6)        # (H,W)
    depth = torch.where(has, zExp / cosang[None], torch.zeros_like(zExp))

    nCam = allmap[2:5].permute(1, 2, 0)                    # (H,W,3) camera space
    nWorld = nCam @ Rwc.float()                            # -> world space (rows)
    nWorld = nWorld / nWorld.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    normal = torch.where(has[0][..., None], nWorld, torch.zeros_like(nWorld))
    normal = normal.permute(2, 0, 1).contiguous()

    dHatM = torch.where(has, allmap[6:7].clamp_min(0.0) / (accum * accum).clamp_min(1e-12),
                        torch.zeros_like(accum))
    distortion = (torch.sqrt(dHatM + 1e-12) * zExp.clamp_min(0.2) ** 2 / 0.2004)
    distortion = torch.where(has, distortion, torch.zeros_like(distortion))

    aux = dict(depth=depth, normal=normal, accum=accum,
               distortion=distortion, rays=rayMap, campos=campos.float(),
               radii=radii.float(), visibility=radii > 0)
    return img.float(), aux


def Render2DGS(xyz, quat, logScale, colorLogit, opaLogit, sh=None, activeSh=0,
               fx=0.0, fy=0.0, cx=0.0, cy=0.0, width=0, height=0, w2c=None,
               tileSize=16, batchElems=2_000_000, checkpointTiles=False,
               znear=0.01, zfar=100.0, rayEps=1e-5, backend="auto"):
    """Standalone 2DGS render (used by gaussplat.GaussianSplat.Render2D).
    w2c: (4,4) or (3,4) world->camera tensor/array. Returns (img (3,H,W), aux).
    backend: "surfel" (diff-surfel-rasterization CUDA) | "torch" | "auto"."""
    xyz = torch.as_tensor(xyz)
    dev = xyz.device
    w2cT = torch.as_tensor(w2c, dtype=torch.float32, device=dev)
    Rwc = w2cT[:3, :3].float()
    twc = w2cT[:3, 3].float()
    campos = (-Rwc.T @ twc).to(xyz.dtype)
    if _SurfelOk(backend, dev):
        return _RenderSurfelCore(
            xyz, torch.as_tensor(quat), torch.as_tensor(logScale),
            torch.as_tensor(colorLogit), torch.as_tensor(opaLogit),
            None if sh is None else torch.as_tensor(sh), int(activeSh),
            float(fx), float(fy), float(cx), float(cy), int(width), int(height),
            Rwc, twc, campos, znear=float(znear), zfar=float(zfar))
    return _Render2DCore(
        xyz, torch.as_tensor(quat), torch.as_tensor(logScale),
        torch.as_tensor(colorLogit), torch.as_tensor(opaLogit),
        None if sh is None else torch.as_tensor(sh), int(activeSh),
        float(fx), float(fy), float(cx), float(cy), int(width), int(height),
        Rwc.to(xyz.dtype), twc.to(xyz.dtype), campos,
        tileSize=int(tileSize), batchElems=int(batchElems),
        checkpoint=bool(checkpointTiles), znear=float(znear),
        zfar=float(zfar), rayEps=float(rayEps))


# --------------------------------------------------------------------------- trainer

class SplatJS2DTrainer(SplatJSTrainer):
    """SplatJSTrainer with ray-splat rendering and the 2DGS geometric losses.
    All Splat.js machinery (Adam, MCMC noise/relocate/grow, capacity, depth
    prior, Difix rounds, PLY export) is inherited; only _Rasterize, _Jitter,
    _Noise and _GeomLoss differ."""

    def __init__(self, model, cams, images, config=None, device="cuda",
                 depthPriors=None, refiner=None):
        if config is None:
            config = TwoDGSConfig()
        elif not isinstance(config, TwoDGSConfig):
            keep = {f.name: getattr(config, f.name) for f in fields(SplatJSConfig)}
            config = TwoDGSConfig.From(**keep)
        if config.maxSplats is None:
            # 2D cap law (base class: max(150k, min(2M, iters*35)) - up to
            # 700k buffers at 20k iters overflows 4 GB cards late in training
            # as the count grows into the cap): slightly trimmed, still
            # horizon-scaling, with a 450k ceiling. Explicit maxSplats wins.
            config.maxSplats = int(min(450000, max(150000, round(config.maxIters * 25))))
        super().__init__(model, cams, images, config, device,
                         depthPriors=depthPriors, refiner=refiner)
        self.lastNormalErr = None
        self.lastDistortionErr = None

    # -- rendering: same contract as SplatJSTrainer._Rasterize
    def _Rasterize(self, cam, xyz, logScale, quat, colorLogit, opaLogit, sh,
                   activeSh, wantDepth=False):
        self._lastAux = None
        cfg = self.cfg
        rays = cam.get("_rays2d")
        Rwc = torch.as_tensor(np.asarray(cam["R"]), dtype=torch.float32,
                              device=self.device)
        twc = torch.as_tensor(np.asarray(cam["t"]), dtype=torch.float32,
                              device=self.device)
        if rays is None:
            rays = _RayMap(cam["fx"], cam["fy"], cam["cx"], cam["cy"],
                           int(cam["w"]), int(cam["h"]), Rwc, self.device,
                           torch.float32)
            try:
                cam["_rays2d"] = rays
            except Exception:
                pass
        if _SurfelOk(getattr(cfg, "backend", "auto"), self.device):
            img, aux = _RenderSurfelCore(
                xyz, quat, logScale, colorLogit, opaLogit, sh, activeSh,
                float(cam["fx"]), float(cam["fy"]), float(cam["cx"]),
                float(cam["cy"]), int(cam["w"]), int(cam["h"]),
                Rwc, twc, cam["campos"].float(),
                znear=cfg.znear, zfar=cfg.zfar, rayMap=rays)
        else:
            img, aux = _Render2DCore(
                xyz, quat, logScale, colorLogit, opaLogit, sh, activeSh,
                float(cam["fx"]), float(cam["fy"]), float(cam["cx"]),
                float(cam["cy"]), int(cam["w"]), int(cam["h"]),
                Rwc, twc, cam["campos"].float(),
                tileSize=cfg.tileSize, batchElems=cfg.tileBatchElems,
                checkpoint=cfg.checkpointTiles, znear=cfg.znear, zfar=cfg.zfar,
                rayEps=cfg.rayEps, rayMap=rays)
        self._lastAux = aux
        if wantDepth:
            return img, aux["depth"]
        return img

    # -- in-plane variants of the Splat.js moves
    def _Jitter(self, don):
        """Clone/split jitter inside the donor's tangent plane (the Splat.js
        _Jitter is isotropic in 3D; for a disc, moving along n would take it
        off the surface it represents)."""
        R = _QuatToMat(F.normalize(self.quat[don], dim=1))
        s = torch.exp(self.logScale[don][:, :2])
        e = torch.randn((don.numel(), 2), device=self.device, generator=self.gen) * s * 0.7
        loc = torch.cat([e, torch.zeros((don.numel(), 1), device=self.device)], dim=1)
        return self.xyz[don] + torch.einsum("nij,nj->ni", R, loc)

    def _Noise(self, n):
        """Langevin exploration restricted to the tangent plane: dead discs
        random-walk over the surface they should tile, never off it."""
        cfg = self.cfg
        if cfg.mcmcNoise <= 0:
            return
        opa = torch.sigmoid(self.opaLogit[:n].clamp(-9, 9))
        gate = torch.sigmoid(-100.0 * (opa - 0.005))
        idx = torch.nonzero(gate > 1e-4).squeeze(1)
        if idx.numel() == 0:
            return
        q = F.normalize(self.quat[idx], dim=1)
        R = _QuatToMat(q)
        s2 = torch.exp(2.0 * self.logScale[idx][:, :2])
        e = torch.randn((idx.numel(), 2), device=self.device, generator=self.gen)
        loc = torch.cat([s2 * e, torch.zeros((idx.numel(), 1), device=self.device)], dim=1)
        u = torch.einsum("nij,nj->ni", R, loc)
        self.xyz[idx] += cfg.mcmcNoise * self.PosLr() * gate[idx, None] * u

    # -- 2DGS geometric losses (called from SplatJSTrainer.Step via the hook)
    def _GeomLoss(self, aux, numel):
        cfg = self.cfg
        self.lastDistortionErr = None
        self.lastNormalErr = None
        total = 0.0
        accum = aux["accum"][0]
        depth = aux["depth"][0]
        mask = accum > 1e-3

        if cfg.distortionWeight > 0 and bool(mask.any()):
            ddim = aux["distortion"][0][mask] / max(self.radius, 1e-9)
            self.lastDistortionErr = ddim.mean().detach()
            total = total + cfg.distortionWeight * numel * ddim.mean()

        if (cfg.normalWeight > 0 and mask.any()
                and self.iter >= cfg.normalStartFrac * self.horizon):
            pts = aux["campos"] + depth[..., None] * aux["rays"]
            dx = pts[1:-1, 2:, :] - pts[1:-1, :-2, :]
            dy = pts[2:, 1:-1, :] - pts[:-2, 1:-1, :]
            nd = torch.cross(dx, dy, dim=-1)
            nd = nd / nd.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            nr = aux["normal"].permute(1, 2, 0)[1:-1, 1:-1]
            nr = nr / nr.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            nd = torch.where((nd * nr).sum(-1, keepdim=True) < 0, -nd, nd)
            mc = (mask[1:-1, 1:-1] & mask[1:-1, 2:] & mask[1:-1, :-2]
                  & mask[2:, 1:-1] & mask[:-2, 1:-1] & (depth[1:-1, 1:-1] > 0))
            if bool(mc.any()):
                dot = (nr * nd).sum(-1).clamp(-1.0, 1.0)
                nmean = ((1.0 - dot) * mc).sum() / mc.sum().clamp_min(1)
                self.lastNormalErr = nmean.detach()
                total = total + cfg.normalWeight * numel * nmean
        return total


# --------------------------------------------------------------------------- PLY / model conversion

def ParamsFromGaussianModel(model, device=None):
    """INRIA GaussianModel (e.g. loaded from a 2DGS PLY) -> trainer-style 2D
    parameter dict for Render2DGS. Colour logits are recovered by inverting
    the export law f_dc = (sigmoid(logit) - 0.5) / C0."""
    dev = torch.device(device) if device is not None else model.get_xyz.device
    xyz = model.get_xyz.detach().to(dev)
    quat = F.normalize(model.get_rotation.detach().float(), dim=1).to(dev)
    logScale = torch.log(model.get_scaling.detach().float().clamp_min(1e-12)).to(dev)
    fdc = model.get_features_dc.detach().float()[:, 0]
    p = (fdc * SH_C0 + 0.5).clamp(1e-4, 1 - 1e-4)
    colorLogit = torch.log(p / (1 - p)).to(dev)
    sh = model.get_features_rest.detach().float().to(dev)
    if sh.ndim != 3 or sh.shape[1] == 0:
        sh = None
        shDeg = 0
    else:
        shDeg = int(round(math.sqrt(sh.shape[1] + 1) - 1))
    o = model.get_opacity.detach().float().reshape(-1).clamp(1e-6, 1 - 1e-6)  # (N,1) -> (N,)
    opaLogit = torch.log(o / (1 - o)).to(dev)
    if logScale.shape[1] < 3:
        logScale = torch.cat([logScale, torch.full(
            (logScale.shape[0], 3 - logScale.shape[1]),
            math.log(1e-5), device=dev)], dim=1)
    return dict(xyz=xyz, quat=quat, logScale=logScale, colorLogit=colorLogit,
                opaLogit=opaLogit, sh=sh, shDeg=shDeg)


def Export2DPLY(params, path):
    """Write trainer-style 2D parameters as a standard INRIA PLY (scale_2 is
    the near-zero disc thickness). Splats below alpha 1/255 are dropped,
    matching SplatJSTrainer.ExportPLY."""
    from plyfile import PlyData, PlyElement
    xyz = params["xyz"]
    opa = params["opaLogit"]
    live = opa > math.log(1 / 254)
    idx = torch.nonzero(live).squeeze(1)
    q = F.normalize(params["quat"][idx], dim=1)
    fdc = (torch.sigmoid(params["colorLogit"][idx]) - 0.5) / SH_C0
    cols = [xyz[idx], torch.zeros_like(xyz[idx]), fdc]
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    sh = params.get("sh")
    if sh is not None and sh.shape[1] > 0:
        rest = sh[idx].transpose(1, 2).reshape(idx.numel(), -1)
        cols.append(rest)
        names += [f"f_rest_{k}" for k in range(rest.shape[1])]
    cols += [opa[idx, None], params["logScale"][idx], q]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = torch.cat(cols, dim=1).detach().cpu().numpy().astype(np.float32)
    arr = np.empty(data.shape[0], dtype=[(nm, "f4") for nm in names])
    for i, nm in enumerate(names):
        arr[nm] = data[:, i]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")]).write(str(path))
    return path


def TrainerParams(trainer):
    """Snapshot a live SplatJS2DTrainer’s buffers (live splats only) as a
    standalone parameter dict."""
    n = trainer.n
    dev = trainer.device
    xyz = trainer.xyz[:n].detach()
    live = torch.sigmoid(trainer.opaLogit[:n]) > 1 / 255
    idx = torch.nonzero(live).squeeze(1)
    sh = trainer.sh[:n][idx].detach().clone() if trainer.shK else None
    return dict(
        xyz=xyz[idx].clone(), quat=F.normalize(trainer.quat[:n][idx].detach(), dim=1).clone(),
        logScale=trainer.logScale[:n][idx].detach().clone(),
        colorLogit=trainer.colorLogit[:n][idx].detach().clone(),
        opaLogit=trainer.opaLogit[:n][idx].detach().clone(),
        sh=sh, shDeg=int(trainer.shDeg),
    )


# --------------------------------------------------------------------------- entry point

def TrainSplat2D(scenePath, outputPly, iterations=30000, sh_degree=3, device="cuda",
                 callback=None, **options):
    """2DGS twin of splatjs.TrainSplatJS: seed discs from the undistorted
    COLMAP scene's feature points (PCA surface frames - see SeedGaussians2D),
    train with the Splat.js recipe + 2DGS geometric losses, write a standard
    PLY (scale_2 ~ 0). scenePath = undistorted COLMAP scene (images/ +
    sparse/0). options: any TwoDGSConfig field."""
    cfg = TwoDGSConfig.From(maxIters=iterations, shDeg=sh_degree, **options)
    scene = LoadScene(scenePath)

    depthPriors = None
    if cfg.depthReg:
        try:
            from depthprior import BuildDepthPriors
            depthPriors = BuildDepthPriors(scene, cfg, device,
                                           cacheDir=Path(scenePath) / "depth_cache")
        except Exception as e:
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

    model = SeedGaussians2D(scene["xyz"], scene["rgb"], scene.get("trackLen"),
                            cfg.initTarget, cfg.maxGaussians, cfg=cfg)
    trainer = SplatJS2DTrainer(model, scene["cams"], scene["images"], cfg, device,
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
            if trainer.lastDistortionErr is not None:
                extra += f" | Distort: {trainer.lastDistortionErr.item():.4f}"
            if trainer.lastNormalErr is not None:
                extra += f" | Normal: {trainer.lastNormalErr.item():.4f}"
            if trainer.pseudoCams:
                extra += f" | Pseudo: {len(trainer.pseudoCams)}"
            print(f"Step {i:5d} | Loss: {loss.item():.6f} | PSNR: {psnr:5.2f} | "
                  f"Gaussians: {trainer.n} | {time.time() - t0:6.0f}s{extra}")

    trainer.ExportPLY(outputPly)
    return Path(outputPly), trainer
