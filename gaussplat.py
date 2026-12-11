from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import pycolmap
from gaussian_splatting import GaussianModel
from gaussian_splatting.dataset.colmap import ColmapCameraDataset
from gaussian_splatting.diff_gaussian_rasterization import (
    GaussianRasterizationSettings,
    GaussianRasterizer,
)

from plyfile import PlyData
from splatjs import TrainSplatJS
import math
import random

class GaussianSplat:

    def __init__(
        self,
        reconstruction,
        image_path,
        output_path,
        device="cuda",
        sh_degree=2,
    ):
        self.lambda_dssim = 0.2
        self.reconstruction = reconstruction

        self.imgPath = Path(image_path)
        self.outPath = Path(output_path)

        self.device = torch.device(device)
        self.shDegree = sh_degree

        self.outPath.mkdir(parents=True, exist_ok=True)

        self.splats = None
        # "3d" = Splat.js ellipsoids (default, unchanged); "2d" = 2D Gaussian
        # surfels (splat2d.py). _splat2d holds the raw 2D parameters when set.
        self.mode = "3d"
        self._splat2d = None
        self._twoD = {}

    @classmethod
    def FromPLY(cls, path, device="cuda", sh_degree=2, mode="2d"):

        self = cls.__new__(cls)

        self.lambda_dssim = 0.2
        self.reconstruction = None
        self.imgPath = None
        self.outPath = None

        self.device = torch.device(device)
        self.shDegree = sh_degree
        self.mode = mode
        self._splat2d = None
        self._twoD = {}

        self.splats = self.load_gaussian_ply(str(path))
        if mode == "2d":
            from splat2d import ParamsFromGaussianModel
            self._splat2d = ParamsFromGaussianModel(self.splats, str(self.device))

        return self

    @classmethod
    def FromPLY2D(cls, path, device="cuda"):
        """Load a 2DGS PLY (scale_2 ~ 0) for true ray-splat rendering via
        Render2D()/Render(). (FromPLY() now also defaults to mode="2d".)"""
        return cls.FromPLY(path, device=device, mode="2d")

    def Initialize(self):
        self.splats = GaussianModel(self.shDegree).to(self.device)
        scenePath = self.imgPath.parent
        sparsePath = scenePath / "sparse" / "0"
        self.undistortedPath = scenePath / "undistorted"
        sparseDir = self.undistortedPath / "sparse"
        
        
        if not self.undistortedPath.exists():
            pycolmap.undistort_images(
                output_path=str(self.undistortedPath),
                input_path=str(sparsePath),
                image_path=str(self.imgPath),
                output_type="COLMAP"
            )
        
        modelDir = sparseDir / "0"
        if not modelDir.exists():
            modelDir.mkdir(parents=True)
        
        for filePath in sparseDir.glob("*.bin"):
            filePath.rename(modelDir / filePath.name)

    def Render(self, camera, custom_w2c=None):
        # 2DGS models render through the ray-splat renderer; everything else
        # follows the original 3D path below, unchanged.
        if getattr(self, "mode", "3d") == "2d" and getattr(self, "_splat2d", None):
            return self.Render2D(camera, custom_w2c)

        means = self.splats.get_xyz
        quats = self.splats.get_rotation
        scales = self.splats.get_scaling
        opacities = self.splats.get_opacity

        shs = self.splats.get_features.contiguous()

        device = means.device
        dtype = means.dtype

        width = int(camera.image_width)
        height = int(camera.image_height)

        if custom_w2c is None:
            w2c = camera.view_matrix().to(device=device, dtype=dtype)
        else:
            w2c = custom_w2c.to(device=device, dtype=dtype)

        # camera.py is COLMAP-convention (x right, y down, z forward), the
        # same convention the rasteriser expects (cf. splatjs._BuildCam).
        viewmat = camera.view_matrix_with_roll().to(
            device=device,
            dtype=dtype
        ).T.contiguous()

        K = camera.K.to(device=device, dtype=dtype)

        tanfovx = width / (2.0 * K[0, 0].item())
        tanfovy = height / (2.0 * K[1, 1].item())

        znear = 0.01
        zfar = 100.0

        P = torch.zeros((4, 4), device=device, dtype=dtype)
        P[0, 0] = 1.0 / tanfovx
        P[1, 1] = 1.0 / tanfovy
        P[2, 2] = zfar / (zfar - znear)
        P[2, 3] = -(zfar * znear) / (zfar - znear)
        P[3, 2] = 1.0

        projmat = P.T.contiguous()
        full_proj = viewmat @ projmat

        campos = torch.linalg.inv(viewmat)[3, :3].contiguous()

        raster_settings = GaussianRasterizationSettings(
            image_height=height,
            image_width=width,
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=torch.zeros(3, device=device, dtype=dtype),
            scale_modifier=1.0,
            viewmatrix=viewmat,
            projmatrix=full_proj,
            sh_degree=int(self.splats.active_sh_degree),
            campos=campos,
            prefiltered=False,
            debug=False,
            antialiasing=False
        )

        rasterizer = GaussianRasterizer(
            raster_settings=raster_settings
        )

        means2D = torch.zeros_like(
            means,
            requires_grad=True
        )

        rendered_image, radii, depth_image = rasterizer(
            means3D=means,
            means2D=means2D,
            shs=shs,
            colors_precomp=None,
            opacities=opacities,
            scales=scales,
            rotations=quats,
            cov3D_precomp=None,
        )

        rendered_image = rendered_image.permute(
            1, 2, 0
        ).contiguous()

        info = {
            "radii": radii,
            "depth": depth_image,
            "means2D": means2D,
            "visibility": radii > 0,
        }

        return rendered_image, info

    def Train(
        self,
        iterations=7000,
        callback=None,
        mode="2d",
        **options,
    ):
        """Splat.js recipe (see splatjs.py): seed from the undistorted sparse
        cloud, train with MCMC relocation + growth (no pruning), export a
        standard PLY, and load it back as self.splats (a GaussianModel), so
        Render() and Save() work unchanged. options: any SplatJSConfig field,
        e.g. maxSplats=600_000 to bound VRAM on an 8 GB GPU.

        Also on by default (both degrade gracefully to plain Splat.js training
        if their dependencies are missing):
          depthReg=True  Depth Anything V2 depth prior (depthprior.py)
          difix=True     Difix3D+ novel-view distillation (difix.py)
        Pass depthReg=False / difix=False to get the previous behaviour exactly.
        mode="2d" (default) delegates to Train2D() (2D Gaussian Splatting,
        splat2d.py); mode="3d" is the original behaviour, exactly."""
        if mode == "2d":
            return self.Train2D(iterations=iterations, callback=callback, **options)
        if mode != "3d":
            raise ValueError(f'mode must be "3d" or "2d", got {mode!r}')
        self.Initialize()

        plyPath = self.outPath / "point_cloud.ply"
        plyPath, trainer = TrainSplatJS(
            self.undistortedPath,
            plyPath,
            iterations=iterations,
            sh_degree=self.shDegree,
            device=str(self.device),
            callback=callback,
            **options,
        )
        del trainer
        torch.cuda.empty_cache()

        self.splats = GaussianModel(self.shDegree).to(self.device)
        self.splats.load_ply(str(plyPath))
        print(f"Gaussians: {len(self.splats.get_xyz)}")

        self.mode = "3d"
        return self.splats

    # ------------------------------------------------------------- 2DGS (splat2d.py)

    def Train2D(
        self,
        iterations=7000,
        callback=None,
        **options,
    ):
        """2D Gaussian Splatting (see splat2d.py): same SfM seeding stage and
        Splat.js MCMC recipe as Train(), but each Gaussian is a flat disc
        rendered by ray-splat intersection, with the 2DGS depth-distortion and
        normal-consistency losses. Discs are seeded from the COLMAP feature
        points with PCA surface frames (options: initNormal="pca"|"identity",
        pcaNeighbors, distortionWeight, normalWeight, backend="auto"|"surfel"|"torch"
        (surfel = diff-surfel-rasterization CUDA kernel when installed, else the
        portable torch renderer), ... - any TwoDGSConfig field, e.g.
        maxSplats=600_000, depthReg/difix as in Train()).

        Writes <output>/point_cloud_2d.ply (scale_2 ~ 0), loads it back as
        self.splats (so Save() and the 3D Render() still work) AND keeps the
        raw 2D parameters in self._splat2d so Render() now dispatches to the
        true ray-splat renderer. Returns self.splats, like Train()."""
        from splat2d import TrainSplat2D, TrainerParams

        self.Initialize()

        plyPath = self.outPath / "point_cloud_2d.ply"
        plyPath, trainer = TrainSplat2D(
            self.undistortedPath,
            plyPath,
            iterations=iterations,
            sh_degree=self.shDegree,
            device=str(self.device),
            callback=callback,
            **options,
        )
        self._splat2d = TrainerParams(trainer)
        cfg = trainer.cfg
        self._twoD = dict(tileSize=cfg.tileSize, batchElems=cfg.tileBatchElems,
                          znear=cfg.znear, zfar=cfg.zfar, rayEps=cfg.rayEps,
                          backend=getattr(cfg, "backend", "auto"))
        del trainer
        torch.cuda.empty_cache()

        self.splats = GaussianModel(self.shDegree).to(self.device)
        self.splats.load_ply(str(plyPath))
        print(f"2D Gaussians: {len(self._splat2d['xyz'])}")
        self.mode = "2d"

        return self.splats

    def Render2D(self, camera, custom_w2c=None):
        """True 2DGS render (ray-disc intersection) from the raw 2D
        parameters kept by Train2D()/FromPLY2D(). Same camera convention as
        Render(): custom_w2c (the viewport passes view_matrix_with_roll())
        wins when given. Returns (image HxWx3 float 0..1-ish, info) with
        info["depth"] (1,H,W), info["normal"] (3,H,W world), info["accum"],
        info["distortion"], info["radii"] (N,), info["visibility"] (N,)."""
        if getattr(self, "_splat2d", None) is None:
            raise RuntimeError("no 2D splats - call Train2D() or FromPLY2D() first")
        from splat2d import Render2DGS

        p = self._splat2d
        device = p["xyz"].device
        if custom_w2c is None:
            w2c = camera.view_matrix_with_roll()
        else:
            w2c = custom_w2c
        # camera.py is COLMAP-convention (x right, y down, z forward), same
        # as the 2D renderer/trainer - use w2c as-is.
        w2c = w2c.to(device=device, dtype=torch.float32)
        K = camera.K.to(device=device, dtype=torch.float32)
        tw = self._twoD or {}
        with torch.no_grad():
            img, aux = Render2DGS(
                p["xyz"], p["quat"], p["logScale"], p["colorLogit"],
                p["opaLogit"], p["sh"], int(p["shDeg"]),
                fx=float(K[0, 0]), fy=float(K[1, 1]),
                cx=float(K[0, 2]), cy=float(K[1, 2]),
                width=int(camera.image_width), height=int(camera.image_height),
                w2c=w2c.to(device=device, dtype=torch.float32),
                tileSize=tw.get("tileSize", 16),
                batchElems=tw.get("batchElems", 2_000_000),
                checkpointTiles=False,
                znear=tw.get("znear", 0.01), zfar=tw.get("zfar", 100.0),
                rayEps=tw.get("rayEps", 1e-5),
                backend=tw.get("backend", "auto"),
            )
        image = img.permute(1, 2, 0).contiguous()
        info = {
            "radii": aux["radii"],
            "depth": aux["depth"],
            "normal": aux["normal"],
            "accum": aux["accum"],
            "distortion": aux["distortion"],
            "means2D": p["xyz"],
            "visibility": aux["visibility"],
        }
        return image, info

    def Save2D(self, path):
        """Export the raw 2D parameters as a standard PLY (scale_2 ~ 0).
        Save() also works after Train2D() - it writes the same PLY through
        the loaded GaussianModel."""
        if getattr(self, "_splat2d", None) is None:
            return self.Save(path)
        from splat2d import Export2DPLY
        return Export2DPLY(self._splat2d, path)

    def RenderFixed(self, camera, custom_w2c=None, ref=None, refiner=None):
        """Difix3D+ render-time clean-up: Render() then one Difix pass.
        Returns (fixed_image HxWx3 float 0..1, info). The Difix model is kept on
        self._difix (loaded on first use); call self.ReleaseDifix() to free VRAM.
        `ref` = optional clean (H,W,3) reference view for nvidia/difix_ref."""
        with torch.no_grad():
            image, info = self.Render(camera, custom_w2c)
            if refiner is None:
                if getattr(self, "_difix", None) is None:
                    from difix import DifixRefiner
                    self._difix = DifixRefiner("nvidia/difix_ref" if ref is not None else "nvidia/difix",
                                               ref is not None, str(self.device))
                refiner = self._difix
            fixed = refiner.Fix(image.clamp(0, 1).contiguous(), ref)
        return fixed, info

    def ReleaseDifix(self):
        d = getattr(self, "_difix", None)
        if d is not None:
            d.Unload()
            self._difix = None

    def Save(self, path):

        self.splats.save_ply(str(path))

    def load_gaussian_ply(self,path, device="cuda"):
        ply = PlyData.read(path)

        props = [p.name for p in ply.elements[0].properties]
        f_rest = [p for p in props if p.startswith("f_rest_")]

        sh_degree = int(math.sqrt(len(f_rest) / 3 + 1) - 1)

        gaussians = GaussianModel(sh_degree).to(device)
        gaussians.load_ply(path)

        print(f"Automatically detected SH degree: {sh_degree}")
        return gaussians