
import torch
import torch.nn.functional as F


def _resolve_device(splat):
    device = getattr(splat, "device", None)
    if device is not None:
        try:
            return torch.device(device)
        except Exception:
            pass
    # GaussianSplat wrapper -> GaussianModel / 2D params
    inner = getattr(splat, "splats", None)
    if inner is not None:
        device = _resolve_device(inner)
        return device
    if isinstance(splat, dict):
        for value in splat.values():
            if torch.is_tensor(value) and value.numel():
                return value.device
    try:
        return splat.get_xyz.device
    except Exception:
        pass
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GaussianProjector:
    """Lift 2D masks/features onto Gaussians by projection.

    Accepts every splat representation used in this project:
      * a ``gaussplat.GaussianSplat`` (INRIA ``GaussianModel`` in ``.splats``,
        raw 2DGS params in ``._splat2d`` when available - preferred, it is
        what the 2D renderer draws),
      * a bare INRIA ``GaussianModel`` (``get_xyz/get_scaling/get_rotation/
        get_opacity`` - scaling/opacity already activated),
      * a trainer-style 2DGS dict ``{xyz, quat, logScale, opaLogit, ...}``,
      * a ``loader.py`` ParameterDict ``{means, quats, scales(log), opacities(logit)}``.

    Two lifting modes:
      * ``Project()`` + ``LiftMask()`` - exact-ish: rasterise every Gaussian
        front-to-back (alpha compositing) into a dominant-Gaussian ID map,
        then gather IDs under a mask. Correct occlusion, but a Python loop
        over visible Gaussians per view, so only use it at low res / few
        views.
      * ``LiftMasksByCentres()`` - fast path used by semantic_segmentation:
        project centres once (vectorised), sample the masks at the centre
        pixel, optionally depth-gate against a rendered depth map, and
        vote with the Gaussian's opacity. O(N) per view regardless of the
        number of masks.
    """

    def __init__(self, splat):
        self.splat = splat
        self.device = _resolve_device(splat)

    # ------------------------------------------------------------ tensors

    def _GaussianModelTensors(self, model):
        return {
            "means": model.get_xyz.detach(),
            "scales": model.get_scaling.detach().float(),
            "quats": F.normalize(model.get_rotation.detach().float(), dim=-1),
            "opacities": model.get_opacity.detach().float().reshape(-1),
        }

    def _TrainerTensors(self, params):
        scales = torch.exp(params["logScale"].detach().float())
        if scales.shape[-1] < 3:
            pad = torch.full(
                (scales.shape[0], 3 - scales.shape[-1]),
                1e-5, device=scales.device, dtype=scales.dtype,
            )
            scales = torch.cat([scales, pad], dim=-1)
        return {
            "means": params["xyz"].detach(),
            "scales": scales,
            "quats": F.normalize(params["quat"].detach().float(), dim=-1),
            "opacities": torch.sigmoid(
                params["opaLogit"].detach().float()
            ).reshape(-1),
        }

    def _LoaderTensors(self, splats):
        scales = torch.exp(splats["scales"].detach().float())
        if scales.shape[-1] < 3:
            pad = torch.full(
                (scales.shape[0], 3 - scales.shape[-1]),
                1e-5, device=scales.device, dtype=scales.dtype,
            )
            scales = torch.cat([scales, pad], dim=-1)
        return {
            "means": splats["means"].detach(),
            "scales": scales,
            "quats": F.normalize(splats["quats"].detach().float(), dim=-1),
            "opacities": torch.sigmoid(
                splats["opacities"].detach().float()
            ).reshape(-1),
        }

    def Tensors(self):
        splat = self.splat

        # A GaussianSplat wrapper: prefer its raw 2D params (that is what
        # Render2D draws, disc axes included); fall back to the model.
        splat2d = getattr(splat, "_splat2d", None)
        if isinstance(splat2d, dict) and "xyz" in splat2d:
            return self._TrainerTensors(splat2d)

        if isinstance(splat, dict):
            if "xyz" in splat:
                return self._TrainerTensors(splat)
            return self._LoaderTensors(splat)

        inner = getattr(splat, "splats", splat)
        if isinstance(inner, dict):
            if "xyz" in inner:
                return self._TrainerTensors(inner)
            return self._LoaderTensors(inner)
        return self._GaussianModelTensors(inner)

    def Means(self):
        return self.Tensors()["means"]

    def NumGaussians(self):
        return int(self.Tensors()["means"].shape[0])

    # ------------------------------------------------------------ camera

    @staticmethod
    def _camera(camera, device, dtype):
        width = int(camera.image_width)
        height = int(camera.image_height)
        w2c = camera.view_matrix().to(device=device, dtype=dtype)
        K = camera.K.to(device=device, dtype=dtype)
        return width, height, w2c, K

    # ------------------------------------------------------------ Project

    def Project(self, camera):
        tensors = self.Tensors()
        means = tensors["means"].detach()
        scales = tensors["scales"].detach()
        rotations = tensors["quats"].detach()
        opacities = tensors["opacities"].detach()

        device = means.device
        dtype = means.dtype

        width, height, w2c, K = self._camera(camera, device, dtype)

        gaussianIdMap = torch.full(
            (height, width), -1, dtype=torch.int32, device=device
        )
        importanceMap = torch.zeros(
            (height, width), device=device, dtype=dtype
        )
        transmittanceMap = torch.ones(
            (height, width), device=device, dtype=dtype
        )

        def EmptyResult():
            return {
                "ID": gaussianIdMap,
                "Importance": importanceMap,
                "Transmittance": transmittanceMap
            }

        cameraPoints = means @ w2c[:3, :3].T + w2c[:3, 3]

        originalIds = torch.arange(len(means), device=device)

        valid = (
            torch.isfinite(means).all(dim=-1)
            & torch.isfinite(scales).all(dim=-1)
            & torch.isfinite(rotations).all(dim=-1)
            & torch.isfinite(opacities)
            & torch.isfinite(cameraPoints).all(dim=-1)
            & (scales > 0).all(dim=-1)
            & (cameraPoints[:, 2] > 0.01)
        )

        means = means[valid]
        scales = scales[valid]
        rotations = rotations[valid]
        opacities = opacities[valid]
        cameraPoints = cameraPoints[valid]
        originalIds = originalIds[valid]

        if len(means) == 0:
            return EmptyResult()

        x, y, z = cameraPoints.unbind(dim=-1)

        fx = K[0, 0]
        fy = K[1, 1]
        cx = K[0, 2]
        cy = K[1, 2]

        pixelX = fx * x / z + cx
        pixelY = fy * y / z + cy

        w, qx, qy, qz = rotations.unbind(dim=-1)

        rotation = torch.stack([
            1 - 2 * (qy.square() + qz.square()),
            2 * (qx * qy - qz * w),
            2 * (qx * qz + qy * w),

            2 * (qx * qy + qz * w),
            1 - 2 * (qx.square() + qz.square()),
            2 * (qy * qz - qx * w),

            2 * (qx * qz - qy * w),
            2 * (qy * qz + qx * w),
            1 - 2 * (qx.square() + qy.square())
        ], dim=-1).reshape(-1, 3, 3)

        # 2D covariance from the scaled axes directly, Sigma2D =
        # sum_k (J R s_k)(J R s_k)^T. Identical to J (R diag(s^2) R^T) J^T
        # but stays well conditioned for 2DGS discs (s_2 ~ 0): the third
        # axis contributes ~nothing instead of a near-singular 3D covariance.
        cameraRotation = w2c[:3, :3]

        axesWorld = rotation * scales.unsqueeze(1)          # columns R[:, :, k] * s_k
        axesCamera = cameraRotation.unsqueeze(0) @ axesWorld

        jacobian = torch.zeros(
            (len(means), 2, 3),
            device=device,
            dtype=dtype
        )

        jacobian[:, 0, 0] = fx / z
        jacobian[:, 0, 2] = -fx * x / z.square()

        jacobian[:, 1, 1] = fy / z
        jacobian[:, 1, 2] = -fy * y / z.square()

        projectedAxes = jacobian @ axesCamera               # (N, 2, 3)
        covariance2D = projectedAxes @ projectedAxes.transpose(1, 2)

        covariance2D = 0.5 * (
            covariance2D + covariance2D.transpose(1, 2)
        )

        covariance2D[:, 0, 0] += 0.3
        covariance2D[:, 1, 1] += 0.3

        validCovariance = (
            torch.isfinite(covariance2D).all(dim=(1, 2))
            & torch.isfinite(pixelX)
            & torch.isfinite(pixelY)
        )

        covariance2D = covariance2D[validCovariance]
        pixelX = pixelX[validCovariance]
        pixelY = pixelY[validCovariance]
        z = z[validCovariance]
        opacities = opacities[validCovariance]
        originalIds = originalIds[validCovariance]

        if len(z) == 0:
            return EmptyResult()

        a = covariance2D[:, 0, 0]
        b = covariance2D[:, 0, 1]
        c = covariance2D[:, 1, 1]

        discriminant = torch.sqrt(
            ((a - c).square() + 4.0 * b.square()).clamp(min=0)
        )

        largestEigenvalue = 0.5 * (a + c + discriminant)

        radii = 3.0 * torch.sqrt(
            largestEigenvalue.clamp(min=1e-6)
        )

        determinant = a * c - b.square()

        valid = (
            torch.isfinite(radii)
            & torch.isfinite(determinant)
            & (determinant > 1e-12)
            & (pixelX + radii >= 0)
            & (pixelX - radii < width)
            & (pixelY + radii >= 0)
            & (pixelY - radii < height)
        )

        covariance2D = covariance2D[valid]
        pixelX = pixelX[valid]
        pixelY = pixelY[valid]
        z = z[valid]
        radii = radii[valid]
        opacities = opacities[valid]
        originalIds = originalIds[valid]

        if len(z) == 0:
            return EmptyResult()

        a = covariance2D[:, 0, 0]
        b = covariance2D[:, 0, 1]
        c = covariance2D[:, 1, 1]

        determinant = a * c - b.square()

        covarianceInverse = torch.zeros_like(covariance2D)
        covarianceInverse[:, 0, 0] = c / determinant
        covarianceInverse[:, 0, 1] = -b / determinant
        covarianceInverse[:, 1, 0] = -b / determinant
        covarianceInverse[:, 1, 1] = a / determinant

        sortedOrder = torch.argsort(z)

        covarianceInverse = covarianceInverse[sortedOrder]
        pixelX = pixelX[sortedOrder]
        pixelY = pixelY[sortedOrder]
        radii = radii[sortedOrder]
        opacities = opacities[sortedOrder]
        originalIds = originalIds[sortedOrder]

        for index in range(len(originalIds)):
            centerX = pixelX[index]
            centerY = pixelY[index]
            radius = radii[index]

            xMin = max(0, int(torch.floor(centerX - radius).item()))
            xMax = min(width, int(torch.ceil(centerX + radius).item()))

            yMin = max(0, int(torch.floor(centerY - radius).item()))
            yMax = min(height, int(torch.ceil(centerY + radius).item()))

            if xMin >= xMax or yMin >= yMax:
                continue

            gridY, gridX = torch.meshgrid(
                torch.arange(yMin, yMax, device=device, dtype=dtype),
                torch.arange(xMin, xMax, device=device, dtype=dtype),
                indexing="ij"
            )

            dx = gridX - centerX
            dy = gridY - centerY

            covarianceInv = covarianceInverse[index]

            power = -0.5 * (
                covarianceInv[0, 0] * dx.square()
                + 2 * covarianceInv[0, 1] * dx * dy
                + covarianceInv[1, 1] * dy.square()
            )

            alpha = (
                opacities[index] * torch.exp(power)
            ).clamp(min=0, max=0.99)

            alpha = torch.where(
                alpha >= 1.0 / 255.0,
                alpha,
                torch.zeros_like(alpha)
            )

            transmittance = transmittanceMap[
                yMin:yMax, xMin:xMax
            ]

            contribution = transmittance * alpha

            importance = importanceMap[
                yMin:yMax, xMin:xMax
            ]

            better = contribution > importance

            importanceMap[yMin:yMax, xMin:xMax] = torch.where(
                better,
                contribution,
                importance
            )

            currentIds = gaussianIdMap[
                yMin:yMax, xMin:xMax
            ]

            gaussianIdMap[yMin:yMax, xMin:xMax] = torch.where(
                better,
                originalIds[index].to(torch.int32),
                currentIds
            )

            transmittanceMap[yMin:yMax, xMin:xMax] = (
                transmittance * (1.0 - alpha)
            )

        return {
            "ID": gaussianIdMap,
            "Importance": importanceMap,
            "Transmittance": transmittanceMap
        }

    def LiftMask(self, mask, gaussianIdMap, importanceMap, minImportance=0.01):
        device = gaussianIdMap.device if torch.is_tensor(gaussianIdMap) else self.device
        gaussIdMap = torch.as_tensor(gaussianIdMap, device=device)
        impMap = torch.as_tensor(importanceMap, device=device, dtype=torch.float32)
        maskTensor = torch.as_tensor(
            mask,
            dtype=torch.bool,
            device=device
        )

        valid = (
            maskTensor &
            (gaussIdMap >= 0) &
            (impMap >= minImportance)
        )

        if not bool(valid.any()):
            emptyIds = torch.empty(0, dtype=torch.long, device=device)
            emptyWeights = torch.empty(0, dtype=torch.float32, device=device)
            return emptyIds, emptyWeights

        gaussianIds = gaussIdMap[valid].long()
        weights = impMap[valid]

        uniqueIds, inverse = torch.unique(
            gaussianIds,
            return_inverse=True
        )

        gaussianWeights = torch.zeros(
            len(uniqueIds),
            device=device
        )

        gaussianWeights.scatter_add_(
            0,
            inverse,
            weights
        )

        return uniqueIds, gaussianWeights

    # ------------------------------------------------- fast centre lifting

    def ProjectCentres(self, camera):
        """Vectorised pinhole projection of every Gaussian centre."""
        tensors = self.Tensors()
        means = tensors["means"].detach()
        device = means.device
        dtype = means.dtype

        width, height, w2c, K = self._camera(camera, device, dtype)

        cameraPoints = means @ w2c[:3, :3].T + w2c[:3, 3]
        x, y, z = cameraPoints.unbind(dim=-1)

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        zSafe = torch.where(z.abs() > 1e-12, z, torch.ones_like(z))
        pixelX = fx * x / zSafe + cx
        pixelY = fy * y / zSafe + cy

        valid = (
            torch.isfinite(cameraPoints).all(dim=-1)
            & torch.isfinite(pixelX)
            & torch.isfinite(pixelY)
            & (z > 0.01)
        )

        return {
            "pixels": torch.stack([pixelX, pixelY], dim=-1),
            "camPoints": cameraPoints,
            "z": z,
            "valid": valid,
            "width": width,
            "height": height,
        }

    def LiftMasksByCentres(self, masks, camera, depthMap=None,
                           depthKind="ray", depthTolRel=0.15,
                           minOpacity=0.0):
        """For each mask, the Gaussians whose centre lands inside it.

        ``masks``: (M, H, W) bool array/tensor at the camera's image size
        (a single (H, W) mask is also accepted). ``depthMap``: optional
        rendered depth at any resolution (its shape is mapped onto the
        image); ``depthKind="ray"`` for 2DGS expected ray-parameter depth,
        ``"z"`` for camera-z depth (3D rasteriser). A Gaussian votes only
        if it is not behind the rendered surface at its pixel by more
        than ``depthTolRel * depth + 2 * its largest scale`` - i.e. it is
        on (or in front of) the visible surface there.

        Returns a list of ``(ids int64 np, weights float32 np)`` per mask,
        weights being the Gaussians' opacities.
        """
        import numpy as np

        if torch.is_tensor(masks):
            maskTensor = masks.to(dtype=torch.bool)
        else:
            maskTensor = torch.as_tensor(np.asarray(masks), dtype=torch.bool)
        if maskTensor.ndim == 2:
            maskTensor = maskTensor.unsqueeze(0)
        if maskTensor.ndim != 3:
            raise ValueError("Masks must have shape (M, H, W) or (H, W).")
        if maskTensor.shape[0] == 0:
            return []

        tensors = self.Tensors()
        device = tensors["means"].device
        opacities = tensors["opacities"].detach().float()
        maxScale = tensors["scales"].detach().float().amax(dim=-1)
        maskTensor = maskTensor.to(device)

        proj = self.ProjectCentres(camera)
        width, height = proj["width"], proj["height"]

        if maskTensor.shape[1:] != (height, width):
            raise ValueError(
                f"Mask size {tuple(maskTensor.shape[1:])} does not match "
                f"camera image size {(height, width)}."
            )

        pixels = proj["pixels"]
        valid = (
            proj["valid"]
            & (opacities >= minOpacity)
            & (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
            & (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        )

        pixelX = torch.where(
            torch.isfinite(pixels[:, 0]), pixels[:, 0],
            torch.full_like(pixels[:, 0], -1),
        )
        pixelY = torch.where(
            torch.isfinite(pixels[:, 1]), pixels[:, 1],
            torch.full_like(pixels[:, 1], -1),
        )
        ix = pixelX.floor().long().clamp_(0, width - 1)
        iy = pixelY.floor().long().clamp_(0, height - 1)

        if depthMap is not None:
            depth = torch.as_tensor(depthMap, device=device, dtype=torch.float32)
            if depth.ndim == 3:
                depth = depth[0]
            dHeight, dWidth = depth.shape
            dix = (pixelX * (dWidth / float(width))).floor().long().clamp_(0, dWidth - 1)
            diy = (pixelY * (dHeight / float(height))).floor().long().clamp_(0, dHeight - 1)
            sampled = depth[diy, dix]

            if depthKind == "ray":
                camDepth = proj["camPoints"].norm(dim=-1)
            else:
                camDepth = proj["z"]

            tolerance = depthTolRel * sampled + 2.0 * maxScale
            visible = (sampled > 0) & (camDepth <= sampled + tolerance)
            valid = valid & visible

        results = []
        for mask in maskTensor:
            hit = valid & mask[iy, ix]
            ids = torch.nonzero(hit).squeeze(1)
            results.append((
                ids.detach().cpu().numpy().astype(np.int64),
                opacities[ids].detach().cpu().numpy().astype(np.float32),
            ))
        return results
