"""Point notations on a Gaussian scene: picking, storage, related images.

A *notation* is a short text pinned to one Gaussian (its centre is the
pinned position). Notations are persisted as a JSON sidecar next to the PLY
they belong to (``<ply-stem>_notations.json``, the same pattern as the
``*_semantics.json`` sidecar in semantic_segmentation.py), so they survive
restarts with no database and no changes to the PLY itself.

This module is deliberately UI-free and splat-representation-free: picking
goes through ``itssocooked.GaussianProjector`` (which already abstracts the
3D GaussianModel, the raw 2DGS parameter dict and the loader dict) and only
ever sees a duck-typed camera (``view_matrix_with_roll()``, ``fovDegrees``,
``position`` ...). The Qt side (App_Elements/notationsidebar.py,
notationitems.py) turns the plain results below into widgets and
ProjectItems.

Picking is projection-based rather than depth-based on purpose: the CUDA 3D
rasteriser's "depth" output is projective/NDC depth, not metric depth, and
the 2DGS renderer's depth is a ray parameter, so unprojecting a pixel would
need per-backend special cases. Projecting centres and taking the
dominant contributor at the cursor (see PickPoint) works identically
for every backend.
"""

import json
import math
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from itssocooked import GaussianProjector

NOTATIONS_VERSION = 1

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Resolution of COLMAP views is a filesystem/pycolmap cost we only want to
# pay once per build per session; the extracted views (plain cameras and
# paths) are immutable, so caching them by build directory is safe.
_VIEWS_CACHE = {}


def _nowIso():
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------- records


@dataclass
class Notation:
    """One pinned note. ``position`` is the world-space centre of the
    Gaussian it was pinned to; ``gaussianIndex`` is that Gaussian's index in
    the PLY/GaussianModel order (None for hand-made records)."""

    text: str
    position: tuple
    gaussianIndex: int = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    createdAt: str = field(default_factory=_nowIso)
    updatedAt: str = field(default_factory=_nowIso)

    def to_dict(self):
        return {
            "id": self.id,
            "text": self.text,
            "position": [float(value) for value in self.position],
            "gaussianIndex": (
                int(self.gaussianIndex) if self.gaussianIndex is not None else None
            ),
            "createdAt": self.createdAt,
            "updatedAt": self.updatedAt,
        }

    @classmethod
    def from_dict(cls, data):
        position = tuple(float(value) for value in data.get("position", (0, 0, 0)))
        return cls(
            text=str(data.get("text", "")),
            position=position,
            gaussianIndex=data.get("gaussianIndex"),
            id=str(data.get("id") or uuid.uuid4().hex),
            createdAt=str(data.get("createdAt") or _nowIso()),
            updatedAt=str(data.get("updatedAt") or _nowIso()),
        )

    @property
    def label(self):
        """One-line summary for lists/trees (first line, clipped)."""
        firstLine = self.text.strip().splitlines()[0] if self.text.strip() else ""
        if len(firstLine) > 48:
            firstLine = firstLine[:47].rstrip() + "…"
        return firstLine or "Notation"


@dataclass
class PickResult:
    """The Gaussian under a cursor pixel, as found by PickPoint."""

    position: np.ndarray          # world centre of the picked Gaussian, (3,)
    gaussianIndex: int
    screenDistancePx: float       # cursor -> projected centre, in display px
    cameraDepth: float            # camera-space z of the centre
    gaussianScale: float          # largest axis scale of the Gaussian


# ----------------------------------------------------------------------- store


class NotationStore:
    """All notations for one splat, backed by one JSON file.

    Every mutating method saves immediately (atomically: write temp file,
    then ``os.replace``), so a crash after clicking Save cannot lose a note.
    ``path`` may be None for a purely in-memory store (the UI warns in that
    case); save() is then a no-op."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self._notations = []
        self.load()

    # -- persistence -----------------------------------------------------

    def load(self):
        self._notations = []
        if self.path is None or not self.path.exists():
            return self
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            print(f"WARNING: could not read notations {self.path} ({error}); "
                  "starting with none (the file is left untouched)")
            return self
        records = payload.get("notations", []) if isinstance(payload, dict) else payload
        for record in records or []:
            try:
                self._notations.append(Notation.from_dict(record))
            except Exception as error:
                print(f"WARNING: skipping malformed notation in {self.path} ({error})")
        return self

    def save(self):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": NOTATIONS_VERSION,
            "notations": [notation.to_dict() for notation in self._notations],
        }
        tmpPath = self.path.with_suffix(self.path.suffix + ".tmp")
        tmpPath.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        os.replace(tmpPath, self.path)

    # -- queries ----------------------------------------------------------

    def all(self):
        return list(self._notations)

    def __len__(self):
        return len(self._notations)

    def get(self, notationId):
        for notation in self._notations:
            if notation.id == notationId:
                return notation
        return None

    def byGaussianIndex(self, gaussianIndex):
        """The notation pinned to exactly this Gaussian, or None."""
        if gaussianIndex is None:
            return None
        for notation in self._notations:
            if notation.gaussianIndex == gaussianIndex:
                return notation
        return None

    def nearest(self, position, maxDistance=None):
        """Closest notation to ``position`` (optionally within a distance)."""
        if not self._notations:
            return None
        point = np.asarray(position, dtype=np.float64).reshape(3)
        best, bestDistance = None, None
        for notation in self._notations:
            distance = float(np.linalg.norm(np.asarray(notation.position) - point))
            if bestDistance is None or distance < bestDistance:
                best, bestDistance = notation, distance
        if maxDistance is not None and bestDistance > maxDistance:
            return None
        return best

    # -- mutations (each saves) --------------------------------------------

    def add(self, text, position, gaussianIndex=None):
        notation = Notation(
            text=str(text),
            position=tuple(float(value) for value in np.asarray(position).reshape(3)),
            gaussianIndex=gaussianIndex,
        )
        self._notations.append(notation)
        self.save()
        return notation

    def update(self, notationId, text):
        notation = self.get(notationId)
        if notation is None:
            return None
        notation.text = str(text)
        notation.updatedAt = _nowIso()
        self.save()
        return notation

    def remove(self, notationId):
        kept = [n for n in self._notations if n.id != notationId]
        removed = len(kept) != len(self._notations)
        if removed:
            self._notations = kept
            self.save()
        return removed


# --------------------------------------------------------------- path finding


def _validBuildPath(candidate):
    candidate = Path(candidate)
    if (candidate / "images").is_dir() and (
        (candidate / "undistorted" / "sparse").exists() or (candidate / "sparse").exists()
    ):
        return candidate
    return None


def BuildPathForSplat(splat):
    """The build directory a splat belongs to, or None.

    Mirrors SceneBuilder._CurrentSplatAndBuild: a PLY opened from the tree
    carries ``plyPath`` (its build is derived from its location), a freshly
    trained splat carries ``imgPath`` (the build's images folder) and
    ``outPath``. Accepts any duck-typed splat with those attributes."""
    if splat is None:
        return None

    plyPath = getattr(splat, "plyPath", None)
    if plyPath is not None:
        try:
            from semantic_segmentation import DeriveBuildPath
            derived = DeriveBuildPath(Path(plyPath))
        except Exception:
            derived = None
        if derived is not None:
            return derived

    imgPath = getattr(splat, "imgPath", None)
    if imgPath is not None:
        imgPath = Path(imgPath)
        # Workers pass the build's images folder itself, so an existing
        # imgPath is authoritative even before sparse/ exists.
        if imgPath.is_dir():
            return imgPath.parent
        build = _validBuildPath(imgPath.parent)
        if build is not None or (imgPath.parent / "images").exists():
            return imgPath.parent

    outPath = getattr(splat, "outPath", None)
    if outPath is not None:
        for parent in Path(outPath).parents:
            build = _validBuildPath(parent)
            if build is not None:
                return build

    if plyPath is not None:
        for parent in Path(plyPath).parents:
            build = _validBuildPath(parent)
            if build is not None:
                return build
    return None


def NotationStorePathForSplat(splat):
    """Where this splat's notations live on disk (see module docstring).

    Next to the PLY when the splat came from a file (the usual case when
    reopening a build); otherwise in ``<build>/output/notations.json``."""
    if splat is None:
        return None

    plyPath = getattr(splat, "plyPath", None)
    if plyPath is not None:
        plyPath = Path(plyPath)
        return plyPath.with_name(f"{plyPath.stem}_notations.json")

    buildPath = BuildPathForSplat(splat)
    if buildPath is not None:
        return Path(buildPath) / "output" / "notations.json"
    return None


# --------------------------------------------------------------------- picking


class _DisplayCamera:
    """Camera adapter for GaussianProjector at *display* resolution.

    The viewport renders at a scaled size while interacting (camera.width/
    height then describe the render, not the widget), and its view matrix
    includes roll while GaussianProjector calls plain ``view_matrix()``.
    This adapter presents the rolled matrix and a K built for the display
    size, so ProjectCentres() yields widget pixels regardless of the
    camera's current render size - the same duck-typed role
    semantic_segmentation.ColmapViewCamera plays for COLMAP views."""

    def __init__(self, camera, width, height):
        self._camera = camera
        self.width = max(int(width), 1)
        self.height = max(int(height), 1)

    @property
    def image_width(self):
        return self.width

    @property
    def image_height(self):
        return self.height

    @property
    def K(self):
        camera = self._camera
        fovDegrees = getattr(camera, "fovDegrees", None)
        if fovDegrees is not None:
            focal = self.height / (2.0 * math.tan(math.radians(float(fovDegrees)) / 2.0))
        else:
            nativeK = torch.as_tensor(camera.K, dtype=torch.float32).detach().cpu()
            nativeHeight = max(1, int(getattr(camera, "image_height", self.height)))
            focal = float(nativeK[1, 1]) * self.height / nativeHeight
        return torch.tensor(
            [[focal, 0.0, self.width / 2.0],
             [0.0, focal, self.height / 2.0],
             [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=getattr(camera, "device", torch.device("cpu")),
        )

    @property
    def focal(self):
        return float(self.K[1, 1])

    def view_matrix(self):
        rolled = getattr(self._camera, "view_matrix_with_roll", None)
        if callable(rolled):
            return rolled()
        return self._camera.view_matrix()

    def view_matrix_with_roll(self):
        return self.view_matrix()


def _QuatMatrices(quats):
    """(N,4) wxyz quaternions -> (N,3,3) rotation matrices (the same
    expansion GaussianProjector.Project uses)."""
    w, x, y, z = quats.unbind(dim=-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


def _MahalanobisSquared(tensors, projection, adapter, cursor):
    """Squared Mahalanobis distance from each projected centre to the
    cursor, in its own 2D covariance ellipse (3-sigma disc == value 9).
    Vectorised version of the covariance build in
    GaussianProjector.Project - an ellipse test, not a circle from the
    largest scale, so a long thin disc does not claim pixels off its
    plane. Returns (value, 3-sigma major-radius px), or None when the
    tensors carry no usable covariance."""
    scales = tensors.get("scales")
    quats = tensors.get("quats")
    if scales is None or quats is None:
        return None
    try:
        scales = scales.detach().float()
        quats = quats.detach().float()
        camPoints = projection["camPoints"].detach().float()
        if scales.ndim != 2 or quats.ndim != 2 or scales.shape[0] != camPoints.shape[0]:
            return None
        device = camPoints.device
        K = adapter.K.to(device=device, dtype=torch.float32)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        x, y, z = camPoints.unbind(dim=-1)
        zSafe = torch.where(z.abs() > 1e-12, z, torch.ones_like(z))

        if scales.shape[-1] < 3:
            pad = torch.full(
                (scales.shape[0], 3 - scales.shape[-1]),
                1e-5, device=device, dtype=scales.dtype,
            )
            scales = torch.cat([scales, pad], dim=-1)
        if quats.shape[-1] < 4:
            return None
        quats = quats / quats.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        w2c = adapter.view_matrix().to(device=device, dtype=torch.float32)
        axesWorld = _QuatMatrices(quats) * scales.unsqueeze(1)   # cols R*s_k
        axesCamera = w2c[:3, :3].unsqueeze(0) @ axesWorld

        jacobian = torch.zeros((len(z), 2, 3), device=device, dtype=torch.float32)
        jacobian[:, 0, 0] = fx / zSafe
        jacobian[:, 0, 2] = -fx * x / (zSafe * zSafe)
        jacobian[:, 1, 1] = fy / zSafe
        jacobian[:, 1, 2] = -fy * y / (zSafe * zSafe)

        projectedAxes = jacobian @ axesCamera                    # (N,2,3)
        covariance = projectedAxes @ projectedAxes.transpose(1, 2)
        covariance[:, 0, 0] += 0.3
        covariance[:, 1, 1] += 0.3
        a = covariance[:, 0, 0]
        b = covariance[:, 0, 1]
        c = covariance[:, 1, 1]
        determinant = a * c - b * b
        ok = torch.isfinite(determinant) & (determinant > 1e-12)
        determinant = torch.where(ok, determinant, torch.ones_like(determinant))

        pixels = projection["pixels"].detach().float()
        dx = cursor[0] - pixels[:, 0]
        dy = cursor[1] - pixels[:, 1]
        value = (
            c * dx * dx - 2.0 * b * dx * dy + a * dy * dy
        ) / determinant
        # 3-sigma major-axis radius, for sanity-filtering floaters whose
        # ellipse covers the whole screen (see PickPoint).
        discriminant = torch.sqrt(((a - c) ** 2 + 4.0 * b * b).clamp_min(0.0))
        radiusPx = 3.0 * torch.sqrt((0.5 * (a + c + discriminant)).clamp_min(0.0))
        value = torch.where(ok & torch.isfinite(value), value,
                            torch.full_like(value, float("inf")))
        radiusPx = torch.where(ok & torch.isfinite(radiusPx), radiusPx,
                               torch.full_like(radiusPx, float("inf")))
        return value, radiusPx
    except Exception:
        return None


def PickPoint(splat, camera, x, y, displaySize=None, maxScreenDistancePx=48.0):
    """The Gaussian under display pixel (x, y), or None if none is near.

    Every centre is projected once (vectorised). A Gaussian *covers* the
    cursor when the cursor lies inside its projected 3-sigma ellipse
    (Mahalanobis distance <= 9, see _MahalanobisSquared); among covering
    Gaussians the dominant contributor at the pixel wins (front-to-back
    transmittance × alpha, the ID-map criterion of
    GaussianProjector.Project) - so a nearly-transparent floater in front
    does not beat the opaque surface behind it, and a farther centre
    nearer the pixel does not beat the splat actually drawn there. If
    nothing covers the cursor, the nearest projected centre within
    ``maxScreenDistancePx``
    wins - clicking just beside a splat in sparse areas still pins to it.
    Returns a PickResult whose position is that Gaussian's exact centre
    (on the surface element that was clicked, for 2D discs)."""
    if splat is None or camera is None:
        return None
    if displaySize is None:
        displaySize = (int(getattr(camera, "image_width", 1)),
                       int(getattr(camera, "image_height", 1)))
    width, height = (max(1, int(displaySize[0])), max(1, int(displaySize[1])))

    projector = GaussianProjector(splat)
    tensors = projector.Tensors()
    means = tensors["means"].detach()
    if means.numel() == 0:
        return None
    scales = tensors["scales"].detach().float()
    opacities = tensors["opacities"].detach().float().reshape(-1)
    maxScale = scales.amax(dim=-1) if scales.ndim == 2 and scales.shape[-1] else None

    adapter = _DisplayCamera(camera, width, height)
    projection = projector.ProjectCentres(adapter)
    pixels = projection["pixels"].float()
    z = projection["z"].float()
    valid = projection["valid"] & torch.isfinite(pixels).all(dim=-1)
    if maxScale is not None:
        valid = valid & (opacities >= 0.01) & torch.isfinite(maxScale)
    if not bool(valid.any()):
        return None

    cursor = torch.tensor([float(x), float(y)], device=pixels.device, dtype=pixels.dtype)
    screenDistance = torch.linalg.vector_norm(pixels - cursor, dim=-1)

    picked = None
    ellipse = _MahalanobisSquared(tensors, projection, adapter, cursor)
    if ellipse is not None:
        mahalanobis, radiusPx = ellipse
        # Sanity gates against floater Gaussians: a covering centre must
        # project within an expanded frame and its 3-sigma ellipse must
        # not dwarf the image - otherwise one giant near-plane splat
        # "covers" every pixel and wins every click by front-most z.
        inExpandedFrame = (
            (pixels[:, 0] >= -0.5 * width) & (pixels[:, 0] < 1.5 * width)
            & (pixels[:, 1] >= -0.5 * height) & (pixels[:, 1] < 1.5 * height)
        )
        saneRadius = radiusPx <= 2.0 * max(width, height)
        # Alpha at the cursor per Gaussian (renderer formula), so a
        # nearly-transparent floater in front does not beat the opaque
        # surface behind it.
        alpha = (
            opacities.to(dtype=torch.float32) * torch.exp(-0.5 * mahalanobis.clamp(max=60.0))
        ).clamp(max=0.99)
        covering = (
            valid & inExpandedFrame & saneRadius
            & (mahalanobis <= 9.0) & (alpha >= 1.0 / 255.0)
        )
        if bool(covering.any()):
            # Dominant contributor at the pixel, exactly as the ID-map
            # projection in itssocooked.Project defines it: front-to-back
            # transmittance times alpha, maximised (not merely front-most).
            coveringIdx = torch.nonzero(covering).squeeze(1)
            order = torch.argsort(z[coveringIdx])
            sortedIdx = coveringIdx[order]
            sortedAlpha = alpha[sortedIdx]
            transmittance = torch.cumprod(1.0 - sortedAlpha, dim=0)
            transmittanceBefore = torch.cat([
                torch.ones(1, device=z.device, dtype=z.dtype),
                transmittance[:-1],
            ])
            contribution = transmittanceBefore * sortedAlpha
            picked = int(sortedIdx[int(torch.argmax(contribution).item())].item())
    if picked is None:
        near = valid & (screenDistance <= float(maxScreenDistancePx))
        if not bool(near.any()):
            return None
        distanced = torch.where(
            near, screenDistance, torch.full_like(screenDistance, float("inf"))
        )
        picked = int(torch.argmin(distanced).item())

    position = means[picked].detach().cpu().numpy().astype(np.float64)
    return PickResult(
        position=position,
        gaussianIndex=picked,
        screenDistancePx=float(screenDistance[picked].item()),
        cameraDepth=float(z[picked].item()),
        gaussianScale=float(maxScale[picked].item()) if maxScale is not None else 0.0,
    )


def LookAtYawPitch(camera, point):
    """(yaw, pitch, roll) that turns ``camera`` to face ``point`` in place.

    Inverse of camera.py's basis (forward = [-sin(yaw)cos(pitch),
    -sin(pitch), -cos(yaw)cos(pitch)]); the position is untouched, so this
    is a pure re-aim - used when jumping to a notation from a list."""
    position = np.asarray(getattr(camera, "position", (0.0, 0.0, 0.0)), dtype=np.float64)
    forward = np.asarray(point, dtype=np.float64).reshape(3) - position
    norm = float(np.linalg.norm(forward))
    yaw = float(getattr(camera, "yaw", 0.0))
    pitch = float(getattr(camera, "pitch", 0.0))
    if norm > 1e-12:
        forward = forward / norm
        pitch = float(np.degrees(np.arcsin(np.clip(-forward[1], -1.0, 1.0))))
        pitch = max(-89.0, min(89.0, pitch))
        yaw = float(np.degrees(np.arctan2(-forward[0], -forward[2])))
    return yaw, pitch, float(getattr(camera, "roll", 0.0))


# ------------------------------------------------------------- related images


def _ResolveViewsCached(buildPath):
    key = str(Path(buildPath).resolve())
    if key not in _VIEWS_CACHE:
        from semantic_segmentation import ResolveViews
        _VIEWS_CACHE[key] = ResolveViews(Path(buildPath))
    return _VIEWS_CACHE[key]


def _FallbackImagePaths(splat, buildPath):
    """Image files near the splat when no COLMAP views can be resolved."""
    candidates = []
    if buildPath is not None:
        candidates += [Path(buildPath) / "images",
                       Path(buildPath) / "undistorted" / "images"]
    imgPath = getattr(splat, "imgPath", None) if splat is not None else None
    if imgPath is not None:
        candidates.append(Path(imgPath))
    plyPath = getattr(splat, "plyPath", None) if splat is not None else None
    if plyPath is not None:
        candidates += [Path(plyPath).parent.parent / "images",
                       Path(plyPath).parent / "images"]
    seen = set()
    for directory in candidates:
        try:
            if not directory.is_dir():
                continue
            for path in sorted(directory.iterdir()):
                if path.suffix.lower() in _IMAGE_EXTENSIONS and path not in seen:
                    seen.add(path)
                    yield path
        except OSError:
            continue


def RelatedImagePaths(point, splat=None, buildPath=None, limit=12):
    """Source images that see ``point``, best first, as Paths.

    With COLMAP views available (the normal case for a built scene) the
    point is projected into every view; in-frame views are scored by how
    close the point is to the image centre (tan of the off-axis angle),
    then greedily de-duplicated so near-identical video frames do not fill
    the sidebar - a kept view must be at least 5% of its distance-to-point
    away from every already-kept camera centre. Without views it falls
    back to the build's image folder in name order. Occlusion is not
    tested (that would need a render per view), so a view from behind a
    wall whose centre happens to align can still be listed - the ordering
    makes that uncommon in practice."""
    if limit is None or limit <= 0:
        return []
    point = np.asarray(point, dtype=np.float64).reshape(3)
    if buildPath is None:
        buildPath = BuildPathForSplat(splat)

    scored = []
    if buildPath is not None:
        try:
            views = _ResolveViewsCached(buildPath)
        except Exception as error:
            print(f"notations: no COLMAP views for {buildPath} ({error}); "
                  "falling back to the image folder")
            views = []
        for view in views:
            camera = view.get("camera") if isinstance(view, dict) else None
            R = getattr(camera, "R", None)
            t = getattr(camera, "t", None)
            if R is None or t is None:
                continue
            R = np.asarray(R, dtype=np.float64)
            t = np.asarray(t, dtype=np.float64).reshape(3)
            camPoint = R @ point + t
            if camPoint[2] <= 0.05:
                continue
            fx = float(getattr(camera, "fx", 0.0))
            fy = float(getattr(camera, "fy", 0.0))
            cx = float(getattr(camera, "cx", 0.0))
            cy = float(getattr(camera, "cy", 0.0))
            width = int(getattr(camera, "width", 0))
            height = int(getattr(camera, "height", 0))
            if fx <= 0 or fy <= 0 or width <= 0 or height <= 0:
                continue
            px = fx * camPoint[0] / camPoint[2] + cx
            py = fy * camPoint[1] / camPoint[2] + cy
            if not (0.0 <= px < width and 0.0 <= py < height):
                continue
            offAxis = math.hypot((px - cx) / fx, (py - cy) / fy)
            centre = -R.T @ t
            distance = float(np.linalg.norm(point - centre))
            scored.append((offAxis, distance, centre, Path(view["imagePath"])))

    if scored:
        scored.sort(key=lambda entry: (entry[0], entry[1]))
        kept, keptCentres = [], []
        for offAxis, distance, centre, path in scored:
            if keptCentres and min(
                float(np.linalg.norm(centre - other)) for other in keptCentres
            ) < 0.05 * distance:
                continue
            kept.append(path)
            keptCentres.append(centre)
            if len(kept) >= limit:
                break
        return kept

    return list(_FallbackImagePaths(splat, buildPath))[:limit]
