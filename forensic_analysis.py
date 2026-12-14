"""Forensic pattern analysis of a segmented Gaussian scene.

Runs *after* semantic_segmentation.SegmentScene (which the Analyse button
now triggers first): the segments CLIP labelled as bloodstains / footprints
are gathered, split into individual stains / prints by 3D clustering, and
measured. Everything is plain data persisted next to the PLY, following the
existing sidecar conventions of semantic_segmentation / notations:

    <ply-stem>_bloodstains.json + .npz   (per-stain Gaussian indices in npz)
    <ply-stem>_footprints.json  + .npz
    <ply-stem>_bloodstains_images/...    (evidence PNGs referenced by json)

Design (maximum polymorphism, no kind branching outside this module's
registry):

* ``ForensicAnalyser`` is the template: candidate selection, spatial
  clustering, surface-plane measurement and evidence rendering are shared;
  ``measure`` / ``pattern_image`` / ``overview_image`` / ``summarise`` /
  ``secondary_accept`` are the polymorphic hooks, overridden per kind.
* ``BloodstainAnalyser`` and ``FootprintAnalyser`` are registered in
  ``ANALYSER_CLASSES``. The worker / UI loop over that registry, so adding a
  third pattern type is one subclass plus one registry entry - no edits to
  the worker, panels or viewport.
* Units are COLMAP scene units throughout (absolute scale is unknowable from
  a reconstruction), so footprint *ratios*, strides between prints and
  bloodstain geometry are reported, never invented centimetres.

Bloodstain metrics are the standard measurable ones: robust length/width of
each stain on its fitted surface plane, elongation, circularity, ellipse
area, angle of impact ``asin(width/length)`` for oval droplet stains, and -
for groups of directional stains - a 2D area of convergence from pairwise
intersections of their major axes (the stringing approximation). Pattern
labels (pool / drip / spatter / cast-off / transfer) are rule-based readings
of those measurements with the triggering values recorded as reasons, so a
human examiner can audit or override them.

Footprint metrics: length/width, heel/ball/toe zone widths, occupancy-based
arch index with arch type, and gait sequence metrics when several prints are
present (step/stride lengths, stride width, direction of travel, length
consistency, ordering along the gait line). Toe-vs-heel orientation is
inferred from end taper and flagged with its confidence.

UI-free like notations.py: the Qt side (App_Elements/analysisitems.py,
analysistab.py) only reads the reports saved here.
"""

import json
import math
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FORENSIC_VERSION = 1
SH_C0 = 0.28209479177387814

_CANVAS = (760, 760)
_CANVAS_MARGIN = 70
_BG = (16, 16, 19)
_ACCENT = (25, 211, 255)
_BLOOD = (229, 72, 77)
_TEXT = (230, 230, 234)
_MUTED = (150, 150, 160)
_PALETTE = [
    (229, 72, 77), (25, 211, 255), (255, 176, 32), (126, 224, 122),
    (196, 141, 255), (255, 110, 199), (94, 234, 212), (255, 133, 82),
]

_VIEWS_CACHE = {}


def _status(onStatus, message):
    print(message)
    if onStatus is not None:
        onStatus(message)


def _nowIso():
    return datetime.now(timezone.utc).isoformat()


def _normLabel(value):
    return re.sub(r"[^a-z ]", "", str(value or "").strip().lower()).strip()


def _recordLabel(record):
    return _normLabel(record.get("label") or record.get("displayName"))


def _topLabels(record):
    labels = []
    for entry in record.get("topLabels") or []:
        if isinstance(entry, dict):
            labels.append(_normLabel(entry.get("label")))
        else:
            labels.append(_normLabel(entry))
    return [label for label in labels if label]


def _obsTopLabels(observation):
    labels = []
    for entry in getattr(observation, "topLabels", None) or []:
        if isinstance(entry, dict):
            labels.append(_normLabel(entry.get("label")))
        else:
            labels.append(_normLabel(entry))
    return [label for label in labels if label]



def _fmt(value, digits=3):
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


# --------------------------------------------------------------------- colours

def _GaussianColours(splat):
    """Per-Gaussian RGB in [0,1] (Nx3) across every splat representation the
    projector accepts, or None. Mirrors the representations handled by
    semantic_segmentation.SetHighlightRed; used only for the bloodstain
    secondary rule (a generic "stain" that is distinctly red) and for
    reporting mean stain colour."""
    try:
        import torch

        def fromLogit(tensor):
            if tensor is None:
                return None
            return torch.sigmoid(tensor.detach().float()).cpu().numpy()

        def fromDc(tensor):
            if tensor is None:
                return None
            dc = tensor.detach().float()
            if dc.ndim == 3:
                dc = dc[:, 0]
            return (dc.cpu().numpy() * SH_C0 + 0.5).clip(0.0, 1.0)

        candidates = []
        if isinstance(splat, dict):
            candidates.append(splat)
        params = getattr(splat, "_splat2d", None)
        if isinstance(params, dict):
            candidates.append(params)
        model = getattr(splat, "splats", splat)
        if isinstance(model, dict):
            candidates.append(model)
        for candidate in candidates:
            if "colorLogit" in candidate:
                return fromLogit(candidate["colorLogit"])
            if "sh0" in candidate:
                return fromDc(candidate["sh0"])
        dc = getattr(model, "_features_dc", None)
        if dc is not None:
            return fromDc(dc)
        getter = getattr(model, "get_features_dc", None)
        if callable(getter):
            return fromDc(getter())
    except Exception:
        return None
    return None


def _redness(colours, indices):
    """(mean RGB list-or-None, redness score, reddish fraction) for a subset."""
    if colours is None or indices is None or len(indices) == 0:
        return None, None, None
    ids = np.asarray(indices, dtype=np.int64)
    ids = ids[(ids >= 0) & (ids < len(colours))]
    if len(ids) == 0:
        return None, None, None
    rgb = np.asarray(colours[ids], dtype=np.float64)
    score = rgb[:, 0] - 0.5 * (rgb[:, 1] + rgb[:, 2])
    return [float(v) for v in rgb.mean(axis=0)], float(score.mean()), float(
        (score > 0.05).mean()
    )


# ------------------------------------------------------------------- clustering

class _UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, item):
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, first, second):
        a, b = self.find(first), self.find(second)
        if a != b:
            self.parent[b] = a


def _nnDistance(points):
    """Median nearest-neighbour distance on a subsample (density scale)."""
    sample = points[::max(1, len(points) // 20000)][:20000]
    if len(sample) < 2:
        return 0.0
    try:
        from scipy.spatial import cKDTree

        dists, _ = cKDTree(sample).query(sample, k=2)
        return float(np.median(dists[:, 1]))
    except Exception:
        diag = float(np.linalg.norm(np.ptp(points, axis=0))) if len(points) else 0.0
        return diag / max(1.0, math.sqrt(len(points)))


def _clusterGroups(points, eps):
    """Connected-component labels for points within ``eps`` of each other.

    Returns a list of index arrays (into ``points``), largest first. Uses
    scipy's KDTree when available (it is a pinned requirement); the grid
    fallback chains same-cell points and joins neighbouring cells, which is
    connectivity-equivalent at cell size eps for dense surface points."""
    count = len(points)
    if count == 0:
        return []
    clusters = _UnionFind(count)
    try:
        from scipy.spatial import cKDTree

        pairs = cKDTree(points).query_pairs(eps, output_type="ndarray")
        for a, b in np.asarray(pairs):
            clusters.union(int(a), int(b))
    except Exception:
        cell = max(float(eps), 1e-12)
        keys = np.floor(points / cell).astype(np.int64)
        byCell = {}
        order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
        for position in order:
            cellKey = tuple(keys[position].tolist())
            members = byCell.setdefault(cellKey, [])
            if members:
                clusters.union(int(position), int(members[0]))
            members.append(int(position))
        for (x, y, z), members in list(byCell.items()):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if (dx, dy, dz) == (0, 0, 0):
                            continue
                        other = byCell.get((x + dx, y + dy, z + dz))
                        if other:
                            clusters.union(int(members[0]), int(other[0]))
    groups = {}
    for index in range(count):
        groups.setdefault(clusters.find(index), []).append(index)
    result = [np.asarray(ids, dtype=np.int64) for ids in groups.values()]
    result.sort(key=len, reverse=True)
    return result


def _spatialClusters(points, referencePoints=None):
    """Individual stains/prints: connected components at a density-scaled eps
    (6x median NN distance - joins the dense points of one stain/print,
    not the gap between separate droplets/prints). When
    ``referencePoints`` (one observation's triangulated pixels) are given,
    eps comes from their spacing: union NN distances collapse where views
    overlap, which would fragment one stain into per-view patches.
    Oversized inputs are clustered on a stride subsample and the rest
    assigned to the nearest clustered point, bounding query_pairs memory."""
    count = len(points)
    if count == 0:
        return []
    spacingSource = (
        np.asarray(referencePoints, dtype=np.float64)
        if referencePoints is not None and len(referencePoints) else points
    )
    eps = max(6.0 * _nnDistance(spacingSource), 1e-9)
    if count <= 30000:
        return _clusterGroups(points, eps)
    stride = int(math.ceil(count / 30000))
    seedIdx = np.arange(0, count, stride)
    seedPoints = points[seedIdx]
    groups = _clusterGroups(seedPoints, eps)
    seedLabels = np.full(len(seedPoints), -1, dtype=np.int64)
    for label, members in enumerate(groups):
        seedLabels[members] = label
    try:
        from scipy.spatial import cKDTree

        _, nearest = cKDTree(seedPoints).query(points, k=1)
        labels = seedLabels[np.asarray(nearest)]
    except Exception:
        labels = np.zeros(count, dtype=np.int64)
    result = []
    for label in range(len(groups)):
        result.append(np.nonzero(labels == label)[0])
    result.sort(key=len, reverse=True)
    return result


# ---------------------------------------------------------------- surface fits

def _convexHull(points2d):
    """Monotone-chain hull (list of (x, y), no duplicated closing point)."""
    pts = sorted(set(map(tuple, np.asarray(points2d, dtype=np.float64).tolist())))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _hullAreaPerimeter(hull):
    if len(hull) < 3:
        return 0.0, 0.0
    area = 0.0
    perimeter = 0.0
    for i, (x0, y0) in enumerate(hull):
        x1, y1 = hull[(i + 1) % len(hull)]
        area += x0 * y1 - x1 * y0
        perimeter += math.hypot(x1 - x0, y1 - y0)
    return abs(area) / 2.0, perimeter


@dataclass
class _Surface:
    centroid: np.ndarray        # (3,)
    axes: np.ndarray            # (3,3) rows: major, minor, normal
    coords: np.ndarray          # (N,2) plane coordinates
    length: float               # robust extents along major/minor axes
    width: float
    thickness: float
    hullArea: float
    hullPerimeter: float
    elongation: float
    eccentricity: float
    circularity: float
    ellipseArea: float
    planarity: float
    surfaceKind: str


def _surfaceKind(normal):
    dominant = int(np.argmax(np.abs(normal)))
    if dominant == 1 and abs(normal[1]) > 0.7:
        return "horizontal surface (floor/table-like)"
    if dominant == 1:
        return "sloped surface"
    return "vertical surface (wall-like)"


def _fitSurface(points):
    """PCA plane fit with robust (0.5-99.5 percentile) extents, so a few
    leaked Gaussians cannot inflate a stain's measured size."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    centroid = pts.mean(axis=0)
    centred = pts - centroid
    if len(pts) >= 3:
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        axes = np.asarray(vt[:3], dtype=np.float64)
        if axes.shape[0] < 3:
            axes = np.vstack([axes, np.zeros((3 - axes.shape[0], 3))])
    else:
        axes = np.eye(3)
    coords3 = centred @ axes.T
    coords = coords3[:, :2]
    lo = np.percentile(coords, 0.5, axis=0)
    hi = np.percentile(coords, 99.5, axis=0)
    extents = np.maximum(hi - lo, 0.0)
    length, width = float(extents[0]), float(extents[1])
    thickLo, thickHi = np.percentile(coords3[:, 2], [0.5, 99.5])
    thickness = float(max(thickHi - thickLo, 0.0))
    inside = np.all((coords >= lo) & (coords <= hi), axis=1)
    sample = coords[inside] if inside.sum() >= 3 else coords
    if len(sample) > 4000:
        sample = sample[:: len(sample) // 4000 + 1]
    hull = _convexHull(sample)
    hullArea, hullPerimeter = _hullAreaPerimeter(hull)
    elongation = length / width if width > 1e-12 else float("inf")
    circularity = (
        4.0 * math.pi * hullArea / (hullPerimeter ** 2)
        if hullPerimeter > 1e-12 else 0.0
    )
    return _Surface(
        centroid=centroid, axes=axes, coords=coords,
        length=length, width=width, thickness=thickness,
        hullArea=hullArea, hullPerimeter=hullPerimeter,
        elongation=float(min(elongation, 999.0)),
        eccentricity=float(math.sqrt(max(0.0, 1.0 - (width / length) ** 2)))
        if length > 1e-12 else 0.0,
        circularity=float(min(circularity, 1.0)),
        ellipseArea=float(math.pi * (length / 2.0) * (width / 2.0)),
        planarity=float(1.0 - thickness / length) if length > 1e-12 else 0.0,
        surfaceKind=_surfaceKind(axes[2]),
    )


# --------------------------------------------------------------------- records

@dataclass
class EvidenceImage:
    kind: str                   # source_crop | pattern_map | overview
    label: str
    path: str = None            # relative to the report JSON directory
    viewName: str = None
    navigationPoint: list = None
    navigationRadius: float = None

    def to_dict(self):
        return {
            "kind": self.kind, "label": self.label, "path": self.path,
            "viewName": self.viewName,
            "navigationPoint": self.navigationPoint,
            "navigationRadius": self.navigationRadius,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            kind=str(data.get("kind", "source_crop")),
            label=str(data.get("label", "")),
            path=data.get("path"), viewName=data.get("viewName"),
            navigationPoint=data.get("navigationPoint"),
            navigationRadius=data.get("navigationRadius"),
        )


@dataclass
class ForensicCluster:
    id: int
    kind: str
    label: str
    summary: str = ""
    reasons: list = field(default_factory=list)
    classificationConfidence: float = 0.0
    centroid: list = field(default_factory=list)
    bboxMin: list = field(default_factory=list)
    bboxMax: list = field(default_factory=list)
    segmentIds: list = field(default_factory=list)
    viewNames: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)      # list[EvidenceImage]
    gaussianIndices: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.int32), repr=False
    )

    @property
    def gaussianKey(self):
        return f"cluster_{self.id}"

    def to_dict(self):
        return {
            "id": int(self.id), "kind": self.kind, "label": self.label,
            "summary": self.summary, "reasons": list(self.reasons),
            "classificationConfidence": float(self.classificationConfidence),
            "centroid": [float(v) for v in self.centroid],
            "bboxMin": [float(v) for v in self.bboxMin],
            "bboxMax": [float(v) for v in self.bboxMax],
            "segmentIds": [int(v) for v in self.segmentIds],
            "viewNames": list(self.viewNames),
            "gaussianKey": self.gaussianKey,
            "metrics": self.metrics,
            "evidence": [item.to_dict() for item in self.evidence],
        }

    @classmethod
    def from_dict(cls, data, indices):
        return cls(
            id=int(data.get("id", 0)), kind=str(data.get("kind", "")),
            label=str(data.get("label", "")), summary=str(data.get("summary", "")),
            reasons=list(data.get("reasons") or []),
            classificationConfidence=float(data.get("classificationConfidence", 0.0)),
            centroid=list(data.get("centroid") or []),
            bboxMin=list(data.get("bboxMin") or []),
            bboxMax=list(data.get("bboxMax") or []),
            segmentIds=list(data.get("segmentIds") or []),
            viewNames=list(data.get("viewNames") or []),
            metrics=dict(data.get("metrics") or {}),
            evidence=[EvidenceImage.from_dict(e) for e in data.get("evidence") or []],
            gaussianIndices=np.asarray(indices, dtype=np.int32),
        )


@dataclass
class AnalysisReport:
    kind: str
    displayName: str
    createdAt: str = field(default_factory=_nowIso)
    plyPath: str = None
    buildPath: str = None
    numGaussians: int = 0
    measurementSource: str = ""
    sourceSegmentIds: list = field(default_factory=list)
    sourceLabels: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    clusters: list = field(default_factory=list)     # list[ForensicCluster]
    rejected: list = field(default_factory=list)     # [{segmentId,label,reason}]
    evidence: list = field(default_factory=list)     # report-level images
    version: int = FORENSIC_VERSION
    jsonPath: object = field(default=None, repr=False)

    @property
    def npzPath(self):
        if self.jsonPath is None:
            return None
        return Path(self.jsonPath).with_suffix(".npz")

    @property
    def dirPath(self):
        return Path(self.jsonPath).parent if self.jsonPath is not None else None

    def summary_line(self):
        count = len(self.clusters)
        noun = "pattern" if count == 1 else "patterns"
        return f"{count} {self.displayName.lower()} {noun}"

    def to_dict(self):
        return {
            "version": self.version, "kind": self.kind,
            "displayName": self.displayName, "createdAt": self.createdAt,
            "plyPath": self.plyPath, "buildPath": self.buildPath,
            "numGaussians": int(self.numGaussians),
            "measurementSource": self.measurementSource,
            "sourceSegmentIds": [int(v) for v in self.sourceSegmentIds],
            "sourceLabels": list(self.sourceLabels),
            "metrics": self.metrics,
            "clusters": [cluster.to_dict() for cluster in self.clusters],
            "rejected": list(self.rejected),
            "evidence": [item.to_dict() for item in self.evidence],
        }

    def save(self, jsonPath):
        jsonPath = Path(jsonPath)
        jsonPath.parent.mkdir(parents=True, exist_ok=True)
        self.jsonPath = jsonPath
        arrays = {
            cluster.gaussianKey: np.asarray(cluster.gaussianIndices, dtype=np.int32)
            for cluster in self.clusters
        }
        tmpJson = jsonPath.with_suffix(jsonPath.suffix + ".tmp")
        tmpJson.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        os.replace(tmpJson, jsonPath)
        np.savez(jsonPath.with_suffix(".npz"), **arrays)
        return jsonPath

    @classmethod
    def load(cls, jsonPath):
        jsonPath = Path(jsonPath)
        payload = json.loads(jsonPath.read_text(encoding="utf-8"))
        arrays = {}
        npzPath = jsonPath.with_suffix(".npz")
        if npzPath.exists():
            try:
                arrays = np.load(npzPath)
            except Exception:
                arrays = {}
        clusters = []
        for data in payload.get("clusters") or []:
            key = data.get("gaussianKey") or f"cluster_{data.get('id')}"
            indices = arrays[key] if key in arrays else np.zeros(0, dtype=np.int32)
            clusters.append(ForensicCluster.from_dict(data, indices))
        report = cls(
            kind=str(payload.get("kind", "")), displayName=str(payload.get("displayName", "Analysis")),
            createdAt=str(payload.get("createdAt") or _nowIso()),
            plyPath=payload.get("plyPath"), buildPath=payload.get("buildPath"),
            numGaussians=int(payload.get("numGaussians", 0)),
            measurementSource=str(payload.get("measurementSource") or ""),
            sourceSegmentIds=list(payload.get("sourceSegmentIds") or []),
            sourceLabels=list(payload.get("sourceLabels") or []),
            metrics=dict(payload.get("metrics") or {}),
            clusters=clusters,
            rejected=list(payload.get("rejected") or []),
            evidence=[EvidenceImage.from_dict(e) for e in payload.get("evidence") or []],
            version=int(payload.get("version", FORENSIC_VERSION)),
            jsonPath=jsonPath,
        )
        return report


# ------------------------------------------------------------------ view crops

def _resolveViews(buildPath):
    key = str(Path(buildPath).resolve())
    if key not in _VIEWS_CACHE:
        from semantic_segmentation import ResolveViews

        _VIEWS_CACHE[key] = ResolveViews(Path(buildPath))
    return _VIEWS_CACHE[key]


def _projectPoints(points, camera):
    """(pixels Nx2, inFrame bool, offAxis) for COLMAP-style cameras."""
    R = np.asarray(camera.R, dtype=np.float64)
    t = np.asarray(camera.t, dtype=np.float64).reshape(3)
    cam = points @ R.T + t
    fx, fy = float(camera.fx), float(camera.fy)
    cx, cy = float(camera.cx), float(camera.cy)
    width, height = int(camera.width), int(camera.height)
    z = cam[:, 2]
    safe = np.where(np.abs(z) > 1e-12, z, 1.0)
    px = fx * cam[:, 0] / safe + cx
    py = fy * cam[:, 1] / safe + cy
    pixels = np.stack([px, py], axis=1)
    inFrame = (z > 0.05) & (px >= 0) & (px < width) & (py >= 0) & (py < height)
    offAxis = np.hypot((px - cx) / max(fx, 1e-9), (py - cy) / max(fy, 1e-9))
    return pixels, inFrame, offAxis


def _bestViewCrops(points, centroid, buildPath, outDir, stemPrefix, maxViews=3):
    """Annotated source-image crops for one cluster: the views seeing the
    most of its points, de-duplicated by camera position (the same greedy
    spacing as notations.RelatedImagePaths). Returns EvidenceImages with
    paths relative to the report directory (``outDir``'s parent layout is
    the caller's; the images live directly in ``outDir``)."""
    if buildPath is None or len(points) == 0:
        return []
    try:
        views = _resolveViews(buildPath)
    except Exception as error:
        print(f"forensic: no COLMAP views for {buildPath} ({error}); pattern maps only")
        return []
    sample = np.asarray(points, dtype=np.float64)
    if len(sample) > 2000:
        sample = sample[:: len(sample) // 2000 + 1]

    scored = []
    for view in views:
        camera = view.get("camera")
        if camera is None:
            continue
        pixels, inFrame, offAxis = _projectPoints(sample, camera)
        fraction = float(inFrame.mean()) if len(inFrame) else 0.0
        if fraction < 0.35 or not inFrame.any():
            continue
        centre = -np.asarray(camera.R, dtype=np.float64).T @ np.asarray(camera.t).reshape(3)
        scored.append((
            -(fraction - 0.25 * float(np.nanmean(offAxis[inFrame]))),
            centre, view, pixels, inFrame,
        ))
    scored.sort(key=lambda entry: entry[0])

    keptCentres = []
    evidence = []
    for _, centre, view, pixels, inFrame in scored:
        camera = view["camera"]
        distance = float(np.linalg.norm(centroid - centre))
        if keptCentres and min(
            float(np.linalg.norm(centre - other)) for other in keptCentres
        ) < 0.05 * max(distance, 1e-9):
            continue
        keptCentres.append(centre)
        shown = pixels[inFrame]
        try:
            image = Image.open(view["imagePath"]).convert("RGB")
        except Exception:
            continue
        x0, y0 = shown.min(axis=0)
        x1, y1 = shown.max(axis=0)
        padX = max(24.0, 0.35 * (x1 - x0))
        padY = max(24.0, 0.35 * (y1 - y0))
        box = (
            max(0, int(x0 - padX)), max(0, int(y0 - padY)),
            min(image.width, int(x1 + padX) + 1), min(image.height, int(y1 + padY) + 1),
        )
        crop = image.crop(box)
        scale = min(1.0, 720.0 / max(crop.width, crop.height)) if max(crop.width, crop.height) else 1.0
        if scale < 1.0:
            crop = crop.resize(
                (max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                Image.Resampling.LANCZOS,
            )
        draw = ImageDraw.Draw(crop)
        local = (shown - np.array([box[0], box[1]])) * scale
        hull = _convexHull(local[:: max(1, len(local) // 800)])
        if len(hull) >= 2:
            draw.line(hull + [hull[0]], fill=_ACCENT, width=3)
        radius = 3
        for px, py in local[:: max(1, len(local) // 1500)]:
            draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=_ACCENT)
        cPixels, _, _ = _projectPoints(np.asarray(centroid).reshape(1, 3), camera)
        ccx, ccy = (cPixels[0] - np.array([box[0], box[1]])) * scale
        draw.line([ccx - 9, ccy, ccx + 9, ccy], fill=_BLOOD, width=3)
        draw.line([ccx, ccy - 9, ccx, ccy + 9], fill=_BLOOD, width=3)
        safeName = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(view["name"]).stem)
        fileName = f"{stemPrefix}_{safeName}.png"
        outDir.mkdir(parents=True, exist_ok=True)
        crop.save(outDir / fileName)
        evidence.append(EvidenceImage(
            kind="source_crop",
            label=f"Source view {view['name']}",
            path=fileName, viewName=str(view["name"]),
            navigationPoint=[float(v) for v in np.asarray(centroid).reshape(3)],
        ))
        if len(evidence) >= maxViews:
            break
    return evidence


# -------------------------------------------------------------------- drawing

def _font(size=16):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class _CanvasTransform:
    def __init__(self, coordsList, size=_CANVAS, margin=_CANVAS_MARGIN):
        allCoords = np.vstack([np.asarray(c, dtype=np.float64) for c in coordsList]) \
            if coordsList else np.zeros((1, 2))
        lo = allCoords.min(axis=0)
        hi = allCoords.max(axis=0)
        span = np.maximum(hi - lo, 1e-9)
        self.size = size
        self.margin = margin
        self.lo = lo
        self.centre = (lo + hi) / 2.0
        usable = np.array([size[0] - 2 * margin, size[1] - 2 * margin], dtype=np.float64)
        self.scale = float(min(usable[0] / span[0], usable[1] / span[1]))
        if not np.isfinite(self.scale) or self.scale <= 0:
            self.scale = 1.0

    def __call__(self, coords):
        pts = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
        px = self.size[0] / 2.0 + (pts[:, 0] - self.centre[0]) * self.scale
        py = self.size[1] / 2.0 - (pts[:, 1] - self.centre[1]) * self.scale
        return np.stack([px, py], axis=1)


def _newCanvas(title=""):
    image = Image.new("RGB", _CANVAS, _BG)
    draw = ImageDraw.Draw(image)
    if title:
        draw.text((_CANVAS_MARGIN, 18), title, fill=_TEXT, font=_font(20))
    return image, draw


def _drawScatter(draw, pixels, colour, radius=3):
    step = max(1, len(pixels) // 6000)
    for px, py in np.asarray(pixels)[::step]:
        draw.ellipse([px - radius, py - radius, px + radius, py + radius], fill=colour)


def _drawCross(draw, pixel, colour=_BLOOD, arm=10, width=3):
    x, y = float(pixel[0]), float(pixel[1])
    draw.line([x - arm, y, x + arm, y], fill=colour, width=width)
    draw.line([x, y - arm, x, y + arm], fill=colour, width=width)




# ------------------------------------------------------- image observations
#
# Raw hand-off entries (dicts from semantic_segmentation, or loaded from the
# sidecar below) carry: segmentId, label, topLabels, score, viewName,
# imagePath, bbox [x0,y0,x1,y1] in original pixels, maskCrop (bool, the
# bbox-sized SAM mask downscaled to <=128px by segmentation).

@dataclass
class _ImageObservation:
    segmentId: object
    label: str
    topLabels: list
    score: float
    viewName: str
    imagePath: str
    bbox: list
    maskCrop: np.ndarray
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    pointColours: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))


def _deriveBuildPly(splat, buildPath=None, plyPath=None):
    # (buildPath, plyPath) for a splat, mirroring SceneBuilder's resolution:
    # explicit args win, then the splat's own plyPath/imgPath attributes.
    if buildPath is None and splat is not None:
        try:
            from notations import BuildPathForSplat

            buildPath = BuildPathForSplat(splat)
        except Exception:
            buildPath = None
    if plyPath is None and splat is not None:
        plyPath = getattr(splat, "plyPath", None)
        if plyPath is None and buildPath is not None:
            candidate = Path(buildPath) / "output" / "gsplat.ply"
            plyPath = candidate if candidate.exists() else None
    return buildPath, plyPath


def _ObservationsSidecarPaths(plyPath):
    plyPath = Path(plyPath)
    return (
        plyPath.with_name(f"{plyPath.stem}_forensic_masks.json"),
        plyPath.with_name(f"{plyPath.stem}_forensic_masks.npz"),
    )


def _SaveObservations(rawObservations, plyPath):
    jsonPath, npzPath = _ObservationsSidecarPaths(plyPath)
    jsonPath.parent.mkdir(parents=True, exist_ok=True)
    meta, arrays = [], {}
    for index, raw in enumerate(rawObservations):
        crop = np.asarray(raw.get("maskCrop"), dtype=bool)
        meta.append({
            "segmentId": raw.get("segmentId"),
            "label": raw.get("label"),
            "topLabels": raw.get("topLabels") or [],
            "score": raw.get("score", 0.0),
            "viewName": raw.get("viewName"),
            "imagePath": raw.get("imagePath"),
            "bbox": [int(v) for v in raw.get("bbox") or [0, 0, 0, 0]],
            "maskShape": list(crop.shape),
        })
        arrays[f"obs_{index}"] = np.packbits(crop.reshape(-1))
    tmpJson = jsonPath.with_suffix(jsonPath.suffix + ".tmp")
    tmpJson.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    os.replace(tmpJson, jsonPath)
    np.savez(npzPath, **arrays)
    return jsonPath


def _LoadObservations(plyPath):
    if plyPath is None:
        return None
    jsonPath, npzPath = _ObservationsSidecarPaths(plyPath)
    if not jsonPath.exists() or not npzPath.exists():
        return None
    try:
        meta = json.loads(jsonPath.read_text(encoding="utf-8"))
        arrays = np.load(npzPath)
        observations = []
        for index, entry in enumerate(meta):
            shape = entry.get("maskShape") or [0, 0]
            key = f"obs_{index}"
            if key in arrays and shape[0] > 0 and shape[1] > 0:
                bits = np.unpackbits(arrays[key])[: int(shape[0]) * int(shape[1])]
                crop = bits.reshape(shape).astype(bool)
            else:
                crop = np.zeros(tuple(shape), dtype=bool)
            observations.append({
                "segmentId": entry.get("segmentId"),
                "label": entry.get("label"),
                "topLabels": entry.get("topLabels") or [],
                "score": entry.get("score", 0.0),
                "viewName": entry.get("viewName"),
                "imagePath": entry.get("imagePath"),
                "bbox": entry.get("bbox") or [0, 0, 0, 0],
                "maskCrop": crop,
            })
        return observations or None
    except Exception as error:
        print(f"WARNING: could not load forensic mask sidecar {jsonPath} ({error})")
        return None


def _depthForView(splat, camera):
    # (depth HxW float array at the camera's size, kind) rendered once per
    # view. Kind mirrors semantic_segmentation's depthGate: 2D splats give
    # ray-parameter depth, 3D splats give camera-z depth.
    render = getattr(splat, "Render", None)
    if not callable(render):
        return None, "z"
    try:
        _image, info = render(camera)
    except Exception as error:
        print(f"forensic: depth render failed ({error}); using fallback points")
        return None, "z"
    depth = info.get("depth") if isinstance(info, dict) else None
    if depth is None:
        return None, "z"
    try:
        import torch

        if torch.is_tensor(depth):
            depth = depth.detach().float().cpu().numpy()
        else:
            depth = np.asarray(depth, dtype=np.float64)
        if depth.ndim == 3:
            depth = depth[0] if depth.shape[0] == 1 else depth.mean(axis=0)
        if depth.ndim != 2 or depth.size == 0:
            return None, "z"
    except Exception:
        return None, "z"
    is2d = getattr(splat, "mode", "3d") == "2d" and getattr(splat, "_splat2d", None) is not None
    return depth, ("ray" if is2d else "z")


def _resizeDepth(depth, width, height):
    if depth.shape == (height, width):
        return depth
    image = Image.fromarray(depth.astype(np.float32), mode="F")
    image = image.resize((int(width), int(height)), Image.Resampling.NEAREST)
    return np.asarray(image)


def _unprojectPixels(xs, ys, depthValues, camera, kind):
    # Pixel centres -> world points. Inverse of _projectPoints, using the
    # renderer's depth convention for this splat kind.
    fx, fy = float(camera.fx), float(camera.fy)
    cx, cy = float(camera.cx), float(camera.cy)
    R = np.asarray(camera.R, dtype=np.float64)
    t = np.asarray(camera.t, dtype=np.float64).reshape(3)
    dirs = np.stack([
        (np.asarray(xs, dtype=np.float64) - cx) / fx,
        (np.asarray(ys, dtype=np.float64) - cy) / fy,
        np.ones(len(xs), dtype=np.float64),
    ], axis=1)
    depthValues = np.asarray(depthValues, dtype=np.float64)
    if kind == "ray":
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True).clip(min=1e-12)
        camPoints = dirs * depthValues[:, None]
    else:
        camPoints = dirs * depthValues[:, None]
    return (camPoints - t) @ R


def _triangulateObservations(rawObservations, splat, buildPath, recordsById,
                             means, gaussianColours, onStatus=None):
    # Raw hand-off dicts -> _ImageObservations with 3D points per mask pixel
    # sample, triangulated through each view's rendered depth. Falls back to
    # the segment's Gaussians per observation only when no depth is available
    # for that view (candidate existence/shape still came from the mask).
    if buildPath is None:
        return []
    try:
        views = _resolveViews(buildPath)
    except Exception as error:
        print(f"forensic: no COLMAP views for {buildPath} ({error}); cannot triangulate masks")
        return []
    viewsByName = {view["name"]: view for view in views}
    imageCache, depthCache = {}, {}

    observations = []
    for raw in rawObservations or []:
        view = viewsByName.get(raw.get("viewName"))
        if view is None:
            continue
        camera = view["camera"]
        width = int(getattr(camera, "width", 0) or getattr(camera, "image_width", 0))
        height = int(getattr(camera, "height", 0) or getattr(camera, "image_height", 0))
        cropMask = np.asarray(raw.get("maskCrop"), dtype=bool)
        if cropMask.ndim != 2 or cropMask.size == 0 or width <= 0 or height <= 0:
            continue
        ys, xs = np.nonzero(cropMask)
        if len(xs) < 20:
            continue
        if len(xs) > 2500:
            pick = np.linspace(0, len(xs) - 1, 2500).round().astype(int)
            ys, xs = ys[pick], xs[pick]
        x0, y0, x1, y1 = [float(v) for v in (raw.get("bbox") or [0, 0, width, height])[:4]]
        origX = x0 + (xs + 0.5) / cropMask.shape[1] * max(x1 - x0, 0.0)
        origY = y0 + (ys + 0.5) / cropMask.shape[0] * max(y1 - y0, 0.0)

        imagePath = raw.get("imagePath")
        if imagePath not in imageCache:
            try:
                with Image.open(imagePath) as opened:
                    from PIL import ImageOps

                    imageCache[imagePath] = np.asarray(
                        ImageOps.exif_transpose(opened).convert("RGB")
                    )
            except Exception:
                imageCache[imagePath] = None
        imageArray = imageCache[imagePath]

        viewName = raw.get("viewName")
        if viewName not in depthCache:
            scaled = camera.Scaled(1024) if hasattr(camera, "Scaled") else camera
            depth, kind = _depthForView(splat, scaled)
            if depth is not None:
                depth = _resizeDepth(depth, width, height)
            depthCache[viewName] = (depth, kind)
        depth, kind = depthCache[viewName]

        points = pointColours = None
        if depth is not None and imageArray is not None:
            xi = np.clip(np.round(origX).astype(int), 0, width - 1)
            yi = np.clip(np.round(origY).astype(int), 0, height - 1)
            values = depth[yi, xi]
            valid = values > 0
            if int(valid.sum()) >= 20:
                points = _unprojectPixels(origX[valid], origY[valid], values[valid], camera, kind)
                pointColours = imageArray[yi[valid], xi[valid]].astype(np.float64) / 255.0
        if points is None:
            record = recordsById.get(raw.get("segmentId")) if recordsById else None
            rawIndices = record.get("gaussianIndices") if record is not None else None
            if rawIndices is not None and means is not None and len(means):
                ids = np.asarray(rawIndices, dtype=np.int64).reshape(-1)
                ids = ids[(ids >= 0) & (ids < len(means))]
                if len(ids) >= 20:
                    points = np.asarray(means[ids], dtype=np.float64)
                    if gaussianColours is not None and len(gaussianColours) == len(means):
                        pointColours = np.asarray(gaussianColours[ids], dtype=np.float64)
                    elif imageArray is not None:
                        pixels, inFrame, _off = _projectPoints(points, camera)
                        pointColours = np.full((len(points), 3), 0.45)
                        shown = np.nonzero(inFrame)[0]
                        if len(shown):
                            px = np.clip(np.round(pixels[shown, 0]).astype(int), 0, width - 1)
                            py = np.clip(np.round(pixels[shown, 1]).astype(int), 0, height - 1)
                            pointColours[shown] = imageArray[py, px] / 255.0
        if points is None or len(points) < 40:
            continue
        if pointColours is None:
            pointColours = np.full((len(points), 3), 0.45)
        observations.append(_ImageObservation(
            segmentId=raw.get("segmentId"),
            label=str(raw.get("label") or ""),
            topLabels=list(raw.get("topLabels") or []),
            score=float(raw.get("score") or 0.0),
            viewName=str(viewName),
            imagePath=str(imagePath),
            bbox=[x0, y0, x1, y1],
            maskCrop=cropMask,
            points=np.asarray(points, dtype=np.float64),
            pointColours=np.asarray(pointColours, dtype=np.float64),
        ))
    return observations


def _ResolveObservations(splat, records, buildPath, plyPath, onStatus=None,
                         means=None, gaussianColours=None):
    # The segmentation hand-off (in-memory attribute, else the sidecar this
    # module persists for cached-segment sessions), triangulated. Returns a
    # non-empty list, or None meaning "fall back to Gaussian segments".
    raw = getattr(splat, "forensicObservations", None)
    if raw:
        if plyPath is not None:
            try:
                _SaveObservations(raw, plyPath)
            except Exception as error:
                print(f"WARNING: could not save forensic mask sidecar ({error})")
    else:
        raw = _LoadObservations(plyPath)
    if not raw:
        return None
    if means is None:
        try:
            from itssocooked import GaussianProjector

            means = GaussianProjector(splat).Means().detach().cpu().numpy().astype(np.float64)
        except Exception:
            means = np.zeros((0, 3))
    recordsById = {record.get("id"): record for record in (records or [])}
    observations = _triangulateObservations(
        raw, splat, buildPath, recordsById, means, gaussianColours, onStatus
    )
    _status(onStatus,
            f"Forensic: triangulated {len(observations)} image-mask observations "
            f"from {len(raw)} handed-off masks")
    return observations or None


def _highlightIndices(means, points):
    # Gaussians nearest to triangulated points, for viewport highlighting
    # only (never for measurement). Falls back to the nearest few so the
    # highlight still lands somewhere sensible on sparse splats.
    means = np.asarray(means, dtype=np.float64) if means is not None else np.zeros((0, 3))
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3) if points is not None else np.zeros((0, 3))
    if len(means) == 0 or len(points) == 0:
        return np.zeros(0, dtype=np.int32)
    try:
        from scipy.spatial import cKDTree

        sample = points[:: max(1, len(points) // 4000 + 1)][:4000]
        dists, nearest = cKDTree(means).query(sample, k=1)
        radius = max(6.0 * _nnDistance(means), 1e-9)
        kept = np.unique(np.asarray(nearest)[np.asarray(dists) <= radius])
        if len(kept) < 25:
            order = np.argsort(np.asarray(dists))[:25]
            kept = np.unique(np.asarray(nearest)[order])
        return kept.astype(np.int32)
    except Exception:
        return np.zeros(0, dtype=np.int32)


def _observationCrop(observation, outDir, stemPrefix, centroid):
    # Evidence crop straight from the image mask: bbox crop of the source
    # photo with the SAM mask tinted, saved under outDir. None on failure.
    try:
        image = Image.open(observation.imagePath).convert("RGB")
    except Exception:
        return None
    x0, y0, x1, y1 = [float(v) for v in observation.bbox[:4]]
    cropW, cropH = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    padX, padY = 0.15 * cropW, 0.15 * cropH
    box = (
        max(0, int(x0 - padX)), max(0, int(y0 - padY)),
        min(image.width, int(x1 + padX) + 1), min(image.height, int(y1 + padY) + 1),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    crop = image.crop(box).copy()
    mask = np.asarray(observation.maskCrop, dtype=bool)
    if mask.size:
        maskImage = Image.fromarray(mask.astype(np.uint8) * 255)
        maskImage = maskImage.resize((box[2] - box[0], box[3] - box[1]), Image.Resampling.NEAREST)
        maskArray = np.asarray(maskImage) > 0
        arr = np.asarray(crop).astype(np.float64)
        tint = np.array(_ACCENT, dtype=np.float64)
        arr[maskArray] = 0.55 * arr[maskArray] + 0.45 * tint
        crop = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(crop)
    draw.rectangle(
        [x0 - box[0], y0 - box[1], x1 - box[0], y1 - box[1]],
        outline=_ACCENT, width=3,
    )
    safeName = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(str(observation.viewName)).stem)
    fileName = f"{stemPrefix}_{safeName}.png"
    outDir.mkdir(parents=True, exist_ok=True)
    crop.save(outDir / fileName)
    return EvidenceImage(
        kind="source_crop",
        label=f"Source view {observation.viewName} (image mask)",
        path=fileName, viewName=str(observation.viewName),
        navigationPoint=[float(v) for v in np.asarray(centroid).reshape(3)],
    )


# ------------------------------------------------------------------- analysers

@dataclass
class _ClusterCtx:
    cluster: ForensicCluster
    points: np.ndarray
    indices: np.ndarray
    surface: _Surface
    sceneDiag: float
    meanColour: list = None
    redness: float = None
    rejectedReason: str = None
    observations: list = field(default_factory=list)   # image-mode provenance


class ForensicAnalyser(ABC):
    """Template for one pattern kind. Subclasses set the class attributes and
    override the hooks; the shared pipeline (selection -> clustering ->
    surface measurement -> evidence -> save) lives here exactly once."""

    kind = ""
    displayName = "Analysis"
    reportSuffix = ""        # <stem>_<reportSuffix>.json
    primaryLabels = frozenset()
    secondaryLabels = frozenset()
    minClusterGaussians = 30
    minClusterPoints = 100
    minViews = 2

    # -- polymorphic hooks ---------------------------------------------------

    def secondary_accept(self, record, ctx):
        """(accepted, reason) for Gaussian-fallback records whose label is
        only secondary."""
        return False, "only secondary-labelled"

    def secondary_accept_observation(self, observation, info):
        """(accepted, reason) for image observations whose label is only
        secondary. ``info`` carries topLabels/meanColour/redness/points/
        sceneDiag computed from the mask pixels."""
        return False, "only secondary-labelled"

    @abstractmethod
    def measure(self, ctx):
        """Fill ctx.cluster label/summary/reasons/metrics (and optionally set
        ctx.rejectedReason to drop the cluster)."""

    def pattern_image(self, ctx):
        return None

    def overview_image(self, ctxs, report):
        return None

    def summarise(self, ctxs, report):
        """Report-level metrics / grouping across clusters (default: none)."""

    # -- shared pipeline ------------------------------------------------------

    def reportPaths(self, plyPath=None, buildPath=None):
        if plyPath is not None:
            stemDir = Path(plyPath).parent
            stem = Path(plyPath).stem
        elif buildPath is not None:
            stemDir = Path(buildPath) / "output"
            plies = sorted(stemDir.glob("*.ply")) if stemDir.exists() else []
            stem = plies[0].stem if plies else "gsplat"
        else:
            return None, None
        return (
            stemDir / f"{stem}_{self.reportSuffix}.json",
            stemDir,
        )

    def _selectRecords(self, records, means, colours):
        selected, rejected = [], []
        for position, record in enumerate(records):
            label = _recordLabel(record)
            segmentId = record.get("id", position)
            rawIndices = record.get("gaussianIndices")
            indices = (
                np.zeros(0, dtype=np.int64) if rawIndices is None
                else np.asarray(rawIndices, dtype=np.int64).reshape(-1)
            )
            if len(indices) == 0:
                continue
            indices = indices[(indices >= 0) & (indices < len(means))]
            if label in self.primaryLabels:
                selected.append(record)
                continue
            if label in self.secondaryLabels:
                meanColour, redness, _ = _redness(colours, indices)
                ctx = {
                    "label": label, "topLabels": _topLabels(record),
                    "meanColour": meanColour, "redness": redness,
                    "points": means[indices] if len(indices) else np.zeros((0, 3)),
                    "indices": indices,
                    "sceneDiag": float(np.linalg.norm(np.ptp(means, axis=0)))
                    if len(means) else 0.0,
                }
                accepted, reason = self.secondary_accept(record, ctx)
                if accepted:
                    selected.append(record)
                else:
                    rejected.append({
                        "segmentId": int(segmentId) if str(segmentId).isdigit() else segmentId,
                        "label": label, "reason": reason,
                    })
            elif label and (set(_topLabels(record)[:1]) & self.primaryLabels):
                # Top CLIP alternative is a primary label but the name lost.
                selected.append(record)
        return selected, rejected

    def _selectObservations(self, observations, sceneDiag):
        selected, rejected = [], []
        for observation in observations:
            label = _normLabel(observation.label)
            tops = _obsTopLabels(observation)
            if label in self.primaryLabels:
                selected.append(observation)
                continue
            if label in self.secondaryLabels:
                meanColour, redness, _frac = _redness(
                    observation.pointColours,
                    np.arange(len(observation.pointColours)),
                )
                info = {
                    "topLabels": tops, "meanColour": meanColour,
                    "redness": redness, "points": observation.points,
                    "sceneDiag": sceneDiag,
                }
                accepted, reason = self.secondary_accept_observation(observation, info)
                if accepted:
                    selected.append(observation)
                else:
                    rejected.append({
                        "label": label, "reason": reason,
                        "viewName": observation.viewName,
                    })
                continue
            if label and (set(tops[:1]) & self.primaryLabels):
                selected.append(observation)
                continue
            # Unrelated labels are simply not this kind's concern (as in
            # _selectRecords); only secondary near-misses are recorded.
        return selected, rejected

    def analyse(self, records, splat, buildPath=None, plyPath=None, onStatus=None,
                observations=None):
        # observations=None: resolve the segmentation hand-off here.
        # observations=[]: already resolved elsewhere and empty -> Gaussian
        # fallback. A non-empty list measures from image-mask pixels.
        from itssocooked import GaussianProjector

        records = records or []
        buildPath, plyPath = _deriveBuildPly(splat, buildPath, plyPath)
        try:
            means = GaussianProjector(splat).Means().detach().cpu().numpy().astype(np.float64)
        except Exception:
            means = np.zeros((0, 3))
        numGaussians = len(means)
        sceneDiag = float(np.linalg.norm(np.ptp(means, axis=0))) if numGaussians else 0.0
        gaussianColours = _GaussianColours(splat)

        if observations is None:
            observations = _ResolveObservations(
                splat, records, buildPath, plyPath, onStatus,
                means=means, gaussianColours=gaussianColours,
            )
        imageMode = bool(observations)

        rejected = []
        unionPoints = np.zeros((0, 3))
        unionColours = None
        pointObs = None            # image mode: index into selectedObs per point
        pointGaussianIndices = None  # fallback mode: Gaussian id per point
        recordsById = {record.get("id"): record for record in records}
        selectedObs = []
        if imageMode:
            selectedObs, rejected = self._selectObservations(observations, sceneDiag)
            measurementSource = "image masks (segmentation hand-off)"
            _status(onStatus,
                    f"{self.displayName}: {len(selectedObs)} accepted image "
                    f"observation(s) from {len(observations)} handed-off masks")
            if selectedObs:
                unionPoints = np.vstack([obs.points for obs in selectedObs])
                unionColours = np.vstack([obs.pointColours for obs in selectedObs])
                pointObs = np.concatenate([
                    np.full(len(obs.points), index, dtype=np.int64)
                    for index, obs in enumerate(selectedObs)
                ])
            sourceSegmentIds = sorted({
                obs.segmentId for obs in selectedObs if obs.segmentId is not None
            }, key=lambda v: str(v))
            sourceLabels = [_normLabel(obs.label) for obs in selectedObs]
            requiredViews = min(
                self.minViews,
                len({obs.viewName for obs in selectedObs}) if selectedObs else 0,
            )
        else:
            measurementSource = "gaussian segments (fallback - no image hand-off)"
            selected, rejected = (
                self._selectRecords(records, means, gaussianColours)
                if numGaussians else ([], [])
            )
            _status(onStatus,
                    f"{self.displayName}: {len(selected)} candidate segment(s) "
                    f"from {len(records)} scene objects (Gaussian fallback)")
            if selected:
                unionIndices = np.unique(np.concatenate([
                    np.asarray(record["gaussianIndices"], dtype=np.int64)
                    for record in selected
                ]))
                unionIndices = unionIndices[
                    (unionIndices >= 0) & (unionIndices < numGaussians)
                ]
                unionPoints = means[unionIndices]
                pointGaussianIndices = unionIndices
                if gaussianColours is not None and len(gaussianColours) == numGaussians:
                    unionColours = np.asarray(gaussianColours[unionIndices], dtype=np.float64)
            sourceSegmentIds = [
                int(r.get("id")) if str(r.get("id")).isdigit() else r.get("id")
                for r in selected
            ]
            sourceLabels = [_recordLabel(r) for r in selected]
            requiredViews = 0

        jsonPath, reportDir = self.reportPaths(plyPath, buildPath)
        imagesDir = None
        if reportDir is not None:
            imagesDir = reportDir / f"{self.reportSuffix}_images"
            imagesDir.mkdir(parents=True, exist_ok=True)
            for stale in imagesDir.glob("cluster_*"):
                if stale.is_file():
                    stale.unlink()

        ctxs = []
        if len(unionPoints):
            reference = None
            if imageMode and selectedObs:
                reference = max(selectedObs, key=lambda obs: len(obs.points)).points
            groups = _spatialClusters(unionPoints, referencePoints=reference)
            segmentOf = {}
            if not imageMode:
                for record in records:
                    rawIndices = record.get("gaussianIndices")
                    if rawIndices is None:
                        continue
                    for gaussianId in np.asarray(rawIndices):
                        segmentOf.setdefault(int(gaussianId), set()).add(record.get("id"))
            minPoints = self.minClusterPoints if imageMode else self.minClusterGaussians
            nextId = 0
            for members in groups:
                if len(members) < minPoints:
                    continue
                clusterPoints = unionPoints[members]
                surface = _fitSurface(clusterPoints)
                contributing = []   # [(observation, pointCount)] image mode
                if imageMode:
                    counts = {}
                    for obsIndex in pointObs[members].tolist():
                        counts[int(obsIndex)] = counts.get(int(obsIndex), 0) + 1
                    contributing = sorted(
                        ((selectedObs[i], n) for i, n in counts.items()),
                        key=lambda pair: pair[1], reverse=True,
                    )
                    viewNames = sorted({obs.viewName for obs, _n in contributing})
                    if len(viewNames) < requiredViews:
                        rejected.append({
                            "label": self.displayName,
                            "reason": (
                                f"seen in only {len(viewNames)} view(s) "
                                f"(<{requiredViews} required) - not multi-view consistent"
                            ),
                            "viewName": ", ".join(viewNames),
                        })
                        continue
                    segIds = sorted({
                        obs.segmentId for obs, _n in contributing
                        if obs.segmentId is not None
                    }, key=lambda v: str(v))
                else:
                    gaussianIds = pointGaussianIndices[members]
                    segIds = sorted({
                        sid for gaussianId in gaussianIds.tolist()
                        for sid in segmentOf.get(int(gaussianId), ())
                        if sid is not None
                    }, key=lambda v: str(v))
                    viewNames = sorted({
                        view for sid in segIds
                        for view in (recordsById.get(sid, {}).get("views") or [])
                    })
                cluster = ForensicCluster(
                    id=nextId, kind=self.kind, label=self.displayName,
                    centroid=[float(v) for v in surface.centroid],
                    bboxMin=[float(v) for v in clusterPoints.min(axis=0)],
                    bboxMax=[float(v) for v in clusterPoints.max(axis=0)],
                    segmentIds=[int(s) if str(s).isdigit() else s for s in segIds],
                    viewNames=viewNames,
                    gaussianIndices=(
                        np.zeros(0, dtype=np.int32) if imageMode
                        else pointGaussianIndices[members].astype(np.int32)
                    ),
                )
                meanColour, redness, redFraction = (
                    _redness(unionColours, members) if unionColours is not None
                    else (None, None, None)
                )
                ctx = _ClusterCtx(
                    cluster=cluster, points=clusterPoints, indices=members,
                    surface=surface, sceneDiag=sceneDiag,
                    meanColour=meanColour, redness=redness,
                    observations=contributing,
                )
                self._baseMetrics(ctx, redFraction)
                self.measure(ctx)
                if ctx.rejectedReason is not None:
                    rejected.append({
                        "label": cluster.label, "reason": ctx.rejectedReason,
                        "viewName": ", ".join(viewNames),
                    })
                    continue
                if imageMode:
                    highlight = _highlightIndices(means, clusterPoints)
                    cluster.gaussianIndices = highlight
                    cluster.metrics["highlightGaussianCount"] = int(len(highlight))
                cluster.id = nextId
                nextId += 1
                ctxs.append(ctx)

        report = AnalysisReport(
            kind=self.kind, displayName=self.displayName,
            plyPath=str(plyPath) if plyPath else None,
            buildPath=str(buildPath) if buildPath else None,
            numGaussians=int(numGaussians),
            measurementSource=measurementSource,
            sourceSegmentIds=sourceSegmentIds,
            sourceLabels=sourceLabels,
            clusters=[ctx.cluster for ctx in ctxs],
            rejected=rejected,
        )
        self.summarise(ctxs, report)

        # Evidence: image-mask crops (image mode) or projected-Gaussians
        # crops (fallback), plus per-kind pattern maps.
        if imagesDir is not None and ctxs:
            for ctx in ctxs:
                stemPrefix = f"cluster_{ctx.cluster.id}"
                if imageMode:
                    for observation, _count in ctx.observations[:3]:
                        crop = _observationCrop(
                            observation, imagesDir, stemPrefix, ctx.surface.centroid
                        )
                        if crop is not None:
                            crop.path = f"{self.reportSuffix}_images/{crop.path}"
                            ctx.cluster.evidence.append(crop)
                else:
                    crops = _bestViewCrops(
                        ctx.points, ctx.surface.centroid, buildPath, imagesDir, stemPrefix
                    )
                    for crop in crops:
                        crop.path = f"{self.reportSuffix}_images/{crop.path}"
                    ctx.cluster.evidence.extend(crops)
                pattern = self.pattern_image(ctx)
                if pattern is not None:
                    fileName = f"{stemPrefix}_pattern.png"
                    pattern.save(imagesDir / fileName)
                    radius = max(ctx.surface.length, ctx.surface.width) / 2.0 or None
                    ctx.cluster.evidence.append(EvidenceImage(
                        kind="pattern_map",
                        label=f"{self.displayName} pattern map (surface projection)",
                        path=f"{self.reportSuffix}_images/{fileName}",
                        navigationPoint=list(ctx.cluster.centroid),
                        navigationRadius=radius,
                    ))
            overview = self.overview_image(ctxs, report)
            if overview is not None:
                overview.save(imagesDir / "overview.png")
                point = report.metrics.get("overviewNavigationPoint") \
                    or (list(ctxs[0].cluster.centroid) if ctxs else None)
                radius = report.metrics.get("overviewNavigationRadius")
                report.evidence.append(EvidenceImage(
                    kind="overview", label="Report overview map",
                    path=f"{self.reportSuffix}_images/overview.png",
                    navigationPoint=point,
                    navigationRadius=radius,
                ))

        if jsonPath is not None:
            try:
                report.save(jsonPath)
                _status(onStatus, f"{self.displayName}: wrote {jsonPath.name} "
                        f"({len(report.clusters)} clusters, {len(rejected)} rejected, "
                        f"{measurementSource})")
            except Exception as error:
                print(f"WARNING: could not save {self.displayName} report ({error})")
        else:
            _status(onStatus, f"{self.displayName}: {len(report.clusters)} clusters "
                    "(no PLY/build location to save the report to)")
        return report

    def _baseMetrics(self, ctx, redFraction):
        surface = ctx.surface
        metrics = ctx.cluster.metrics
        metrics.update({
            "pointCount": int(len(ctx.points)),
            "length": surface.length, "width": surface.width,
            "thickness": surface.thickness,
            "lengthWidthRatio": surface.elongation,
            "eccentricity": surface.eccentricity,
            "hullArea": surface.hullArea, "ellipseArea": surface.ellipseArea,
            "circularity": surface.circularity,
            "planarity": surface.planarity,
            "surface": surface.surfaceKind,
            "majorAxis": [float(v) for v in surface.axes[0]],
            "surfaceNormal": [float(v) for v in surface.axes[2]],
        })
        if ctx.sceneDiag > 0:
            metrics["lengthSceneFraction"] = surface.length / ctx.sceneDiag
        if ctx.meanColour is not None:
            metrics["meanColourRGB"] = [round(float(v), 3) for v in ctx.meanColour]
            metrics["redness"] = ctx.redness
            metrics["reddishFraction"] = redFraction


class BloodstainAnalyser(ForensicAnalyser):
    kind = "bloodstain"
    displayName = "Bloodstain"
    reportSuffix = "bloodstains"
    primaryLabels = frozenset({"bloodstain", "bloodstains", "blood spatter", "blood spatters"})
    secondaryLabels = frozenset({"stain", "stains"})
    # Individual droplets inside one spatter segment can be far smaller than
    # the segment as a whole, hence the lower floors than footprints.
    minClusterGaussians = 15
    minClusterPoints = 80

    def secondary_accept_observation(self, observation, info):
        if info["redness"] is not None and info["redness"] > 0.04:
            return True, ""
        if set(info["topLabels"][:3]) & self.primaryLabels:
            return True, ""
        return False, "generic stain, not distinctly red in image pixels and not blood-like in CLIP top labels"

    def secondary_accept(self, record, ctx):
        if ctx["redness"] is not None and ctx["redness"] > 0.04:
            return True, ""
        tops = set(ctx["topLabels"][:3])
        if tops & self.primaryLabels:
            return True, ""
        return False, "generic stain, not distinctly red and not blood-like in CLIP top labels"

    def measure(self, ctx):
        surface, metrics = ctx.surface, ctx.cluster.metrics
        elong, lengthFrac = surface.elongation, metrics.get("lengthSceneFraction", 0.0)
        horizontal = surface.surfaceKind.startswith("horizontal")
        if elong > 1.15 and surface.width > 1e-12:
            angle = math.degrees(math.asin(min(1.0, surface.width / surface.length)))
        else:
            angle = 90.0
        metrics["angleOfImpactDegrees"] = angle
        reasons = [
            f"length {surface.length:.3f} x width {surface.width:.3f} scene units "
            f"(elongation {elong:.2f}, circularity {surface.circularity:.2f})",
            f"on a {surface.surfaceKind}; planarity {surface.planarity:.2f}",
            f"angle of impact {angle:.0f} deg from width/length (elliptical droplet model)",
        ]
        if ctx.meanColour is not None:
            reasons.append(
                "mean colour RGB "
                + ", ".join(f"{v:.2f}" for v in ctx.meanColour)
                + f", redness {ctx.redness:.2f}"
            )
        if horizontal and surface.planarity > 0.75 and elong < 2.2 and lengthFrac > 0.06:
            label, confidence = "Pool / large deposited stain", 0.65
            reasons.append("large, near-isotropic footprint lying on a horizontal surface")
        elif elong >= 1.3 and lengthFrac < 0.05:
            # Small elongated droplets first: in a group these are spatter
            # (a cast-off *trail* is a group-level reading - see summarise).
            label, confidence = "Impact spatter droplet stain", 0.6
            reasons.append("small oval droplet stain; elongated drops imply an angled trajectory")
        elif elong >= 3.2 and surface.planarity > 0.7:
            label, confidence = "Elongated stain - cast-off / swipe / wipe type", 0.55
            reasons.append("strongly elongated thin stain; direction of travel is its major axis")
        elif elong < 1.6 and surface.circularity > 0.5 and lengthFrac < 0.04:
            label, confidence = "Drip stain (near-circular droplet)", 0.7
            reasons.append("small and near-circular: consistent with a drop falling near-perpendicular to the surface")
        elif elong >= 2.2 and lengthFrac >= 0.04:
            label, confidence = "Elongated deposited stain - transfer / wipe / swipe type", 0.5
            reasons.append("elongated deposited stain without the thin trail form of a cast-off")
        else:
            label, confidence = "Deposited bloodstain", 0.45
            reasons.append("geometry does not separate the more specific pattern types")
        ctx.cluster.label = label
        ctx.cluster.classificationConfidence = confidence
        ctx.cluster.reasons = reasons
        ctx.cluster.summary = (
            f"{label}: {_fmt(surface.length)} x {_fmt(surface.width)} scene units, "
            f"elongation {_fmt(elong, 2)}, angle of impact {_fmt(angle, 0)} deg, "
            f"on a {surface.surfaceKind}."
        )

    def pattern_image(self, ctx):
        surface = ctx.surface
        transform = _CanvasTransform([surface.coords])
        image, draw = _newCanvas(f"Stain {ctx.cluster.id + 1} - surface projection")
        pixels = transform(surface.coords)
        _drawScatter(draw, pixels, _BLOOD)
        centre = transform(np.array([[0.0, 0.0]]))[0]
        halfU = np.array([surface.length / 2.0 * transform.scale, 0.0])
        halfV = np.array([0.0, surface.width / 2.0 * transform.scale])
        draw.ellipse(
            [centre[0] - halfU[0], centre[1] - halfV[1],
             centre[0] + halfU[0], centre[1] + halfV[1]],
            outline=_ACCENT, width=2,
        )
        draw.line([(centre - halfU).tolist(), (centre + halfU).tolist()], fill=_TEXT, width=2)
        draw.line([(centre - halfV).tolist(), (centre + halfV).tolist()], fill=_MUTED, width=1)
        _drawCross(draw, centre)
        angle = ctx.cluster.metrics.get("angleOfImpactDegrees", 90.0)
        draw.text((_CANVAS_MARGIN, _CANVAS[1] - 52),
                  f"L {_fmt(surface.length)}   W {_fmt(surface.width)}   "
                  f"angle of impact {_fmt(angle, 0)} deg", fill=_TEXT, font=_font(16))
        draw.text((_CANVAS_MARGIN, _CANVAS[1] - 28),
                  "major axis = direction of travel (elliptical stains)",
                  fill=_MUTED, font=_font(14))
        return image

    def summarise(self, ctxs, report):
        if not ctxs:
            return
        centroids = np.array([ctx.surface.centroid for ctx in ctxs])
        sceneDiag = ctxs[0].sceneDiag or 0.0
        # Satellite counts: other stains within a generous spatter radius.
        for index, ctx in enumerate(ctxs):
            radius = max(4.0 * ctx.surface.length, 0.06 * sceneDiag)
            nearby = [
                other for otherIndex, other in enumerate(ctxs)
                if otherIndex != index
                and float(np.linalg.norm(other.surface.centroid
                                         - ctx.surface.centroid)) <= radius
            ]
            ctx.cluster.metrics["nearbyStainCount"] = len(nearby)
            if len(nearby) >= 2:
                ctx.cluster.reasons.append(
                    f"grouped with {len(nearby)} nearby stains - consistent with a spatter pattern"
                )
        # Pattern groups by centroid proximity, then convergence per group.
        unionFind = _UnionFind(len(ctxs))
        groupRadius = 0.12 * sceneDiag if sceneDiag > 0 else 0.0
        for i in range(len(ctxs)):
            for j in range(i + 1, len(ctxs)):
                if float(np.linalg.norm(centroids[i] - centroids[j])) <= groupRadius:
                    unionFind.union(i, j)
        groups = {}
        for index in range(len(ctxs)):
            groups.setdefault(unionFind.find(index), []).append(index)

        groupReports = []
        for members in groups.values():
            entry = {"clusterIds": [int(ctxs[m].cluster.id) for m in members],
                     "stainCount": len(members)}
            if len(members) >= 3:
                memberCentroids = centroids[members]
                memberPlane = _fitSurface(memberCentroids)
                # Collinearity, not just elongation: an arc of spatter
                # around an origin is elongated too, but only a trail
                # hugs its major axis (small perpendicular residuals).
                residuals = np.abs(
                    (memberCentroids - memberPlane.centroid) @ memberPlane.axes[1]
                )
                if (memberPlane.length > 2.5 * max(memberPlane.width, 1e-12)
                        and float(residuals.max()) < 0.08 * memberPlane.length):
                    entry["linearTrail"] = True
            directional = [
                ctxs[m] for m in members if ctxs[m].surface.elongation >= 1.3
            ]
            if len(directional) >= 3:
                allPoints = np.vstack([ctx.points for ctx in directional])
                plane = _fitSurface(allPoints)
                intersections = []
                lines = []
                for ctx in directional:
                    point2d = (ctx.surface.centroid - plane.centroid) @ plane.axes[:2].T
                    direction = ctx.surface.axes[0] @ plane.axes[:2].T
                    norm = float(np.linalg.norm(direction))
                    if norm < 1e-9:
                        continue
                    lines.append((point2d, direction / norm))
                for a in range(len(lines)):
                    for b in range(a + 1, len(lines)):
                        p0, d0 = lines[a]
                        p1, d1 = lines[b]
                        matrix = np.stack([d0, -d1], axis=1)
                        det = float(np.linalg.det(matrix))
                        if abs(det) < 1e-9:
                            continue
                        t = np.linalg.solve(matrix, p1 - p0)
                        hit = p0 + d0 * t[0]
                        lo = plane.coords.min(axis=0) - np.ptp(plane.coords, axis=0)
                        hi = plane.coords.max(axis=0) + np.ptp(plane.coords, axis=0)
                        if np.all(hit >= lo) and np.all(hit <= hi):
                            intersections.append(hit)
                if intersections:
                    hits = np.array(intersections)
                    median = np.median(hits, axis=0)
                    spread = float(np.median(np.linalg.norm(hits - median, axis=1)))
                    point3d = plane.centroid + median[0] * plane.axes[0] \
                        + median[1] * plane.axes[1]
                    entry["convergencePoint"] = [float(v) for v in point3d]
                    entry["convergenceSpread"] = spread
                    entry["convergencePairCount"] = int(len(hits))
                    self._overviewPlane = plane
                    self._convergence2d = median
                    report.metrics["overviewNavigationPoint"] = [
                        float(v) for v in point3d
                    ]
                    report.metrics["overviewNavigationRadius"] = max(spread, 0.02 * sceneDiag)
            groupReports.append(entry)
        report.metrics["patternGroupCount"] = len(groupReports)
        report.metrics["patternGroups"] = groupReports

    def overview_image(self, ctxs, report):
        plane = getattr(self, "_overviewPlane", None)
        if plane is None:
            allPoints = np.vstack([ctx.points for ctx in ctxs])
            plane = _fitSurface(allPoints)
        # Fit the canvas to *every* stain projected into the (possibly
        # droplet-group) plane, not just the plane's own points - the pool
        # and drips must stay in frame alongside the convergence group.
        allCoords = np.vstack([
            (ctx.points - plane.centroid) @ plane.axes[:2].T for ctx in ctxs
        ])
        transform = _CanvasTransform([allCoords])
        image, draw = _newCanvas("Bloodstain pattern overview (surface projection)")
        for index, ctx in enumerate(ctxs):
            colour = _PALETTE[index % len(_PALETTE)]
            coords = (ctx.points - plane.centroid) @ plane.axes[:2].T
            _drawScatter(draw, transform(coords), colour, radius=3)
            direction = ctx.surface.axes[0] @ plane.axes[:2].T
            norm = float(np.linalg.norm(direction))
            if norm > 1e-9 and ctx.surface.elongation >= 1.3:
                direction = direction / norm
                centre2d = (ctx.surface.centroid - plane.centroid) @ plane.axes[:2].T
                half = max(ctx.surface.length / 2.0, 1e-9)
                ends = transform(np.stack([
                    centre2d - direction * half * 1.6,
                    centre2d + direction * half * 1.6,
                ]))
                draw.line([tuple(float(v) for v in ends[0]),
                           tuple(float(v) for v in ends[1])], fill=colour, width=2)
        convergence = getattr(self, "_convergence2d", None)
        if convergence is not None:
            pixel = transform(np.asarray(convergence).reshape(1, 2))[0]
            _drawCross(draw, pixel, colour=_ACCENT, arm=14, width=3)
            draw.text((pixel[0] + 16, pixel[1] - 8), "area of convergence",
                      fill=_ACCENT, font=_font(15))
        draw.text((_CANVAS_MARGIN, _CANVAS[1] - 52),
                  f"{len(ctxs)} stains; lines are droplet major axes (direction of travel)",
                  fill=_TEXT, font=_font(15))
        draw.text((_CANVAS_MARGIN, _CANVAS[1] - 28),
                  "cross = median pairwise intersection of directional stains, where fitted",
                  fill=_MUTED, font=_font(13))
        return image


class FootprintAnalyser(ForensicAnalyser):
    kind = "footprint"
    displayName = "Footprint"
    reportSuffix = "footprints"
    primaryLabels = frozenset({"footprint", "footprints", "shoeprint", "shoeprints", "shoe print", "shoe prints"})
    secondaryLabels = frozenset({"shoe", "shoes", "boot", "boots", "sole", "soles"})
    minClusterGaussians = 40
    minClusterPoints = 200

    def secondary_accept_observation(self, observation, info):
        if set(info["topLabels"][:3]) & self.primaryLabels:
            return True, ""
        points = info["points"]
        if len(points) >= 10:
            surface = _fitSurface(points)
            if (surface.planarity > 0.85
                    and surface.thickness < 0.15 * max(surface.length, 1e-9)
                    and surface.length < 0.35 * max(info["sceneDiag"], 1e-9)):
                return True, ""
        return False, "footwear-like mask, but neither print-like in CLIP top labels nor flat/planar in image pixels"

    def secondary_accept(self, record, ctx):
        tops = set(ctx["topLabels"][:3])
        if tops & self.primaryLabels:
            return True, ""
        points = ctx["points"]
        if len(points) >= 10:
            surface = _fitSurface(points)
            # A worn shoe/boot object is bulky; a print is a flat impression.
            if (surface.planarity > 0.85
                    and surface.thickness < 0.15 * max(surface.length, 1e-9)
                    and surface.length < 0.35 * max(ctx["sceneDiag"], 1e-9)):
                return True, ""
        return False, "footwear-like segment, but neither print-like in CLIP top labels nor flat/planar"

    def measure(self, ctx):
        surface, metrics, coords = ctx.surface, ctx.cluster.metrics, ctx.surface.coords
        sceneDiag = ctx.sceneDiag or 0.0
        if sceneDiag > 0 and surface.length > 0.4 * sceneDiag:
            ctx.rejectedReason = (
                f"cluster length {surface.length:.3f} exceeds 40% of the scene "
                "extent - too large for a footprint (likely a floor/object segment)"
            )
            return
        u, v = coords[:, 0], coords[:, 1]
        uSpan = max(float(np.ptp(u)), 1e-12)
        uNorm = (u - u.min()) / uSpan

        def sliceWidth(mask):
            if mask.sum() < 3:
                return 0.0
            return float(np.percentile(v[mask], 99) - np.percentile(v[mask], 1))

        endA = sliceWidth(uNorm < 0.15)
        endB = sliceWidth(uNorm > 0.85)
        toeSign = 1.0 if endB <= endA else -1.0   # tapered end is the toes
        toeEndWidth, heelEndWidth = (endB, endA) if toeSign > 0 else (endA, endB)
        toeDir = surface.axes[0] * toeSign
        metrics["toeDirection"] = [float(x) for x in toeDir]
        metrics["toeOrientationConfidence"] = 0.55

        # Zone widths along the toe axis (heel third opposite the toes).
        along = uNorm if toeSign > 0 else 1.0 - uNorm   # 0 = heel, 1 = toe tip
        heelMask = along < 1.0 / 3.0
        midMask = (along >= 1.0 / 3.0) & (along < 2.0 / 3.0)
        ballMask = (along >= 0.55) & (along < 0.85)
        metrics["heelWidth"] = sliceWidth(heelMask)
        metrics["midfootWidth"] = sliceWidth(midMask)
        metrics["ballWidth"] = sliceWidth(ballMask)
        metrics["toeEndWidth"] = toeEndWidth
        metrics["heelEndWidth"] = heelEndWidth
        metrics["lengthWidthRatio"] = surface.length / surface.width \
            if surface.width > 1e-12 else 0.0

        # Occupancy arch index (grid contact-area proxy, middle third share).
        nu, nv = 40, 20
        ui = np.clip(((u - u.min()) / uSpan * nu).astype(int), 0, nu - 1)
        vSpan = max(float(np.ptp(v)), 1e-12)
        vi = np.clip(((v - v.min()) / vSpan * nv).astype(int), 0, nv - 1)
        if toeSign < 0:
            ui = nu - 1 - ui
        occupied = np.zeros((nu, nv), dtype=bool)
        occupied[ui, vi] = True
        total = int(occupied.sum())
        midOccupied = int(occupied[nu // 3: 2 * nu // 3].sum())
        archIndex = midOccupied / total if total else 0.0
        metrics["archIndex"] = archIndex
        archType = "high" if archIndex < 0.21 else ("flat" if archIndex > 0.26 else "normal")
        metrics["archType"] = archType

        ctx.cluster.label = "Footprint"
        ctx.cluster.classificationConfidence = 0.7
        ctx.cluster.reasons = [
            f"length {surface.length:.3f} x width {surface.width:.3f} scene units "
            f"(length/width {metrics['lengthWidthRatio']:.2f})",
            f"arch index {archIndex:.2f} -> {archType} arch (occupancy thirds; indicative only)",
            "toe direction inferred from end taper (toe end narrower)",
            f"planar impression on a {surface.surfaceKind} (thickness {surface.thickness:.3f})",
        ]
        ctx.cluster.summary = (
            f"Footprint {ctx.cluster.id + 1}: {_fmt(surface.length)} x "
            f"{_fmt(surface.width)} scene units, {archType} arch "
            f"(arch index {_fmt(archIndex, 2)}), ball width "
            f"{_fmt(metrics['ballWidth'])}, heel width {_fmt(metrics['heelWidth'])}."
        )
        # Stash the zone layout for the pattern image.
        ctx._toeSign = toeSign
        ctx._along = along

    def pattern_image(self, ctx):
        surface = ctx.surface
        transform = _CanvasTransform([surface.coords])
        image, draw = _newCanvas(f"Footprint {ctx.cluster.id + 1} - surface projection")
        metrics = ctx.cluster.metrics
        toeSign = getattr(ctx, "_toeSign", 1.0)
        uMin, uMax = surface.coords[:, 0].min(), surface.coords[:, 0].max()
        vMin, vMax = surface.coords[:, 1].min(), surface.coords[:, 1].max()
        # Zone bands along the length axis: heel | midfoot | ball/toe.
        corners = transform(np.array([
            [uMin, vMin], [uMax, vMax],
        ]))
        x0, x1 = float(corners[0][0]), float(corners[1][0])
        y0, y1 = float(corners[1][1]), float(corners[0][1])
        bounds = [x0, x0 + (x1 - x0) / 3.0, x0 + 2 * (x1 - x0) / 3.0, x1]
        if toeSign < 0:
            bounds = list(reversed(bounds))
        zoneLabels = ["HEEL", "MIDFOOT (arch)", "BALL / TOES"]
        zoneColours = [_MUTED, _BLOOD, _ACCENT]
        for zone in range(3):
            xa, xb = bounds[zone], bounds[zone + 1]
            draw.rectangle([min(xa, xb), y0, max(xa, xb), y1],
                           outline=zoneColours[zone], width=2)
            draw.text(((xa + xb) / 2.0 - 34, y0 - 22), zoneLabels[zone],
                      fill=zoneColours[zone], font=_font(13))
        _drawScatter(draw, transform(surface.coords), _ACCENT)
        centre = transform(np.array([[0.0, 0.0]]))[0]
        _drawCross(draw, centre)
        draw.text((_CANVAS_MARGIN, _CANVAS[1] - 52),
                  f"L {_fmt(surface.length)}   W {_fmt(surface.width)}   "
                  f"arch index {_fmt(metrics.get('archIndex', 0.0), 2)} ({metrics.get('archType', '?')})",
                  fill=_TEXT, font=_font(16))
        draw.text((_CANVAS_MARGIN, _CANVAS[1] - 28),
                  "toe direction inferred from taper; zones are length thirds",
                  fill=_MUTED, font=_font(14))
        return image

    def summarise(self, ctxs, report):
        if len(ctxs) < 2:
            if ctxs:
                report.metrics["printCount"] = 1
            return
        report.metrics["printCount"] = len(ctxs)
        centroids = np.array([ctx.surface.centroid for ctx in ctxs])
        meanCentroid = centroids.mean(axis=0)
        centred = centroids - meanCentroid
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        travel = np.asarray(vt[0], dtype=np.float64)
        plane = _fitSurface(np.vstack([ctx.points for ctx in ctxs]))
        lateral = np.asarray(plane.axes[1], dtype=np.float64)
        lateral = lateral - travel * float(lateral @ travel)
        norm = float(np.linalg.norm(lateral))
        if norm > 1e-9:
            lateral = lateral / norm
        toeVotes = np.array([
            float(np.asarray(ctx.cluster.metrics.get("toeDirection", [0, 0, 0])) @ travel)
            for ctx in ctxs
        ])
        if float(np.median(toeVotes)) < 0:
            travel = -travel
            toeVotes = -toeVotes
        along = centred @ travel
        order = np.argsort(along)
        ordered = [ctxs[int(i)] for i in order]
        orderedCentroids = centroids[order]
        lateralOffset = (orderedCentroids - meanCentroid) @ lateral

        steps = [
            float(np.linalg.norm(orderedCentroids[i + 1] - orderedCentroids[i]))
            for i in range(len(ordered) - 1)
        ]
        strides = [
            float(np.linalg.norm(orderedCentroids[i + 2] - orderedCentroids[i]))
            for i in range(len(ordered) - 2)
        ]

        def meanOrNone(values):
            return float(np.mean(values)) if values else None

        report.metrics.update({
            "orderedPrintIds": [int(ctx.cluster.id) for ctx in ordered],
            "directionOfTravel": [float(v) for v in travel],
            "directionOfTravelAzimuthDegrees": float(
                math.degrees(math.atan2(travel[0], travel[2]))
            ),
            "meanStepLength": meanOrNone(steps),
            "meanStrideLength": meanOrNone(strides),
            "stepLengthStdDev": float(np.std(steps)) if steps else None,
            "strideWidthMeanAbsDeviation": float(np.mean(np.abs(
                lateralOffset - lateralOffset.mean()
            ))) if len(lateralOffset) else None,
            "gaitRegularityCv": float(np.std(steps) / np.mean(steps))
            if steps and np.mean(steps) > 0 else None,
        })
        lengths = np.array([ctx.surface.length for ctx in ordered])
        widths = np.array([ctx.surface.width for ctx in ordered])
        if len(lengths) > 1 and lengths.mean() > 0:
            report.metrics["lengthCv"] = float(lengths.std() / lengths.mean())
            report.metrics["widthCv"] = float(widths.std() / widths.mean()) \
                if widths.mean() > 0 else None
            report.metrics["medianLength"] = float(np.median(lengths))
        for ctx, lengthRatio in zip(ordered, lengths / max(np.median(lengths), 1e-12)):
            ctx.cluster.metrics["lengthRelativeToMedian"] = float(lengthRatio)

        # Laterality relative to the gait line (assumes COLMAP world-up of
        # -Y, so the walker's left is cross(up, travel)). Recorded as a
        # low-confidence reading, never as fact.
        up = np.array([0.0, -1.0, 0.0])
        leftVec = np.cross(up, travel)
        leftNorm = float(np.linalg.norm(leftVec))
        if leftNorm > 1e-9:
            leftVec = leftVec / leftNorm
            for ctx, centroid in zip(ordered, orderedCentroids):
                side = float((centroid - meanCentroid) @ leftVec)
                ctx.cluster.metrics["sideRelativeToTravel"] = (
                    "left of travel direction" if side > 0 else "right of travel direction"
                )
                ctx.cluster.metrics["lateralityConfidence"] = 0.35

        self._gaitOrder = [ctx.cluster.id for ctx in ordered]
        self._overviewPlane = plane
        report.metrics["overviewNavigationPoint"] = [float(v) for v in meanCentroid]
        report.metrics["overviewNavigationRadius"] = float(
            max(np.ptp(centroids, axis=0).max() / 2.0, 1e-6)
        )

    def overview_image(self, ctxs, report):
        plane = getattr(self, "_overviewPlane", None)
        if plane is None:
            plane = _fitSurface(np.vstack([ctx.points for ctx in ctxs]))
        order = getattr(self, "_gaitOrder", [ctx.cluster.id for ctx in ctxs])
        byId = {ctx.cluster.id: ctx for ctx in ctxs}
        transform = _CanvasTransform([plane.coords])
        image, draw = _newCanvas("Footprint gait overview (surface projection)")
        for position, clusterId in enumerate(order):
            ctx = byId.get(clusterId)
            if ctx is None:
                continue
            colour = _PALETTE[position % len(_PALETTE)]
            coords = (ctx.points - plane.centroid) @ plane.axes[:2].T
            _drawScatter(draw, transform(coords), colour, radius=3)
            centre2d = (ctx.surface.centroid - plane.centroid) @ plane.axes[:2].T
            pixel = transform(centre2d.reshape(1, 2))[0]
            draw.ellipse([pixel[0] - 14, pixel[1] - 14, pixel[0] + 14,
                          pixel[1] + 14], outline=colour, width=2)
            draw.text((pixel[0] + 16, pixel[1] - 62), str(position + 1),
                      fill=colour, font=_font(28))
            toe = np.asarray(ctx.cluster.metrics.get("toeDirection", [0, 0, 0]), dtype=np.float64)
            toe2d = toe @ plane.axes[:2].T
            toeNorm = float(np.linalg.norm(toe2d))
            if toeNorm > 1e-9:
                tip = transform((centre2d + toe2d / toeNorm
                                 * max(ctx.surface.length, 1e-9) * 0.75).reshape(1, 2))[0]
                draw.line([tuple(float(v) for v in pixel),
                           tuple(float(v) for v in tip)], fill=colour, width=2)
        travel = report.metrics.get("directionOfTravel")
        steps = report.metrics.get("meanStepLength")
        draw.text((_CANVAS_MARGIN, _CANVAS[1] - 52),
                  f"{len(ctxs)} prints in travel order; "
                  f"mean step {_fmt(steps) if steps else '-'} scene units",
                  fill=_TEXT, font=_font(15))
        draw.text((_CANVAS_MARGIN, _CANVAS[1] - 28),
                  "numbers = gait order; short ticks point toward the toes",
                  fill=_MUTED, font=_font(13))
        return image


ANALYSER_CLASSES = (BloodstainAnalyser, FootprintAnalyser)


def AnalyserForKind(kind):
    for cls in ANALYSER_CLASSES:
        if cls.kind == kind:
            return cls()
    return None


def AnalyseScene(records, splat, buildPath=None, plyPath=None, onStatus=None):
    """Run every registered analyser. Returns (reports, errors) where errors
    is a list of (kind, message) for kinds that failed - one kind failing
    never blocks the others or the segmentation results.

    Image observations are resolved once here (segmentation hand-off,
    triangulated) and shared by all analysers; when none are available an
    empty list tells them to use the Gaussian-segment fallback."""
    reports, errors = [], []
    buildPath, plyPath = _deriveBuildPly(splat, buildPath, plyPath)
    observations = []
    try:
        resolved = _ResolveObservations(splat, records or [], buildPath, plyPath, onStatus)
        if resolved:
            observations = resolved
    except Exception as error:
        print(f"WARNING: forensic image observations unavailable ({error}); "
              "falling back to Gaussian segments")
    for cls in ANALYSER_CLASSES:
        analyser = cls()
        try:
            reports.append(analyser.analyse(
                records, splat, buildPath=buildPath, plyPath=plyPath,
                onStatus=onStatus, observations=observations,
            ))
        except Exception as error:
            import traceback

            traceback.print_exc()
            errors.append((cls.kind, str(error)))
    return reports, errors


def DiscoverReports(buildPath=None, plyDir=None):
    """[(kind, jsonPath)] for existing reports under a build's output dir,
    found by asking each registered analyser for its file pattern - the
    caller (project tree) needs no knowledge of kinds or file names."""
    if plyDir is not None:
        directory = Path(plyDir)
    elif buildPath is not None:
        directory = Path(buildPath) / "output"
    else:
        return []
    found = []
    if directory.exists():
        for cls in ANALYSER_CLASSES:
            for jsonPath in sorted(directory.glob(f"*_{cls.reportSuffix}.json")):
                found.append((cls.kind, jsonPath))
    found.sort(key=lambda entry: str(entry[1]))
    return found
