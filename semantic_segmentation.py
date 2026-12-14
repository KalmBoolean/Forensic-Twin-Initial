"""Semantic segmentation of a built 2D Gaussian splat by lifting 2D masks.

Pipeline (mask lifting, as in Gaussian Grouping / SAGA style work):

  1. For a subsample of the reconstruction's views, run SAM automatic mask
     generation (segmenter.py) and embed every mask with DINOv2 (dino.py).
  2. Lift each mask to Gaussians: project the Gaussian centres into the
     view (itssocooked.py), keep those inside the mask that are not behind
     the rendered surface (depth-gated against the splat's own depth), and
     vote with their opacity. This yields one *local* segment (a weighted
     set of Gaussian indices) per mask per view.
  3. Merge local segments across views into segments (parts and wholes
     alike): two locals are the same segment when their Gaussian sets
     overlap heavily (containment) at a similar scale and their DINO
     embeddings agree. Near-duplicate masks inside one view merge only on
     near-identical IoU, and cross-scale part/whole pairs deliberately do
     not merge - they are linked hierarchically in step 5 instead, so
     parts are not collapsed into wholes.
  4. Resolve conflicts: a Gaussian belongs to the segment that voted for
     it most strongly in total (its "own" set).
  5. Hierarchy: a segment's parent is the smallest larger segment whose
     pre-assignment support contains most of its support (e.g. wheel ->
     car -> vehicle). A parent record's indices are the union of its whole
     subtree, so selecting it highlights everything under it.
  6. Name each segment with CLIP zero-shot (labeller.py - DINO has no text
     encoder, so it cannot do this step): masked crops from the best
     views of the segment vs. text prompts over an object vocabulary.

Results are plain dicts (see the record keys in SegmentScene) with the
Gaussian indices kept as a numpy array. They are cached next to the PLY
as ``<stem>_semantics.json`` + ``<stem>_semantics.npz`` so reopening a
build does not need SAM again, and attached to the splat object as
``splat.semanticSegments``.
"""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from itssocooked import GaussianProjector

SH_C0 = 0.28209479177387814

# Bump whenever the labelling method changes materially (model/crops):
# sidecars stamped with any other version are ignored and re-segmented,
# so an upgraded labeller never silently reuses stale wrong names.
SEMANTICS_VERSION = "13-linspace-opacity"


def _status(onStatus, message):
    print(message)
    if onStatus is not None:
        onStatus(message)


# --------------------------------------------------------------------- views

def _Pose(image):
    """world->camera (R, t) across pycolmap versions (mirrors splatjs._Pose)."""
    cfw = getattr(image, "cam_from_world", None)
    if cfw is not None:
        if callable(cfw):
            cfw = cfw()
        M = np.asarray(cfw.matrix(), dtype=np.float64)
        return M[:, :3], M[:, 3]
    return np.asarray(image.rotation_matrix(), dtype=np.float64), np.asarray(image.tvec, dtype=np.float64)


class ColmapViewCamera:
    """Adapter giving a COLMAP view the camera.py interface the projector
    and gaussplat.Render expect (image_width/height, K, view_matrix())."""

    def __init__(self, name, fx, fy, cx, cy, width, height, R, t):
        self.name = name
        self.fx, self.fy = float(fx), float(fy)
        self.cx, self.cy = float(cx), float(cy)
        self.width, self.height = int(width), int(height)
        self.R = np.asarray(R, dtype=np.float64)
        self.t = np.asarray(t, dtype=np.float64)

    @property
    def image_width(self):
        return self.width

    @property
    def image_height(self):
        return self.height

    @property
    def K(self):
        return torch.tensor(
            [[self.fx, 0.0, self.cx],
             [0.0, self.fy, self.cy],
             [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )

    def view_matrix(self):
        viewmat = np.eye(4, dtype=np.float32)
        viewmat[:3, :3] = self.R
        viewmat[:3, 3] = self.t
        return torch.tensor(viewmat, dtype=torch.float32)

    def view_matrix_with_roll(self):
        return self.view_matrix()

    def Scaled(self, maxSide):
        if max(self.width, self.height) <= maxSide:
            return self
        scale = maxSide / max(self.width, self.height)
        newWidth = max(1, round(self.width * scale))
        newHeight = max(1, round(self.height * scale))
        return ColmapViewCamera(
            self.name,
            self.fx * newWidth / self.width,
            self.fy * newHeight / self.height,
            self.cx * newWidth / self.width,
            self.cy * newHeight / self.height,
            newWidth, newHeight, self.R, self.t,
        )


def ResolveViews(buildPath):
    """[(name, imagePath, ColmapViewCamera)] for a build directory.

    Prefers the undistorted reconstruction (what training actually used);
    falls back to the raw sparse model + images.
    """
    import pycolmap

    buildPath = Path(buildPath)
    candidates = [
        (buildPath / "undistorted" / "sparse" / "0", buildPath / "undistorted" / "images"),
        (buildPath / "undistorted" / "sparse", buildPath / "undistorted" / "images"),
        (buildPath / "sparse" / "0", buildPath / "images"),
    ]
    modelDir = imageDir = None
    for candidateModel, candidateImages in candidates:
        if candidateModel.exists() and candidateImages.exists():
            modelDir, imageDir = candidateModel, candidateImages
            break
    if modelDir is None:
        raise RuntimeError(
            f"no COLMAP reconstruction + images found under {buildPath} "
            "(expected undistorted/sparse/0 + undistorted/images, "
            "or sparse/0 + images)"
        )

    reconstruction = pycolmap.Reconstruction(str(modelDir))
    views = []
    for imageId in sorted(reconstruction.images.keys()):
        image = reconstruction.images[imageId]
        camera = reconstruction.cameras[image.camera_id]
        K = np.asarray(camera.calibration_matrix(), dtype=np.float64)
        imagePath = imageDir / image.name
        if not imagePath.exists():
            alternate = buildPath / "images" / image.name
            if alternate.exists():
                imagePath = alternate
            else:
                continue
        R, t = _Pose(image)
        views.append({
            "name": image.name,
            "imagePath": imagePath,
            "camera": ColmapViewCamera(
                image.name, K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                int(camera.width), int(camera.height), R, t,
            ),
        })
    if not views:
        raise RuntimeError(f"no usable views in {buildPath}")
    return views


def SubsampleViews(views, maxViews):
    """Evenly spaced views by capture order (first, last, and uniformly
    between). Pose-diverse (farthest-point) selection was tried and
    reverted: seeding with extreme poses over-weights wide establishing
    frames whose background masks merge into mega-segments."""
    if maxViews <= 0 or len(views) <= maxViews:
        return list(views)
    indices = np.unique(
        np.linspace(0, len(views) - 1, maxViews).round().astype(int)
    )
    return [views[int(index)] for index in indices]


# --------------------------------------------------------------------- splat

def AlignSplat2D(splat):
    """Make splat._splat2d line up 1:1 with splat.splats (the PLY order).

    Train2D keeps trainer buffers filtered by raw opacity, while the
    exported PLY additionally applies the Mip opacity bake, so the two
    can differ by borderline splats. Segment indices are defined on the
    PLY/GaussianModel order (that is the file the user asked to segment);
    when the counts disagree, rebuild the 2D params from the model.
    """
    model = getattr(splat, "splats", None)
    if model is None or not hasattr(model, "get_xyz"):
        return
    params = getattr(splat, "_splat2d", None)
    if params is None:
        return
    try:
        if len(params["xyz"]) == len(model.get_xyz):
            return
    except Exception:
        return
    try:
        from splat2d import ParamsFromGaussianModel
        splat._splat2d = ParamsFromGaussianModel(
            model, str(getattr(splat, "device", "cuda"))
        )
        print("semantic segmentation: realigned 2D params to PLY Gaussian order")
    except Exception as error:
        print(f"WARNING: could not realign 2D params ({error}); "
              "highlighting may be offset")


def SegmentPoints(splat, indices, maxPoints=4096):
    """World points of the given Gaussians (subsampled), for camera framing."""
    means = GaussianProjector(splat).Means().detach().cpu().numpy()
    ids = np.asarray(indices, dtype=np.int64).reshape(-1)
    ids = ids[(ids >= 0) & (ids < len(means))]
    if len(ids) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    points = means[ids].astype(np.float32)
    if len(points) > maxPoints:
        pick = np.linspace(0, len(points) - 1, maxPoints).round().astype(int)
        points = points[pick]
    return points


# -------------------------------------------------------------- highlight

def ClearHighlight(splat):
    """Restore the original colours saved by SetHighlightRed (no-op if none)."""
    entries = getattr(splat, "_semanticHighlight", None)
    if not entries:
        return
    try:
        splat._semanticHighlight = None
    except Exception:
        pass
    with torch.no_grad():
        for tensor, indices, backup in entries:
            try:
                tensor[indices] = backup
            except Exception:
                pass


def _paintRows(tensor, indices, rowValues):
    """Backup tensor[indices] and overwrite those rows with rowValues."""
    backup = tensor[indices].clone()
    value = torch.zeros(
        (len(indices),) + tuple(tensor.shape[1:]),
        device=tensor.device, dtype=tensor.dtype,
    )
    value[...] = torch.as_tensor(
        rowValues, device=tensor.device, dtype=tensor.dtype
    )
    tensor[indices] = value
    return backup


def SetHighlightRed(splat, indices):
    """Paint the given Gaussians pure red in every representation the
    renderer uses (2D disc colour logits, INRIA DC/rest SH, loader dict),
    saving the originals for ClearHighlight. Rendering then needs no
    highlight-aware code path - the viewport just draws red Gaussians."""
    AlignSplat2D(splat)
    ClearHighlight(splat)

    ids = np.asarray(indices, dtype=np.int64).reshape(-1)
    if len(ids) == 0:
        return
    entries = []

    def indexFor(tensor):
        picked = ids[ids < tensor.shape[0]]
        return torch.as_tensor(picked, dtype=torch.long, device=tensor.device)

    with torch.no_grad():
        if isinstance(splat, dict) and "colorLogit" in splat:
            paramsList = [splat]
            modelList = []
        elif isinstance(splat, dict) and "sh0" in splat:
            paramsList = []
            modelList = [splat]
        else:
            params = getattr(splat, "_splat2d", None)
            paramsList = [params] if isinstance(params, dict) and "colorLogit" in params else []
            model = getattr(splat, "splats", None)
            modelList = [model] if model is not None else []

        for params in paramsList:
            tensor = params["colorLogit"]
            picked = indexFor(tensor)
            if len(picked) == 0:
                continue
            entries.append((tensor, picked, _paintRows(
                tensor, picked, [4.59511985, -4.59511985, -4.59511985]
            )))
            rest = params.get("sh")
            if rest is not None and rest.numel():
                pickedRest = indexFor(rest)
                if len(pickedRest):
                    entries.append((rest, pickedRest, rest[pickedRest].clone()))
                    rest[pickedRest] = 0

        for model in modelList:
            if isinstance(model, dict) and "sh0" in model:
                tensor = model["sh0"]
                picked = indexFor(tensor)
                if len(picked):
                    redDc = [(1.0 - 0.5) / SH_C0, (0.0 - 0.5) / SH_C0, (0.0 - 0.5) / SH_C0]
                    entries.append((tensor, picked, _paintRows(tensor, picked, redDc)))
                rest = model.get("shN")
                if rest is not None and rest.numel():
                    pickedRest = indexFor(rest)
                    if len(pickedRest):
                        entries.append((rest, pickedRest, rest[pickedRest].clone()))
                        rest[pickedRest] = 0
            elif hasattr(model, "_features_dc"):
                tensor = model._features_dc
                picked = indexFor(tensor)
                if len(picked):
                    redDc = [(0.5) / SH_C0, (-0.5) / SH_C0, (-0.5) / SH_C0]
                    entries.append((tensor, picked, _paintRows(tensor, picked, redDc)))
                rest = getattr(model, "_features_rest", None)
                if rest is not None and rest.numel():
                    pickedRest = indexFor(rest)
                    if len(pickedRest):
                        entries.append((rest, pickedRest, rest[pickedRest].clone()))
                        rest[pickedRest] = 0

    try:
        splat._semanticHighlight = entries or None
    except Exception:
        pass


# ------------------------------------------------------------------ merging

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
        rootFirst, rootSecond = self.find(first), self.find(second)
        if rootFirst != rootSecond:
            self.parent[rootSecond] = rootFirst


def _OverlapPairs(localsList, numGaussians):
    """[(i, j, overlapCount)] for local segment pairs sharing Gaussians."""
    count = len(localsList)
    if count < 2:
        return []
    try:
        from scipy import sparse

        rows = np.concatenate([
            np.full(len(local["ids"]), index, dtype=np.int64)
            for index, local in enumerate(localsList)
        ])
        cols = np.concatenate([local["ids"] for local in localsList]).astype(np.int64)
        incidence = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(count, numGaussians),
        )
        overlap = (incidence @ incidence.T).tocoo()
        return [
            (int(i), int(j), float(value))
            for i, j, value in zip(overlap.row, overlap.col, overlap.data)
            if i < j and value > 0
        ]
    except Exception:
        pass

    # Fallback: inverted index over Gaussians seen by >= 2 locals.
    byGaussian = {}
    for index, local in enumerate(localsList):
        for gaussianId in local["ids"].tolist():
            byGaussian.setdefault(int(gaussianId), []).append(index)
    overlaps = {}
    for members in byGaussian.values():
        if len(members) < 2:
            continue
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                key = (members[a], members[b])
                overlaps[key] = overlaps.get(key, 0) + 1
    return [(i, j, float(value)) for (i, j), value in overlaps.items()]


def _DinoCosine(first, second):
    if first is None or second is None:
        return None
    firstNorm = float(np.linalg.norm(first))
    secondNorm = float(np.linalg.norm(second))
    if firstNorm == 0.0 or secondNorm == 0.0:
        return None
    return float(first @ second) / (firstNorm * secondNorm)


def _Clamp01(value):
    try:
        number = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(number):
        return 0.0
    return max(0.0, min(1.0, number))


def _SegmentConfidence(candidate, sampledViews):
    """Existence confidence in [0, 1] for a candidate segment.

    Combines independent evidence (SAM's own score is deliberately
    low-weighted: its predicted-IoU values cluster near the top and are
    not calibrated probabilities):
      * SAM score (median over member locals), clamped to [0, 1];
      * multi-view support (distinct views, saturating at 3);
      * vote strength (mean winning vote, saturating exponential);
      * assignment margin (how decisively it won its Gaussians).
    """
    samScore = _Clamp01(candidate.get("samScore", 0.0))
    viewDenominator = min(3, max(1, int(sampledViews)))
    viewSupport = _Clamp01(len(candidate.get("views", [])) / viewDenominator)
    voteStrength = 1.0 - float(np.exp(-max(0.0, float(candidate.get("meanVote", 0.0)))))
    margin = _Clamp01(candidate.get("assignmentMargin", 0.0))
    return (
        0.20 * samScore
        + 0.30 * viewSupport
        + 0.30 * voteStrength
        + 0.20 * margin
    )


def _LabelConfidence(score, topLabels, agreement):
    """Label confidence in [0, 1] from CLIP evidence.

    Raw CLIP cosines are not probabilities (correct labels here score
    ~0.22-0.35, wrong ones ~0.20), so score is rescaled, and combined
    with the top1-top2 margin and cross-view label agreement, which
    separate correct from guessed labels far better than cosine alone.
    """
    scoreComponent = _Clamp01((float(score) - 0.12) / 0.20)
    secondScore = float(topLabels[1]["score"]) if topLabels and len(topLabels) > 1 else 0.0
    marginComponent = _Clamp01((float(score) - secondScore) / 0.05) if topLabels else 0.0
    if agreement is None:
        return 0.55 * scoreComponent + 0.45 * marginComponent
    return (
        0.45 * scoreComponent
        + 0.35 * marginComponent
        + 0.20 * _Clamp01(agreement)
    )


def _PruneCandidates(candidates, keepFlags):
    """Drop candidates and repair the hierarchy among the survivors.

    A kept candidate whose parent was pruned is reattached to its nearest
    kept ancestor (or becomes a root); children lists, depths and subtree
    unions are recomputed. Returns ``(keptCandidates, keptOldIndices)``
    with ``parentIdx`` remapped to positions in the new list.
    """
    keptIndices = [index for index, keep in enumerate(keepFlags) if keep]
    remap = {old: new for new, old in enumerate(keptIndices)}

    kept = []
    for old in keptIndices:
        candidate = dict(candidates[old])
        parentIdx = candidate.get("parentIdx")
        newParent = None
        seen = set()
        while parentIdx is not None and parentIdx not in seen:
            seen.add(parentIdx)
            if keepFlags[parentIdx]:
                newParent = remap[parentIdx]
                break
            parentIdx = candidates[parentIdx].get("parentIdx")
        candidate["parentIdx"] = newParent
        candidate["children"] = []
        kept.append(candidate)

    for newIndex, candidate in enumerate(kept):
        if candidate["parentIdx"] is not None:
            kept[candidate["parentIdx"]]["children"].append(newIndex)

    for candidate in kept:
        depth = 0
        parentIdx = candidate["parentIdx"]
        seen = set()
        while parentIdx is not None and parentIdx not in seen:
            seen.add(parentIdx)
            depth += 1
            parentIdx = kept[parentIdx]["parentIdx"]
        candidate["depth"] = depth

    supportSizes = [
        len(candidate["support"]) if candidate.get("support") is not None
        else len(candidate["ids"])
        for candidate in kept
    ]
    for index in np.argsort(supportSizes):
        candidate = kept[int(index)]
        merged = [np.asarray(candidate["ids"], dtype=np.int32)]
        for child in candidate["children"]:
            merged.append(np.asarray(kept[child]["subtreeIds"], dtype=np.int32))
        candidate["subtreeIds"] = merged[0] if len(merged) == 1 else np.unique(
            np.concatenate(merged)
        ).astype(np.int32)

    return kept, keptIndices


def _MergeLocals(localsList, numGaussians, containment=0.55,
                 sameViewJaccard=0.7, dinoCosine=0.35, minSizeRatio=0.35):
    """Group locals that show the *same* segment (part or whole) across views.

    Scale-aware: a part local (e.g. a wheel) is a near-perfect subset of a
    whole-object local (the car) in every view, so containment alone would
    always merge part into whole and flatten the hierarchy. Pairs whose
    sizes differ by more than ``minSizeRatio`` therefore do not merge here;
    _BuildHierarchy links them as parent/child afterwards instead.
    """
    unionFind = _UnionFind(len(localsList))
    sizes = [len(local["ids"]) for local in localsList]

    for i, j, overlap in _OverlapPairs(localsList, numGaussians):
        union = sizes[i] + sizes[j] - overlap
        jaccard = overlap / union if union > 0 else 0.0
        containmentScore = overlap / max(1, min(sizes[i], sizes[j]))
        sizeRatio = min(sizes[i], sizes[j]) / max(1, max(sizes[i], sizes[j]))

        if localsList[i]["viewIdx"] == localsList[j]["viewIdx"]:
            if jaccard >= sameViewJaccard:
                unionFind.union(i, j)
            continue

        if containmentScore >= 0.9 and sizeRatio >= 0.5:
            unionFind.union(i, j)
            continue
        if containmentScore < containment or sizeRatio < minSizeRatio:
            continue
        cosine = _DinoCosine(localsList[i].get("feat"), localsList[j].get("feat"))
        if cosine is None or cosine >= dinoCosine:
            unionFind.union(i, j)

    groups = {}
    for index in range(len(localsList)):
        groups.setdefault(unionFind.find(index), []).append(index)
    return list(groups.values())


def _FinalAssignment(localsList, groups, numGaussians, minVote=0.25, returnStats=False):
    """One winning segment per Gaussian, per group.

    Votes are specificity-normalised (divided by sqrt of the group's
    support size): a part's Gaussians receive equal raw votes from the
    part masks and the containing whole-object masks, so without this the
    part would win or lose its own Gaussians by tie-break luck. The most
    specific segment wins each Gaussian as its "own" set; ancestors still
    include it via their subtree union (_BuildHierarchy).
    """
    numGroups = len(groups)
    if numGroups == 0:
        return ([], []) if returnStats else []
    groupOfLocal = np.empty(len(localsList), dtype=np.int64)
    for groupIdx, members in enumerate(groups):
        for localIdx in members:
            groupOfLocal[localIdx] = groupIdx

    idsAll = np.concatenate([local["ids"] for local in localsList]).astype(np.int64)
    weightsAll = np.concatenate([local["weights"] for local in localsList]).astype(np.float64)
    entryLocal = np.concatenate([
        np.full(len(local["ids"]), index, dtype=np.int64)
        for index, local in enumerate(localsList)
    ])
    entryGroup = groupOfLocal[entryLocal]

    keys = idsAll * numGroups + entryGroup
    uniqueKeys, inverse = np.unique(keys, return_inverse=True)
    votes = np.zeros(len(uniqueKeys), dtype=np.float64)
    np.add.at(votes, inverse, weightsAll)

    gaussianIds = uniqueKeys // numGroups
    groupIds = uniqueKeys % numGroups

    supportSizes = np.ones(numGroups, dtype=np.float64)
    for groupIdx, members in enumerate(groups):
        if members:
            supportSizes[groupIdx] = len(np.unique(np.concatenate([
                localsList[member]["ids"] for member in members
            ])))
    scores = votes / np.sqrt(supportSizes[groupIds])

    # First (best specificity-normalised vote) entry per Gaussian.
    order = np.lexsort((-scores, gaussianIds))
    sortedGaussians = gaussianIds[order]
    sortedVotes = votes[order]
    first = np.ones(len(order), dtype=bool)
    if len(order) > 1:
        first[1:] = sortedGaussians[1:] != sortedGaussians[:-1]
    bestPositions = np.nonzero(first)[0]
    bestOrder = order[bestPositions]
    bestGaussians = gaussianIds[bestOrder]
    bestGroups = groupIds[bestOrder]
    bestVotes = votes[bestOrder]

    # Runner-up raw vote per winning Gaussian (0 if uncontested): the raw
    # margin over the next segment is a per-Gaussian assignment confidence.
    runnerVotes = np.zeros(len(bestPositions), dtype=np.float64)
    if len(bestPositions):
        secondPositions = bestPositions + 1
        hasSecond = secondPositions < len(order)
        if hasSecond.any():
            secondGaussians = np.where(
                hasSecond,
                sortedGaussians[np.minimum(secondPositions, len(order) - 1)],
                -1,
            )
            contested = hasSecond & (secondGaussians == bestGaussians)
            if contested.any():
                runnerVotes[contested] = sortedVotes[
                    secondPositions[contested]
                ]

    keep = bestVotes >= minVote
    bestGaussians, bestGroups = bestGaussians[keep], bestGroups[keep]
    bestVotes = bestVotes[keep]
    runnerVotes = runnerVotes[keep]

    byGroup = np.argsort(bestGroups, kind="stable")
    sortedGroups = bestGroups[byGroup]
    sortedGaussians = bestGaussians[byGroup]
    counts = np.bincount(sortedGroups, minlength=numGroups)

    results = []
    start = 0
    for count in counts:
        results.append(sortedGaussians[start:start + count].astype(np.int32))
        start += int(count)

    if not returnStats:
        return results

    # Per-group evidence over the Gaussians each group actually won.
    safeCounts = np.maximum(counts.astype(np.float64), 1.0)
    meanVotes = np.bincount(
        bestGroups, weights=bestVotes, minlength=numGroups
    ) / safeCounts
    relativeMargins = np.clip(
        (bestVotes - runnerVotes) / np.maximum(bestVotes, 1e-12), 0.0, 1.0
    )
    meanMargins = np.bincount(
        bestGroups, weights=relativeMargins, minlength=numGroups
    ) / safeCounts
    stats = [
        {
            "meanVote": float(meanVotes[groupIdx]) if counts[groupIdx] else 0.0,
            "assignmentMargin": float(meanMargins[groupIdx]) if counts[groupIdx] else 0.0,
        }
        for groupIdx in range(numGroups)
    ]
    return results, stats


def _BuildHierarchy(candidates, minContainment=0.6, minSizeFactor=1.15, points=None):
    """Link candidates into a part/whole forest, in place.

    Each candidate needs ``support`` (union of its member locals' Gaussian
    ids, before the disjoint final assignment) and ``ids`` (its own final
    Gaussians). A candidate's parent is the smallest strictly-larger
    candidate whose support contains most of the child's support
    (directed containment >= ``minContainment``); choosing the smallest
    container makes it the immediate parent, and the strict size increase
    guarantees acyclicity. Sets ``parentIdx``, ``children`` (indices),
    ``depth`` and ``subtreeIds`` (own ids unioned with all descendants',
    smallest-first so children are complete before their parents).

    When Gaussian ``points`` (means, Nx3) are given, a parent must also
    *spatially* contain the child: the child's own-Gaussian centroid must
    lie inside the parent's support bbox (10% margin). Support overlap in
    id space alone produces nonsense nesting (door inside bloodstain,
    bloodstain inside neck) whenever masks leaked across objects; genuine
    parts (fan inside its air conditioner) satisfy both tests.
    """
    count = len(candidates)
    for candidate in candidates:
        candidate["parentIdx"] = None
        candidate["parentContainment"] = None
        candidate["children"] = []
        candidate["depth"] = 0
    if count == 0:
        return candidates

    supports = [np.asarray(candidate["support"], dtype=np.int64) for candidate in candidates]
    sizes = [len(support) for support in supports]

    # Pairwise support overlaps: sparse incidence (candidates x Gaussians).
    overlaps = {}
    try:
        from scipy import sparse

        numGaussians = int(max((int(support.max()) for support in supports if len(support)), default=-1)) + 1
        rows = np.concatenate([
            np.full(len(support), index, dtype=np.int64)
            for index, support in enumerate(supports)
        ])
        cols = np.concatenate(supports) if count else np.zeros(0, dtype=np.int64)
        incidence = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(count, numGaussians),
        )
        overlapMatrix = (incidence @ incidence.T).tocoo()
        for i, j, value in zip(overlapMatrix.row, overlapMatrix.col, overlapMatrix.data):
            if i != j and value > 0:
                overlaps[(int(i), int(j))] = float(value)
    except Exception:
        supportSets = [set(support.tolist()) for support in supports]
        for i in range(count):
            for j in range(count):
                if i == j:
                    continue
                overlap = len(supportSets[i] & supportSets[j])
                if overlap:
                    overlaps[(i, j)] = float(overlap)

    centres = bboxes = None
    if points is not None:
        pts = np.asarray(points)
        centres, bboxes = [], []
        for cand in candidates:
            ownIds = np.asarray(cand["ids"], dtype=np.int64)
            ownPts = pts[ownIds] if len(ownIds) else np.zeros((0, 3))
            centres.append(ownPts.mean(axis=0) if len(ownPts) else np.zeros(3))
            supIds = np.asarray(cand.get("support", ownIds), dtype=np.int64)
            supPts = pts[supIds] if len(supIds) else ownPts
            if len(supPts):
                bboxes.append((supPts.min(axis=0), supPts.max(axis=0)))
            else:
                bboxes.append((np.zeros(3), np.zeros(3)))

    for child in range(count):
        if sizes[child] == 0:
            continue
        bestParent = None
        bestKey = None
        for parent in range(count):
            if parent == child or sizes[parent] <= sizes[child] * minSizeFactor:
                continue
            overlap = overlaps.get((child, parent), 0.0)
            containmentScore = overlap / sizes[child]
            if containmentScore < minContainment:
                continue
            if bboxes is not None:
                lo, hi = bboxes[parent]
                margin = 0.10 * np.maximum(hi - lo, 1e-9)
                centre = centres[child]
                if np.any(centre < lo - margin) or np.any(centre > hi + margin):
                    continue
            key = (sizes[parent], -containmentScore)
            if bestKey is None or key < bestKey:
                bestKey = key
                bestParent = parent
        if bestParent is not None:
            candidates[child]["parentIdx"] = bestParent
            candidates[child]["parentContainment"] = float(
                overlaps.get((child, bestParent), 0.0) / sizes[child]
            )
            candidates[bestParent]["children"].append(child)

    for candidate in candidates:
        depth = 0
        seen = set()
        parentIdx = candidate["parentIdx"]
        while parentIdx is not None and parentIdx not in seen:
            seen.add(parentIdx)
            depth += 1
            parentIdx = candidates[parentIdx]["parentIdx"]
        candidate["depth"] = depth

    # Subtree unions, smallest support first (children before parents).
    for index in np.argsort(sizes):
        candidate = candidates[int(index)]
        merged = [np.asarray(candidate["ids"], dtype=np.int32)]
        for child in candidate["children"]:
            merged.append(np.asarray(candidates[child]["subtreeIds"], dtype=np.int32))
        if len(merged) == 1:
            candidate["subtreeIds"] = merged[0]
        else:
            candidate["subtreeIds"] = np.unique(
                np.concatenate(merged)
            ).astype(np.int32)
    return candidates


# ----------------------------------------------------------------- sidecars

def SidecarPaths(plyPath):
    plyPath = Path(plyPath)
    return (
        plyPath.with_name(f"{plyPath.stem}_semantics.json"),
        plyPath.with_name(f"{plyPath.stem}_semantics.npz"),
    )


def SaveSidecar(records, numGaussians, jsonPath, npzPath, version=None):
    jsonPath, npzPath = Path(jsonPath), Path(npzPath)
    jsonPath.parent.mkdir(parents=True, exist_ok=True)
    metaRecords = []
    arrays = {}
    for record in records:
        meta = {
            key: value for key, value in record.items()
            if key != "gaussianIndices"
        }
        metaRecords.append(meta)
        arrays[f"seg_{record['id']}"] = np.asarray(
            record["gaussianIndices"], dtype=np.int32
        )
    with open(jsonPath, "w", encoding="utf-8") as handle:
        json.dump(
            {"numGaussians": int(numGaussians),
             "version": version or SEMANTICS_VERSION,
             "segments": metaRecords},
            handle, indent=1,
        )
    np.savez(npzPath, **arrays)


def LoadSidecar(path):
    """Load segments for a PLY path or a ``*_semantics.json`` path."""
    path = Path(path)
    if path.suffix == ".json":
        jsonPath = path
        npzPath = path.with_suffix(".npz")
    else:
        jsonPath, npzPath = SidecarPaths(path)
    if not jsonPath.exists() or not npzPath.exists():
        return None
    try:
        with open(jsonPath, encoding="utf-8") as handle:
            payload = json.load(handle)
        arrays = np.load(npzPath)
        records = []
        for meta in payload.get("segments", []):
            record = dict(meta)
            key = f"seg_{record.get('id')}"
            record["gaussianIndices"] = (
                arrays[key].astype(np.int32) if key in arrays
                else np.zeros(0, dtype=np.int32)
            )
            records.append(record)
        return records
    except Exception as error:
        print(f"WARNING: could not load semantics sidecar {jsonPath} ({error})")
        return None


def _SidecarMeta(path, key, default=None):
    path = Path(path)
    jsonPath = path if path.suffix == ".json" else SidecarPaths(path)[0]
    try:
        with open(jsonPath, encoding="utf-8") as handle:
            return json.load(handle).get(key, default)
    except Exception:
        return default


def CachedNumGaussians(path):
    return int(_SidecarMeta(path, "numGaussians", -1))


def CachedVersion(path):
    return _SidecarMeta(path, "version", None)


def TryLoadCachedSegments(splat, buildPath=None, plyPath=None):
    """In-memory segments, else a sidecar matching this splat's size."""
    try:
        numGaussians = GaussianProjector(splat).NumGaussians()
    except Exception:
        numGaussians = -1

    existing = getattr(splat, "semanticSegments", None)
    if existing:
        if numGaussians < 0 or all(
            len(record.get("gaussianIndices", [])) == 0
            or int(np.max(record["gaussianIndices"])) < numGaussians
            for record in existing
        ):
            return existing

    candidates = []
    if plyPath is None:
        plyPath = getattr(splat, "plyPath", None)
    if plyPath is not None:
        candidates.append(Path(plyPath))
    if buildPath is not None:
        candidates.append(Path(buildPath) / "output" / "gsplat.ply")
        for jsonPath in sorted((Path(buildPath) / "output").glob("*_semantics.json")):
            candidates.append(jsonPath)
        for jsonPath in sorted(Path(buildPath).glob("*_semantics.json")):
            candidates.append(jsonPath)

    for candidate in candidates:
        if CachedVersion(candidate) != SEMANTICS_VERSION:
            # Missing (pre-versioning sidecars) or produced by an older
            # labeller: ignore it and let the caller re-segment.
            jsonPath = candidate if Path(candidate).suffix == ".json" \
                else SidecarPaths(candidate)[0]
            if Path(jsonPath).exists():
                print(f"ignoring stale semantics sidecar {jsonPath} "
                      f"(version {CachedVersion(candidate)!r}); re-segmenting")
            continue
        cachedCount = CachedNumGaussians(candidate)
        if cachedCount >= 0 and numGaussians >= 0 and cachedCount != numGaussians:
            continue
        records = LoadSidecar(candidate)
        if records:
            splat.semanticSegments = records
            return records
    return None


def DeriveBuildPath(plyPath):
    """Build directory owning a PLY, or None.

    Walks up from the PLY looking for a directory that has the training
    layout (``images/`` plus ``undistorted/sparse`` or ``sparse/``), which
    covers ``<build>/output/gsplat.ply`` as well as nested exports like
    ``<build>/output/point_cloud/iteration_7000/point_cloud.ply``. A lone
    PLY with no such ancestor cannot be segmented - lifting needs the
    source views the Gaussians were trained from.
    """
    if plyPath is None:
        return None
    plyPath = Path(plyPath)
    for ancestor in [plyPath.parent, *plyPath.parents][:6]:
        if not (ancestor / "images").is_dir():
            continue
        if (ancestor / "undistorted" / "sparse").exists() or (ancestor / "sparse").exists():
            return ancestor
    return None


# ------------------------------------------------------------------ pipeline

def _SmallMaskCrop(mask):
    """(bbox, small bool crop of the mask) compact enough to keep per local."""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return None, None
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    crop = np.asarray(mask[y0:y1, x0:x1], dtype=bool)
    if max(crop.shape) > 128:
        scale = 128 / max(crop.shape)
        newSize = (max(1, round(crop.shape[1] * scale)),
                   max(1, round(crop.shape[0] * scale)))
        cropImage = Image.fromarray(crop.astype(np.uint8) * 255)
        cropImage = cropImage.resize(newSize, Image.Resampling.NEAREST)
        crop = np.asarray(cropImage) > 0
    return (x0, y0, x1, y1), crop


def SegmentScene(splat, buildPath=None, plyPath=None, onStatus=None,
                 maxViews=16, minLocalGaussians=30, minFinalGaussians=100,
                 singleViewMinGaussians=100, minVote=0.25,
                 mergeContainment=0.55, mergeSameViewJaccard=0.7,
                 mergeDinoCosine=0.35, mergeMinSizeRatio=0.35,
                 minSegmentConfidence=0.0, minLabelConfidence=0.0,
                 minConfidence=0.0,
                 withDino=True, withClip=True,
                 samModel="facebook/sam-vit-huge",
                 dinoModel="facebook/dinov2-base",
                 clipModel="openai/clip-vit-large-patch14-336",
                 depthGate=True, renderMaxSide=1024):
    """Segment a built splat; returns (and attaches) the segment records.

    Each record: ``id, label, displayName, score, topLabels, count (subtree
    total), ownCount, gaussianIndices (subtree union, np int32, PLY order),
    centroid, bboxMin, bboxMax, views, numViews, parentId, parentLabel,
    childrenIds, depth, confidence (composite), segmentConfidence,
    labelConfidence, samScore, meanVote, assignmentMargin, clipMargin,
    labelAgreement, parentContainment``. Records form a part/whole forest:
    a child's indices are a subset of its parent's.

    Confidence thresholds (all default 0 = keep everything):
    ``minSegmentConfidence`` prunes by existence evidence before the
    hierarchy is built; ``minLabelConfidence`` / ``minConfidence``
    (composite of segment+label) prune after labelling and repair the
    hierarchy among survivors. See _SegmentConfidence/_LabelConfidence.
    """
    from segmenter import SamSegmenter

    if buildPath is None:
        # Previously built PLY: derive the build from the PLY's location
        # (FromPLY splats have imgPath=None but carry plyPath when loaded
        # through the UI, and callers may pass plyPath explicitly).
        if plyPath is None:
            plyPath = getattr(splat, "plyPath", None)
        if plyPath is not None:
            buildPath = DeriveBuildPath(plyPath)
    if buildPath is None:
        imgPath = getattr(splat, "imgPath", None)
        if imgPath is not None:
            buildPath = Path(imgPath).parent
    if buildPath is None:
        raise RuntimeError(
            "Segmentation needs the build this PLY came from (source images "
            "+ COLMAP cameras for lifting): open a PLY inside a build folder "
            "(e.g. <build>/output/gsplat.ply next to <build>/images and "
            "<build>/undistorted or <build>/sparse), or segment a freshly "
            "built scene. A lone PLY file on its own cannot be segmented."
        )

    AlignSplat2D(splat)
    projector = GaussianProjector(splat)
    numGaussians = projector.NumGaussians()
    if numGaussians == 0:
        raise RuntimeError("splat has no Gaussians")

    allViews = ResolveViews(buildPath)
    views = SubsampleViews(allViews, maxViews)
    _status(onStatus, f"Semantic segmentation: {len(views)} of {len(allViews)} views, {numGaussians} Gaussians")

    segmenter = SamSegmenter(modelId=samModel, device="auto")
    dino = None
    if withDino:
        try:
            from dino import DINOFeatureExtractor
            dino = DINOFeatureExtractor(modelId=dinoModel, device="auto")
        except Exception as error:
            print(f"WARNING: DINO unavailable ({error}); merging on overlap only")
            dino = None

    is2D = getattr(splat, "mode", "3d") == "2d" and getattr(splat, "_splat2d", None) is not None
    depthKind = "ray" if is2D else "z"

    localsList = []
    for viewIdx, view in enumerate(views):
        _status(onStatus, f"Segmenting view {viewIdx + 1}/{len(views)} ({view['name']}) with SAM...")
        try:
            segmented = segmenter.SegmentImage(view["imagePath"])
        except Exception as error:
            print(f"WARNING: SAM failed on {view['name']} ({error}); skipping view")
            continue
        masks = segmented["masks"]
        if len(masks) == 0:
            continue

        features = None
        if dino is not None:
            try:
                features = dino.ExtractFeatures(view["imagePath"], masks)["features"]
            except Exception as error:
                print(f"WARNING: DINO failed on {view['name']} ({error})")
                features = None

        depthMap = None
        if depthGate and hasattr(splat, "Render"):
            try:
                renderCamera = view["camera"].Scaled(renderMaxSide)
                _, info = splat.Render(renderCamera)
                depth = info.get("depth") if isinstance(info, dict) else None
                if depth is not None and torch.is_tensor(depth) and depth.numel():
                    depthMap = depth.detach()
            except Exception as error:
                print(f"WARNING: depth render failed on {view['name']} ({error}); lifting without depth gate")

        # Tighter than the 0.15 default: at alley scale 15% of depth is
        # over a metre of slack, letting Gaussians leak into neighbouring
        # objects' masks and corrupting segment supports (and hence the
        # containment hierarchy built from them).
        # minOpacity: translucent filler/dust Gaussians (opacity < 0.1)
        # otherwise vote into every mask their centre projects onto and
        # can found junk segments on raw count alone.
        lifted = projector.LiftMasksByCentres(
            masks, view["camera"], depthMap=depthMap, depthKind=depthKind,
            depthTolRel=0.08, minOpacity=0.1,
        )
        kept = 0
        for maskIdx, (ids, weights) in enumerate(lifted):
            if len(ids) < minLocalGaussians:
                continue
            bbox, cropMask = _SmallMaskCrop(masks[maskIdx])
            if bbox is None:
                continue
            feature = None
            if features is not None and maskIdx < len(features):
                feature = np.asarray(features[maskIdx], dtype=np.float32)
            localsList.append({
                "viewIdx": viewIdx,
                "viewName": view["name"],
                "imagePath": str(view["imagePath"]),
                "maskIdx": maskIdx,
                "ids": ids.astype(np.int32),
                "weights": weights.astype(np.float32),
                "feat": feature,
                "bbox": bbox,
                "cropMask": cropMask,
                "score": float(segmented["scores"][maskIdx]) if maskIdx < len(segmented["scores"]) else 1.0,
            })
            kept += 1
        _status(onStatus, f"View {viewIdx + 1}/{len(views)}: {len(masks)} SAM masks, {kept} lifted segments")

    # Free the 2D/3D perception models before loading CLIP.
    del segmenter, dino
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not localsList:
        splat.semanticSegments = []
        _status(onStatus, "Semantic segmentation: no segments found")
        return []

    _status(onStatus, f"Merging {len(localsList)} local segments across views...")
    groups = _MergeLocals(
        localsList, numGaussians,
        containment=mergeContainment,
        sameViewJaccard=mergeSameViewJaccard,
        dinoCosine=mergeDinoCosine,
        minSizeRatio=mergeMinSizeRatio,
    )
    finalByGroup, assignmentStats = _FinalAssignment(
        localsList, groups, numGaussians, minVote=minVote, returnStats=True
    )

    candidates = []
    for groupIdx, members in enumerate(groups):
        ids = finalByGroup[groupIdx]
        viewNames = sorted({localsList[m]["viewName"] for m in members})
        if len(ids) < minFinalGaussians:
            continue
        if len(viewNames) < 2 and len(ids) < singleViewMinGaussians:
            continue
        support = np.unique(np.concatenate([
            localsList[m]["ids"] for m in members
        ])) if members else ids
        candidate = {
            "members": members, "ids": ids,
            "views": viewNames, "support": support,
            "samScore": float(np.median([
                localsList[m]["score"] for m in members
            ])) if members else 0.0,
            "meanVote": assignmentStats[groupIdx]["meanVote"],
            "assignmentMargin": assignmentStats[groupIdx]["assignmentMargin"],
        }
        candidate["segmentConfidence"] = _SegmentConfidence(candidate, len(views))
        candidates.append(candidate)

    if minSegmentConfidence > 0:
        kept = [c for c in candidates
                if c["segmentConfidence"] >= minSegmentConfidence]
        if len(kept) != len(candidates):
            _status(onStatus, f"Pruned {len(candidates) - len(kept)} segments below segment confidence {minSegmentConfidence:.2f}")
        candidates = kept

    candidates.sort(key=lambda candidate: len(candidate["ids"]), reverse=True)
    meansNp = projector.Means().detach().cpu().numpy()
    _BuildHierarchy(candidates, minContainment=0.85, points=meansNp)
    numRoots = sum(1 for candidate in candidates if candidate["parentIdx"] is None)
    _status(onStatus, f"{len(candidates)} segments ({numRoots} top-level objects) after merging/filtering; naming them with CLIP...")

    labeller = None
    if withClip and candidates:
        try:
            from labeller import ClipLabeller
            labeller = ClipLabeller(modelId=clipModel, device="auto")
            labeller.Load()
        except Exception as error:
            print(f"WARNING: CLIP labeller unavailable ({error}); segments will be named 'object N'")
            labeller = None

    means = meansNp
    imageCache = {}

    def representativeLocals(candidate):
        """Best member locals (one per view, best final-set overlap first) -
        the same selection the CLIP samples below use, also handed to the
        forensic pass as image-mask observations (see records loop)."""
        finalSet = set(int(value) for value in candidate["ids"].tolist())
        scored = []
        for localIdx in candidate["members"]:
            local = localsList[localIdx]
            overlap = sum(
                1 for value in local["ids"].tolist() if int(value) in finalSet
            )
            scored.append((overlap, local))
        scored.sort(key=lambda pair: pair[0], reverse=True)

        chosen = []
        usedViews = set()
        for _, local in scored:
            if local["viewIdx"] in usedViews:
                continue
            usedViews.add(local["viewIdx"])
            chosen.append(local)
            if len(chosen) >= 6:
                break
        return chosen

    def representativeSamples(candidate):
        samples = []
        for local in representativeLocals(candidate):
            path = local["imagePath"]
            if path not in imageCache:
                with Image.open(path) as opened:
                    imageCache[path] = ImageOps.exif_transpose(opened).convert("RGB").copy()
            image = imageCache[path]
            x0, y0, x1, y1 = local["bbox"]
            crop = image.crop((x0, y0, x1, y1))
            maskImage = Image.fromarray(local["cropMask"].astype(np.uint8) * 255)
            maskImage = maskImage.resize(crop.size, Image.Resampling.NEAREST)
            samples.append((crop, np.asarray(maskImage) > 0))
            if len(samples) >= 6:
                break
        return samples

    # First pass: label every candidate (parents included, regardless of
    # order), so records can reference their parent's label.
    labels = []
    labelCounts = {}
    for candidate in candidates:
        label, score, topLabels, agreement = None, 0.0, [], None
        if labeller is not None:
            try:
                result = labeller.LabelSamples(representativeSamples(candidate))
                label = result["label"]
                score = float(result["score"])
                topLabels = [
                    {"label": word, "score": float(value)}
                    for word, value in result["top"]
                ]
                agreement = result.get("agreement")
                if agreement is not None:
                    agreement = float(agreement)
            except Exception as error:
                print(f"WARNING: CLIP labelling failed for a segment ({error})")

        if not label:
            label = "object"
        labelCounts[label] = labelCounts.get(label, 0) + 1
        displayName = label if labelCounts[label] == 1 else f"{label} {labelCounts[label]}"

        if labeller is not None:
            labelConfidence = _LabelConfidence(score, topLabels, agreement)
            confidence = float(np.sqrt(max(
                candidate["segmentConfidence"] * labelConfidence, 0.0
            )))
        else:
            # No labeller: confidence is purely about the segment existing.
            labelConfidence = candidate["segmentConfidence"]
            confidence = candidate["segmentConfidence"]
        secondScore = topLabels[1]["score"] if len(topLabels) > 1 else 0.0
        candidate["labelConfidence"] = float(labelConfidence)
        candidate["confidence"] = float(confidence)
        candidate["labelAgreement"] = agreement
        candidate["clipMargin"] = float(score - secondScore)
        labels.append((label, score, topLabels, displayName))

    # Drop leaf fragments that are both tiny and label-ambiguous: SAM grid
    # slivers (pipe/cable/edge fragments CLIP names "baseball bat"/"neck"
    # on a coin flip) survive every other filter because they recur across
    # views. Thresholds are deliberately tiny (0.05% of Gaussians) so real
    # small objects - a footprint in a dense splat - are unaffected; the
    # low-margin condition means a confidently-labelled small object also
    # survives regardless. Internal segments are never dropped here (their
    # Gaussians stay reachable via ancestors' subtree unions either way).
    if candidates:
        tinyLimit = max(50.0, 0.0005 * float(numGaussians))
        keepFlags = [
            bool(candidate.get("children"))
            or len(candidate["ids"]) >= tinyLimit
            or candidate.get("clipMargin", 1.0) >= 0.02
            for candidate in candidates
        ]
        if not all(keepFlags):
            candidates, keptIndices = _PruneCandidates(candidates, keepFlags)
            labels = [labels[index] for index in keptIndices]
            _status(onStatus, f"Pruned {len(keepFlags) - len(keptIndices)} tiny low-margin leaf fragments")

    if candidates and (minConfidence > 0 or minLabelConfidence > 0):
        keepFlags = [
            candidate["confidence"] >= minConfidence
            and candidate["labelConfidence"] >= minLabelConfidence
            for candidate in candidates
        ]
        if not all(keepFlags):
            candidates, keptIndices = _PruneCandidates(candidates, keepFlags)
            labels = [labels[index] for index in keptIndices]
            numRoots = sum(1 for c in candidates if c["parentIdx"] is None)
            _status(onStatus, f"Pruned {len(keepFlags) - len(keptIndices)} segments below confidence thresholds (composite {minConfidence:.2f}, label {minLabelConfidence:.2f})")

    records = []
    for segmentId, candidate in enumerate(candidates):
        label, score, topLabels, displayName = labels[segmentId]
        # Candidate indices are segment ids (enumeration order above).
        parentIdx = candidate["parentIdx"]
        subtreeIds = candidate["subtreeIds"]
        points = means[subtreeIds]
        records.append({
            "id": int(segmentId),
            "label": label,
            "displayName": displayName,
            "score": score,
            "topLabels": topLabels,
            "count": int(len(subtreeIds)),
            "ownCount": int(len(candidate["ids"])),
            "gaussianIndices": subtreeIds,
            "centroid": [float(value) for value in points.mean(axis=0)],
            "bboxMin": [float(value) for value in points.min(axis=0)],
            "bboxMax": [float(value) for value in points.max(axis=0)],
            "views": candidate["views"],
            "numViews": int(len(candidate["views"])),
            "parentId": int(parentIdx) if parentIdx is not None else None,
            "parentLabel": labels[parentIdx][0] if parentIdx is not None else None,
            "childrenIds": [int(child) for child in candidate["children"]],
            "depth": int(candidate["depth"]),
            "confidence": float(candidate["confidence"]),
            "segmentConfidence": float(candidate["segmentConfidence"]),
            "labelConfidence": float(candidate["labelConfidence"]),
            "samScore": _Clamp01(candidate.get("samScore", 0.0)),
            "meanVote": float(candidate.get("meanVote", 0.0)),
            "assignmentMargin": float(candidate.get("assignmentMargin", 0.0)),
            "clipMargin": float(candidate.get("clipMargin", 0.0)),
            "labelAgreement": candidate.get("labelAgreement"),
            "parentContainment": (
                float(candidate["parentContainment"])
                if candidate.get("parentContainment") is not None else None
            ),
        })

    if labeller is not None:
        labeller.Unload()
    splat.semanticSegments = records

    # Hand the representative *image* masks to the forensic pass: patterns
    # are then measured from mask pixels in the source photos (triangulated
    # via rendered depth by forensic_analysis), so noisy lifted Gaussians
    # cannot invent or distort a bloodstain/footprint. No extra SAM/CLIP
    # work - these are the very locals/masks this pass already computed.
    # In-memory only; forensic_analysis persists its own compact sidecar
    # for later sessions that reuse cached segments.
    try:
        forensicObservations = []
        for record, candidate in zip(records, candidates):
            for local in representativeLocals(candidate):
                forensicObservations.append({
                    "segmentId": record["id"],
                    "label": record["label"],
                    "topLabels": record.get("topLabels") or [],
                    "score": record.get("score", 0.0),
                    "viewName": local["viewName"],
                    "imagePath": local["imagePath"],
                    "bbox": [int(v) for v in local["bbox"]],
                    "maskCrop": local["cropMask"],
                })
        splat.forensicObservations = forensicObservations
    except Exception as error:
        print(f"WARNING: could not attach forensic image observations ({error})")

    # Persist next to the PLY when we know where it lives.
    sidecarJson = sidecarNpz = None
    if plyPath is not None:
        sidecarJson, sidecarNpz = SidecarPaths(plyPath)
    elif buildPath is not None:
        outputDir = Path(buildPath) / "output"
        plyCandidates = sorted(outputDir.glob("*.ply")) if outputDir.exists() else []
        stem = plyCandidates[0].stem if plyCandidates else "gsplat"
        sidecarJson = outputDir / f"{stem}_semantics.json"
        sidecarNpz = outputDir / f"{stem}_semantics.npz"
    if sidecarJson is not None:
        try:
            SaveSidecar(records, numGaussians, sidecarJson, sidecarNpz)
            _status(onStatus, f"Saved semantics to {sidecarJson.name}")
        except Exception as error:
            print(f"WARNING: could not save semantics sidecar ({error})")

    _status(onStatus, f"Semantic segmentation done: {len(records)} segments ({numRoots} top-level objects)")
    return records
