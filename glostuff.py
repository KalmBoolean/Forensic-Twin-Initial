"""
glostuff.py - SfM + point seeding stage for gaussplat.py

Python port of the Splat.js (arrival-space/splat.js) pipeline, built on pycolmap:

    Splat.js stage                              here
    ------------------------------------------  ---------------------------------
    scale-space SIFT, 8000 feats, upsampled     ExtractFeatures()  (first_octave=-1)
      first octave, EXIF focal prior
    brute-force matching                        MatchFeatures()    (exhaustive)
    incremental SfM + BA, shared focal +        MapScene()         (global or incremental)
      radial distortion, fixed principal pt
    seed(recon.points) -> initial Gaussians     SeedPoints()       (clean / fill points3D)
    gs/init.js + trainer.js (training)          splatjs.py         (via gaussplat.Train)

Output layout (what gaussplat.GaussianSplat.Initialize expects):

    <outputDir>/database.db
    <outputDir>/sparse/0/{cameras,images,points3D}.bin   <- largest model, always id 0
    <imageDir> must be <outputDir>/images   (gaussplat uses imgPath.parent as the scene)

Tuned for an 8 GB laptop GPU (RTX 5070 Laptop): moderate SIFT size, block-limited
matching, auto-switch to sequential matching on big sets, undistorted images capped
at trainMaxDim (this is the main lever on training VRAM), and a cap on seed points.

splatjs.SeedGaussians() turns undistorted/sparse/0/points3D.bin into the initial
Gaussians (2-24 jittered clones per point, Splat.js session.seed()), so "seeding"
here means producing a sufficient points3D. Splat.js keeps every track seen by
>= 2 cameras and does no spatial outlier removal: the trainer relocates splats
that land in empty space, so culling points here only removes coverage.
"""

import math
import re
import shutil
from pathlib import Path

import numpy as np
import pycolmap

try:
    from scipy.spatial import cKDTree
except ImportError:  # outlier removal is skipped without scipy
    cKDTree = None


# --------------------------------------------------------------------------- helpers

def _set(obj, name, value):
    """setattr only if this pycolmap version has the option."""
    if hasattr(obj, name):
        setattr(obj, name, value)
        return True
    return False


def _trackLen(point):
    try:
        return point.track.length()
    except Exception:
        return len(point.track.elements)


def _loadModels(sparseDir):
    models = []
    for d in sorted(Path(sparseDir).iterdir()):
        if not d.is_dir():
            continue
        if not (any(d.glob("*.bin")) or any(d.glob("*.txt"))):
            continue
        try:
            models.append(pycolmap.Reconstruction(str(d)))
        except Exception as e:
            print(f"Could not read model {d}: {e}")
    return models


# --------------------------------------------------------------------------- 1. features

def ExtractFeatures(databasePath, imageDir, maxFeatures=8192, maxImageSize=2400):
    """SIFT on the upsampled first octave (COLMAP first_octave=-1, as Splat.js).
    Focal length is taken from EXIF when present (COLMAP's default behaviour),
    so phone / DSLR photos skip the focal search, same as Splat.js."""

    if hasattr(pycolmap, "FeatureExtractionOptions"):
        # newer pycolmap
        opts = pycolmap.FeatureExtractionOptions()
        _set(opts, "max_image_size", maxImageSize)
        _set(opts.sift, "max_num_features", maxFeatures)
        _set(opts.sift, "first_octave", -1)

        pycolmap.extract_features(
            database_path=str(databasePath),
            image_path=str(imageDir),
            camera_mode=pycolmap.CameraMode.PER_FOLDER,
            extraction_options=opts,
        )
    else:
        # older pycolmap
        sift = pycolmap.SiftExtractionOptions()
        _set(sift, "max_num_features", maxFeatures)
        _set(sift, "max_image_size", maxImageSize)
        _set(sift, "first_octave", -1)

        pycolmap.extract_features(
            database_path=str(databasePath),
            image_path=str(imageDir),
            camera_mode=pycolmap.CameraMode.PER_FOLDER,
            sift_options=sift,
        )


# --------------------------------------------------------------------------- 2. matching

def MatchFeatures(databasePath, numImages=0, matchMode="auto", exhaustiveLimit=400, overlap=15):
    """Exhaustive matching is O(n^2): fine up to ~400 images on a laptop GPU, slow and hot
    beyond that. matchMode: "auto" | "exhaustive" | "sequential".
    Sequential assumes images are ordered (video frames / walk-around captures).
    overlap is the sequential pairing window (lower = far fewer pair matches
    on dense frame sets, which otherwise explode track establishment)."""

    if matchMode == "auto":
        matchMode = "exhaustive" if numImages <= exhaustiveLimit else "sequential"
        print(f"Matching mode: {matchMode} ({numImages} images)")

    db = str(databasePath)

    if matchMode == "sequential":
        # newer pycolmap: pairing_options=SequentialPairingOptions; older: matching_options=SequentialMatchingOptions
        for cls, kw in (("SequentialPairingOptions", "pairing_options"),
                        ("SequentialMatchingOptions", "matching_options")):
            if hasattr(pycolmap, cls):
                opts = getattr(pycolmap, cls)()
                _set(opts, "overlap", overlap)
                _set(opts, "loop_detection", False)  # needs a vocab tree file
                try:
                    pycolmap.match_sequential(database_path=db, **{kw: opts})
                    return
                except TypeError:
                    pass
        pycolmap.match_sequential(database_path=db)
        return

    # smaller blocks keep GPU memory use low (default 50)
    for cls, kw in (("ExhaustivePairingOptions", "pairing_options"),
                    ("ExhaustiveMatchingOptions", "matching_options")):
        if hasattr(pycolmap, cls):
            opts = getattr(pycolmap, cls)()
            _set(opts, "block_size", 30)
            try:
                pycolmap.match_exhaustive(database_path=db, **{kw: opts})
                return
            except TypeError:
                pass
    pycolmap.match_exhaustive(database_path=db)


# --------------------------------------------------------------------------- 3. mapping

def _incremental(databasePath, imageDir, sparseDir):
    opts = pycolmap.IncrementalPipelineOptions()
    _set(opts, "min_num_matches", 15)
    # Splat.js bundle adjustment: shared focal + radial distortion, principal point fixed
    _set(opts, "ba_refine_focal_length", True)
    _set(opts, "ba_refine_extra_params", True)
    _set(opts, "ba_refine_principal_point", False)

    return pycolmap.incremental_mapping(
        database_path=str(databasePath),
        image_path=str(imageDir),
        output_path=str(sparseDir),
        options=opts,
    )


def _global(databasePath, imageDir, sparseDir, baNumIterations=None, keepMaxTracks=None):
    if baNumIterations is None and keepMaxTracks is None:
        return pycolmap.global_mapping(
            database_path=str(databasePath),
            image_path=str(imageDir),
            output_path=str(sparseDir),
        )
    try:
        opts = pycolmap.GlobalPipelineOptions()
        if baNumIterations is not None:
            _set(opts.mapper, "ba_num_iterations", baNumIterations)
        if keepMaxTracks is not None:
            _set(opts.mapper, "keep_max_num_tracks", keepMaxTracks)
        return pycolmap.global_mapping(
            database_path=str(databasePath),
            image_path=str(imageDir),
            output_path=str(sparseDir),
            options=opts,
        )
    except TypeError:
        return pycolmap.global_mapping(
            database_path=str(databasePath),
            image_path=str(imageDir),
            output_path=str(sparseDir),
        )


def MapScene(databasePath, imageDir, sparseDir, mapper="global", baNumIterations=None, keepMaxTracks=None):
    """Run SfM, return list of reconstructions (largest first).
    mapper="global"      -> glomap-style global mapping (your previous behaviour)
    mapper="incremental" -> COLMAP incremental SfM with interim BA (Splat.js style)
    If global mapping fails or registers nothing, incremental is used as fallback."""

    returned = None
    if mapper == "global":
        try:
            returned = _global(databasePath, imageDir, sparseDir, baNumIterations, keepMaxTracks)
        except Exception as e:
            print(f"Global mapping failed ({e}); falling back to incremental")

    models = _loadModels(sparseDir)
    if not models and returned:
        models = list(returned.values()) if hasattr(returned, "values") else list(returned)

    if not models:
        if mapper == "global":
            print("Global mapping gave no model; trying incremental mapping")
        returned = _incremental(databasePath, imageDir, sparseDir)
        models = _loadModels(sparseDir)
        if not models and returned:
            models = list(returned.values()) if hasattr(returned, "values") else list(returned)

    if not models:
        raise RuntimeError("SfM produced no reconstruction (too few matches / overlap?)")

    models.sort(key=lambda r: r.num_reg_images(), reverse=True)
    return models


# --------------------------------------------------------------------------- 4. seeding

def _removeOutliers(rec, neighbors=8, stdRatio=3.0):
    if not neighbors or neighbors <= 0 or stdRatio is None:
        return 0  # off (Splat.js default)
    if cKDTree is None:
        print("scipy not installed - skipping spatial outlier removal")
        return 0

    ids = list(rec.points3D.keys())
    if len(ids) <= neighbors + 1:
        return 0

    xyz = np.array([rec.points3D[i].xyz for i in ids], dtype=np.float64)
    dist, _ = cKDTree(xyz).query(xyz, k=neighbors + 1)
    meanDist = dist[:, 1:].mean(axis=1)
    limit = meanDist.mean() + stdRatio * meanDist.std()

    bad = [ids[i] for i in np.nonzero(meanDist > limit)[0]]
    for pid in bad:
        rec.delete_point3D(pid)
    return len(bad)


def _lookAt(rec):
    """Splat.js io/cameras.js lookAt(): the point closest to every camera's
    optical axis, and the median camera distance to it."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    centers = []
    for im in rec.images.values():
        cfw = getattr(im, "cam_from_world", None)
        if cfw is not None:
            if callable(cfw):
                cfw = cfw()
            M = np.asarray(cfw.matrix())
            R, t = M[:, :3], M[:, 3]
        else:
            R, t = np.asarray(im.rotation_matrix()), np.asarray(im.tvec)
        C = -R.T @ t
        d = R[2]                     # viewing direction = third row of R
        m = np.eye(3) - np.outer(d, d)
        A += m
        b += m @ C
        centers.append(C)
    centers = np.array(centers)
    if abs(np.linalg.det(A)) < 1e-9 * len(centers) ** 3:
        return None, None, centers
    p = np.linalg.solve(A, b)
    dist = float(np.median(np.linalg.norm(centers - p, axis=1)))
    return p, dist, centers


def _fillRandom(rec, count, seed=0):
    """Splat.js randomSeedPoints(): with no usable SfM points, fill a ball around
    the point the cameras look at (radius = median distance x tan(min half-FOV)),
    grey colour. Falls back to the camera-centre bbox when the cameras are parallel."""
    rng = np.random.default_rng(seed)

    p, dist, centers = _lookAt(rec)
    if p is not None:
        halfFov = min(
            math.atan(cam.width / 2 / np.asarray(cam.calibration_matrix())[0, 0])
            for cam in rec.cameras.values()
        )
        r = dist * math.tan(halfFov)
        v = rng.uniform(-1, 1, size=(count * 2, 3))
        v = v[(v * v).sum(1) <= 1][:count]
        xyz = p + v * r
    else:
        lo, hi = centers.min(axis=0), centers.max(axis=0)
        pad = max(float(np.linalg.norm(hi - lo)) * 0.5, 1.0)
        xyz = rng.uniform(lo - pad, hi + pad, size=(count, 3))

    gray = np.full(3, 128, dtype=np.uint8)
    for x in xyz:
        rec.add_point3D(x, pycolmap.Track(), gray)
    return len(xyz)


def SeedPoints(
    rec,
    maxReprojError=4.0,
    minTriAngle=1.5,
    minTrackLength=2,
    outlierNeighbors=0,
    outlierStd=3.0,
    minPoints=1000,
    randomFill=50_000,
    maxPoints=200_000,
):
    """Turn the SfM sparse cloud into the seed point set (in place), Splat.js style:
    tracks with >= 2 views (minTrackLength=2), no spatial outlier culling
    (outlierNeighbors=0; set 8 to restore it), 50k random points when the cloud
    is near-empty. maxPoints 200k: splatjs clones each point >= 2x and initGaussians
    stops at 600k, so more points than that are never used."""
    before = len(rec.points3D)

    # reprojection error + triangulation angle
    try:
        rec.filter_all_points3D(maxReprojError, minTriAngle)
    except Exception as e:
        print(f"filter_all_points3D unavailable ({e}); filtering manually")
        for pid in [k for k, p in rec.points3D.items() if p.error > maxReprojError]:
            rec.delete_point3D(pid)

    # weak tracks
    for pid in [k for k, p in rec.points3D.items() if _trackLen(p) < minTrackLength]:
        rec.delete_point3D(pid)

    # floaters far from everything else
    removed = _removeOutliers(rec, outlierNeighbors, outlierStd)

    kept = len(rec.points3D)
    print(f"Seed points: {before} -> {kept} (spatial outliers removed: {removed})")

    # splatjs seeds >= 3 Gaussians per point, capped at 600k
    if kept > maxPoints:
        ids = np.array(list(rec.points3D.keys()))
        drop = np.random.default_rng(0).choice(ids, kept - maxPoints, replace=False)
        for pid in drop:
            rec.delete_point3D(int(pid))
        print(f"Capped seed points {kept} -> {maxPoints}")
        kept = maxPoints

    if kept < minPoints and randomFill > 0:
        try:
            _fillRandom(rec, randomFill)
            print(f"Only {kept} usable points; added {randomFill} random seed points")
        except Exception as e:
            print(f"Random fill failed: {e}")

    return rec


# --------------------------------------------------------------------------- 5. undistort

def UndistortForTraining(outputDir, imageDir, trainMaxDim=1600):
    """Pre-build <outputDir>/undistorted at reduced resolution. gaussplat.Initialize()
    skips undistortion when this folder exists, so this caps training resolution
    (and VRAM) without touching gaussplat.py. 1600 px fits 8 GB comfortably;
    use 1200 if you still run out of memory, 2000 if you have headroom."""

    outputDir = Path(outputDir)
    undistorted = outputDir / "undistorted"
    sparse0 = outputDir / "sparse" / "0"

    try:
        opts = pycolmap.UndistortCameraOptions()
        _set(opts, "max_image_size", int(trainMaxDim))
        pycolmap.undistort_images(
            output_path=str(undistorted),
            input_path=str(sparse0),
            image_path=str(imageDir),
            output_type="COLMAP",
            undistort_options=opts,
        )
    except Exception as e:
        print(f"Pre-undistort failed ({e}); gaussplat will undistort at full resolution")
        if undistorted.exists():
            shutil.rmtree(undistorted)
        return None

    # same layout gaussplat.Initialize() produces: undistorted/sparse/0/*.bin
    sparseDir = undistorted / "sparse"
    modelDir = sparseDir / "0"
    modelDir.mkdir(parents=True, exist_ok=True)
    for f in sparseDir.glob("*.bin"):
        f.rename(modelDir / f.name)

    print(f"Undistorted images capped at {trainMaxDim}px -> {undistorted}")
    return undistorted


# --------------------------------------------------------------------------- entry point

def GlobalMap(
    outputDir,
    imageDir,
    mapper="global",
    maxFeatures=8192,
    maxImageSize=2400,
    seedPoints=True,
    matchMode="auto",
    trainMaxDim=1600,
):
    """Drop-in replacement for the old GlobalMap(outputDir, imageDir).
    Writes the best model to <outputDir>/sparse/0 and returns that path."""

    outputDir = Path(outputDir)
    imageDir = Path(imageDir)

    databasePath = outputDir / "database.db"
    sparseDir = outputDir / "sparse"
    outputDir.mkdir(parents=True, exist_ok=True)

    if imageDir.parent.resolve() != outputDir.resolve():
        print(
            f"WARNING: gaussplat.py looks for <imageDir.parent>/sparse/0, but imageDir.parent "
            f"is {imageDir.parent} and outputDir is {outputDir}. Make them the same."
        )

    # stale artefacts from an earlier run corrupt results
    if databasePath.exists():
        databasePath.unlink()
    if sparseDir.exists():
        shutil.rmtree(sparseDir)
    sparseDir.mkdir(parents=True, exist_ok=True)
    # gaussplat.Initialize() skips undistortion if this exists -> would use old poses
    stale = outputDir / "undistorted"
    if stale.exists():
        shutil.rmtree(stale)

    if not getattr(pycolmap, "has_cuda", False):
        print(
            "WARNING: this pycolmap build has no CUDA - SIFT/matching run on CPU and will be slow. "
            "Install pycolmap-cuda12 (RTX 50-series needs a CUDA 12.8+ build)."
        )

    imageExts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    numImages = 0
    numVideoFrames = 0
    for f in imageDir.rglob("*"):
        if f.suffix.lower() not in imageExts:
            continue
        numImages += 1
        if re.fullmatch(r"frame_\d+\.[^.]+", f.name.lower()):
            numVideoFrames += 1

    # Dense ordered sets (video frames, or simply lots of images above the
    # exhaustive matching limit) explode global track establishment / BA:
    # near-duplicate frames match thousands of features per pair and chain
    # into tracks hundreds of views long. Use settings sized for that case;
    # ordinary photo sets (<=400, not frame_*) keep the defaults untouched.
    isVideoFrames = numImages > 0 and numVideoFrames * 5 >= numImages * 4
    dense = numImages > 400 or isVideoFrames

    effectiveMaxFeatures = min(maxFeatures, 4096) if dense else maxFeatures
    if dense:
        print(
            f"Dense image set ({numImages} images"
            f"{', video frames' if isVideoFrames else ''}): sequential matching "
            f"overlap=3, max features {effectiveMaxFeatures}, "
            f"global BA iterations=1, max tracks=60000",
            flush=True,
        )

    ExtractFeatures(databasePath, imageDir, effectiveMaxFeatures, maxImageSize)
    MatchFeatures(
        databasePath, numImages,
        "sequential" if dense and matchMode == "auto" else matchMode,
        overlap=3 if dense else 15,
    )
    models = MapScene(
        databasePath, imageDir, sparseDir, mapper,
        baNumIterations=1 if dense else None,
        keepMaxTracks=60000 if dense else None,
    )

    if seedPoints:
        for rec in models:
            SeedPoints(rec)

    # rewrite so the largest model is always sparse/0 (what gaussplat reads)
    shutil.rmtree(sparseDir)
    sparseDir.mkdir(parents=True, exist_ok=True)
    for i, rec in enumerate(models):
        modelDir = sparseDir / str(i)
        modelDir.mkdir(parents=True, exist_ok=True)
        rec.write(str(modelDir))
        print(
            f"Model {i}: {rec.num_reg_images()} images, "
            f"{len(rec.points3D)} points -> {modelDir}"
        )

    if trainMaxDim:
        UndistortForTraining(outputDir, imageDir, trainMaxDim)

    print("Done Glomapping")
    return sparseDir / "0"