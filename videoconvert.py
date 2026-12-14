"""Video-to-images conversion for SceneBuilder builds.

A selected video is turned into a folder of still frames (``.jpg``) that the
existing image-folder build pipeline consumes unchanged:

* videos with at most ``TARGET_VIDEO_FRAMES`` frames keep every frame
  (dense, overlapping viewpoints);
* longer videos are sampled with evenly spaced *intermittent* frames spread
  across the whole video (first frame through last frame), capped at
  ``TARGET_VIDEO_FRAMES`` (within the ``MAX_VIDEO_FRAMES`` ceiling), so no
  part of the video is lost. The target is far below the ceiling because
  hundreds of near-identical frames make SfM track establishment / bundle
  adjustment explode (dense matches chained across every frame); a few
  hundred well-spread frames give the same coverage without the hang.

Frames are written as ``frame_<source frame index>.jpg`` so gaps left by
intermittent sampling stay visible in the output names. Extraction decodes
sequentially rather than seeking, which is reliable across codecs/containers.
"""

import math
from pathlib import Path

MAX_VIDEO_FRAMES = 2000
TARGET_VIDEO_FRAMES = 390

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm",
    ".m4v", ".wmv", ".mpg", ".mpeg", ".3gp",
}

VIDEO_FILE_FILTER = (
    "Video Files (*.mp4 *.mov *.avi *.mkv *.webm *.m4v *.wmv *.mpg *.mpeg *.3gp)"
    ";;All Files (*)"
)


def is_video_file(path):
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def plan_frame_indices(total_frames, max_frames=MAX_VIDEO_FRAMES):
    """Source frame indices to extract from a video of ``total_frames`` frames.

    At or under the cap every frame is taken. Above the cap, ``max_frames``
    indices are spread evenly from the first to the last frame (integer
    arithmetic, so the result is always unique, sorted, and within range).
    """
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    if total_frames <= 0:
        return []
    if total_frames <= max_frames:
        return list(range(total_frames))
    if max_frames == 1:
        return [0]

    last = total_frames - 1
    denom = max_frames - 1
    return [(i * last) // denom for i in range(max_frames)]


def _open_capture(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")
    return cap


def _count_frames(cap):
    total = 0
    while True:
        ok, _frame = cap.read()
        if not ok:
            break
        total += 1
    return total


def _reported_frame_count(cap):
    import cv2

    raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if raw and math.isfinite(raw) and raw > 0:
        return int(raw)
    return 0


def _extract_planned(cap, output_dir, planned, jpeg_quality, on_progress):
    """Decode ``cap`` once, writing the planned source indices as jpgs.

    Returns ``(written_paths, decoded_frame_count)``.
    """
    import cv2

    total = planned[-1] + 1 if planned else 0
    width = max(6, len(str(total - 1))) if total else 6
    wanted = set(planned)

    written = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if index in wanted:
            out_path = output_dir / f"frame_{index:0{width}d}.jpg"
            if not cv2.imwrite(
                str(out_path), frame,
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
            ):
                raise RuntimeError(f"Failed to write frame {index} to {out_path}")
            written.append(out_path)
            if on_progress is not None:
                on_progress(len(written), len(planned))

        index += 1

    return written, index


def extract_frames(video_path, output_dir, max_frames=TARGET_VIDEO_FRAMES,
                   on_progress=None, jpeg_quality=95):
    """Extract frames from ``video_path`` into ``output_dir`` as ``.jpg`` files.

    At most ``max_frames`` frames are written (see :func:`plan_frame_indices`).
    ``on_progress(done, total)``, if given, is called after each written frame.
    Returns the list of written file paths, in source-frame order.
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = _open_capture(video_path)
    try:
        total = _reported_frame_count(cap)
        if total <= 0:
            # Container reported no usable frame count; count by decoding
            # once, then reopen so extraction restarts at the first frame.
            total = _count_frames(cap)
            cap.release()
            cap = _open_capture(video_path)

        if total <= 0:
            raise ValueError(f"Video contains no readable frames: {video_path}")

        planned = plan_frame_indices(total, max_frames)
        written, decoded = _extract_planned(
            cap, output_dir, planned, jpeg_quality, on_progress
        )

        if decoded != total and decoded > 0:
            # The container's frame count lied (common with VFR files):
            # the pass above sampled against the wrong total, so clear it
            # and redo once against the count actually decoded.
            for path in written:
                path.unlink(missing_ok=True)
            cap.release()
            cap = _open_capture(video_path)
            planned = plan_frame_indices(decoded, max_frames)
            written, _decoded = _extract_planned(
                cap, output_dir, planned, jpeg_quality, on_progress
            )
    finally:
        cap.release()

    if not written:
        raise ValueError(f"No frames could be extracted from video: {video_path}")

    return written
