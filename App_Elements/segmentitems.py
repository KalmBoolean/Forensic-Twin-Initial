
import numpy as np
from PySide6.QtCore import QElapsedTimer, QEvent, QObject, QTimer

from abstractors.projectitem import ProjectItem, ItemType
from semantic_segmentation import SetHighlightRed, SegmentPoints


def _CameraBasis(camera):
    """(right, down, forward) for the camera's current yaw/pitch/roll."""
    basis = getattr(camera, "_rolled_basis", None) or getattr(camera, "_basis", None)
    if callable(basis):
        try:
            return basis()
        except Exception:
            pass
    yaw = np.radians(float(getattr(camera, "yaw", 0.0)))
    pitch = np.radians(float(getattr(camera, "pitch", 0.0)))
    forward = np.array([
        -np.sin(yaw) * np.cos(pitch), -np.sin(pitch), -np.cos(yaw) * np.cos(pitch)
    ])
    right = np.array([-np.cos(yaw), 0.0, np.sin(yaw)])
    down = np.cross(forward, right)
    return right, down, forward


def _FlyTarget(camera, points):
    """Where the camera should end up to frame ``points``.

    The destination is on the same side of the object as the camera
    already is (direction centroid->camera), at a distance that fits the
    object's extent across the view - capped so the destination stays
    between the current camera position and the object. That keeps the
    flight inside the scene instead of snapping to some fixed offset
    (e.g. +Z from the centroid) that can land outside/behind geometry.
    Returns ``(position, yaw, pitch, roll)`` or None.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return None

    centroid = pts.mean(axis=0)
    camPos = np.asarray(camera.position, dtype=np.float64).reshape(3)
    toCam = camPos - centroid
    currentDist = float(np.linalg.norm(toCam))
    direction = toCam / currentDist if currentDist > 1e-9 else np.array([0.0, 0.0, 1.0])

    right, down, forward = [
        np.asarray(vector, dtype=np.float64).reshape(3)
        for vector in _CameraBasis(camera)
    ]
    rel = pts - centroid
    extRight = float(np.ptp(rel @ right))
    extDown = float(np.ptp(rel @ down))
    extFwd = float(np.ptp(rel @ forward))
    bboxDiag = float(np.linalg.norm(np.ptp(pts, axis=0)))

    fovV = np.radians(float(getattr(camera, "fovDegrees", 60.0)))
    aspect = float(getattr(camera, "width", 4)) / max(1.0, float(getattr(camera, "height", 3)))
    tanV = float(np.tan(max(fovV, 1e-3) / 2.0))
    tanH = max(tanV * aspect, 1e-6)
    fit = max(extRight / (2.0 * tanH), extDown / (2.0 * tanV)) * 1.12 + extFwd / 2.0
    dist = max(fit, extFwd / 2.0 + 0.08 * bboxDiag + 0.02)

    # Stay between the current camera and the object (inside the scene),
    # unless that would put the camera inside the object's own extent.
    cap = 0.85 * currentDist
    if dist > cap and cap > 0.75 * extFwd:
        dist = cap
    dist = max(dist, extFwd / 2.0 + 1e-3)
    if dist < 1e-3:
        dist = max(0.05, 0.1 * bboxDiag)

    targetPos = centroid + direction * dist
    desiredForward = -direction
    pitch = float(np.degrees(np.arcsin(np.clip(-desiredForward[1], -1.0, 1.0))))
    pitch = max(-89.0, min(89.0, pitch))
    yaw = float(np.degrees(np.arctan2(-desiredForward[0], -desiredForward[2])))
    roll = float(getattr(camera, "roll", 0.0))
    return targetPos, yaw, pitch, roll


class _FlyTo(QObject):
    """Smoothly lerps a viewport's camera to a target over ~0.85s.

    Lives entirely in this file (QTimer + an event filter on the widget)
    so neither viewport.py nor camera.py needs any animation hooks.
    Any mouse/wheel/key input on the viewport cancels the flight and is
    then delivered to the viewport's own handlers as usual.
    """

    def __init__(self, widget, target, durationMs=850):
        super().__init__(widget)
        self.widget = widget
        self.camera = widget.camera
        self.durationMs = max(1, int(durationMs))

        targetPos, targetYaw, targetPitch, targetRoll = target
        self.startPos = np.asarray(self.camera.position, dtype=np.float64).copy()
        self.targetPos = np.asarray(targetPos, dtype=np.float64).reshape(3)
        self.startYaw = float(getattr(self.camera, "yaw", 0.0))
        self.startPitch = float(getattr(self.camera, "pitch", 0.0))
        self.startRoll = float(getattr(self.camera, "roll", 0.0))
        self.yawDelta = ((float(targetYaw) - self.startYaw + 180.0) % 360.0) - 180.0
        self.pitchDelta = float(targetPitch) - self.startPitch
        self.rollDelta = float(targetRoll) - self.startRoll

        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)
        self._elapsed = QElapsedTimer()

    def start(self):
        previous = getattr(self.widget, "_segmentFlyTo", None)
        if previous is not None and previous is not self:
            previous.cancel()
        self.widget._segmentFlyTo = self
        self.widget.installEventFilter(self)
        self._elapsed.start()
        self._timer.start()
        self._tick()

    def cancel(self):
        self._finish()

    def _finish(self):
        self._timer.stop()
        try:
            self.widget.removeEventFilter(self)
        except Exception:
            pass
        if getattr(self.widget, "_segmentFlyTo", None) is self:
            try:
                self.widget._segmentFlyTo = None
            except Exception:
                pass
        self.deleteLater()

    def eventFilter(self, obj, event):
        if event.type() in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.Wheel,
            QEvent.Type.KeyPress,
        ):
            self.cancel()
        return super().eventFilter(obj, event)

    def _tick(self):
        frac = min(1.0, self._elapsed.elapsed() / self.durationMs)
        eased = frac * frac * (3.0 - 2.0 * frac)  # smoothstep
        self.camera.position = (
            self.startPos + (self.targetPos - self.startPos) * eased
        ).astype(np.float32)
        self.camera.yaw = self.startYaw + self.yawDelta * eased
        self.camera.pitch = self.startPitch + self.pitchDelta * eased
        self.camera.roll = self.startRoll + self.rollDelta * eased
        # Prefer the viewport's coalesced scheduling when it has one
        # (requestRender), falling back to a synchronous renderScene().
        requestRender = getattr(self.widget, "requestRender", None)
        if callable(requestRender):
            requestRender()
        elif hasattr(self.widget, "renderScene"):
            self.widget.renderScene()
        if frac >= 1.0:
            self._finish()


class SegmentItem(ProjectItem):
    """A named scene object in the search tree (right panel).

    Selecting it shows the splat, smoothly flies the viewport camera to
    the object's Gaussians and paints them red (see semantic_segmentation.
    SetHighlightRed - the colours are swapped in place, restored when
    another object is picked or the highlight is cleared).
    """

    def __init__(self, record, splat, parent=None):
        name = (
            record.get("displayName")
            or record.get("label")
            or f"object {record.get('id', '?')}"
        )
        super().__init__(name, ItemType.scene, parent=parent)

        self.record = record
        self.splat = splat
        self.segmentId = record.get("id")

        hint = f"{name} - {record.get('count', '?')} Gaussians"
        ownCount = record.get("ownCount")
        if ownCount is not None and ownCount != record.get("count"):
            hint += f" ({ownCount} own)"
        if record.get("parentLabel"):
            hint = f"part of {record['parentLabel']} - " + hint
        if record.get("numViews"):
            hint += f" - seen in {record['numViews']} views"
        if record.get("score"):
            hint += f" - CLIP {record['score']:.2f}"
        confidence = record.get("confidence")
        if confidence is not None:
            hint += f" - confidence {confidence:.0%}"
            segmentConfidence = record.get("segmentConfidence")
            labelConfidence = record.get("labelConfidence")
            if segmentConfidence is not None and labelConfidence is not None:
                hint += f" (segment {segmentConfidence:.0%}, label {labelConfidence:.0%})"
        self.setToolTip(0, hint)

    def select(self, viewport=None):
        if viewport is None or self.splat is None:
            return

        indices = self.record.get("gaussianIndices")
        if indices is None or len(np.asarray(indices)) == 0:
            return

        viewportWidget = None
        try:
            viewportWidget = viewport.show_splat(self.splat, "Gaussian Splat")
        except TypeError:
            viewport.show_splat(self.splat, "Gaussian Splat")
        if viewportWidget is None:
            tabs = getattr(viewport, "tabs", None)
            if tabs is not None:
                viewportWidget = tabs.currentWidget()

        SetHighlightRed(self.splat, indices)

        if viewportWidget is not None and hasattr(viewportWidget, "camera"):
            points = SegmentPoints(self.splat, indices)
            target = _FlyTarget(viewportWidget.camera, points) if len(points) else None
            if target is not None:
                if hasattr(viewportWidget, "setFocus"):
                    viewportWidget.setFocus()
                if isinstance(viewportWidget, QObject):
                    _FlyTo(viewportWidget, target).start()
                else:
                    # Non-Qt stand-in (tests/fakes): apply instantly.
                    camera = viewportWidget.camera
                    pos, yaw, pitch, roll = target
                    camera.position = np.asarray(pos, dtype=np.float32)
                    camera.yaw, camera.pitch, camera.roll = yaw, pitch, roll
                    if hasattr(viewportWidget, "renderScene"):
                        viewportWidget.renderScene()
                return

        if viewportWidget is not None:
            if hasattr(viewportWidget, "setFocus"):
                viewportWidget.setFocus()
            if hasattr(viewportWidget, "renderScene"):
                viewportWidget.renderScene()
