import time

import numpy as np
import torch
from PySide6.QtWidgets import QLabel, QSizePolicy
from PySide6.QtCore import Qt, QSize, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from camera import Camera


class Viewport(QLabel):
    """Gaussian viewport with coalesced, dynamically-scaled rendering.

    Pipeline of the old version, per mouse-move event: full-size CUDA
    render -> ``.cpu().numpy()`` -> ``clip(image*255).astype(uint8)`` -> 
    QImage ``.copy()`` -> QPixmap -> smooth-rescale to almost the same
    size. Two costs dominated the rasteriser itself (6-12 ms on the test
    scene): the numpy conversion (~8 ms, several full-frame allocations)
    and unbounded event flooding - every queued mouse-move triggered its
    own blocking render, so input lag grew without limit while dragging.

    Now:
      * ``requestRender()`` coalesces without adding latency: if the
        last frame finished at least FRAME_INTERVAL_MS ago it renders
        *now* (the first move of a drag never waits for a timer);
        bursts inside the interval are scheduled for the deadline and
        rendered once with the latest camera state. ``renderScene()``
        stays synchronous for one-off callers (setSplat, picking...).
      * While interacting (mouse captured, or movement keys held)
        frames render at the fixed INTERACTION_RENDER_SCALE and are
        upscaled with FastTransformation; otherwise full-res. Long
        edges are capped so huge windows cannot force huge renders.
      * Keyboard movement does NOT rely on OS auto-repeat key events
        (one press, a long repeat delay, then steps at the repeat
        rate - exactly the jerk-wait-jerk feel). Held movement keys
        are tracked in ``_heldKeys`` and polled by a 16 ms timer;
        each tick moves the camera by ``moveSpeed * rate * dt``,
        diagonals normalised. Auto-repeat events are ignored.
      * Conversion happens on the GPU (``*255 -> uint8`` in torch, one
        device->host copy) inside ``torch.no_grad()``, the QImage wraps
        that buffer without ``.copy()`` (QPixmap.fromImage copies), and
        no rescale happens when the frame already matches the widget.

    Clicking (press+release with < CLICK_DRAG_THRESHOLD_PX of travel)
    emits ``pointPicked(x, y)`` in widget pixels and does not rotate -
    ViewportArea turns it into a notation via notations.PickPoint.

    The rasteriser itself is not touched: if a single frame still
    takes ~100 ms (e.g. the pure-torch 2DGS fallback on a big scene),
    that bound is the renderer's - coalescing keeps the lag constant
    instead of growing with every queued input event.
    """

    pointPicked = Signal(float, float)

    FRAME_INTERVAL_MS = 16
    INTERACTION_RENDER_SCALE = 0.5
    # Held-key polling: equivalent steps/sec for dt-based movement.
    # 30 matches a typical OS auto-repeat rate, so travel speed is
    # unchanged from the old per-repeat-event stepping - it is just
    # continuous from the moment the key goes down.
    HELD_KEY_RATE = 30.0
    MAX_RENDER_LONG_EDGE = 1920
    CLICK_TRAVEL_THRESHOLD_PX = 6.0
    MARKER_COLOR = (25, 211, 255)   # theme %ACCENT%
    MARKER_SELECTED_COLOR = (255, 255, 255)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("viewport")

        self.splats = None
        self.camera = Camera(
            device=torch.device("cpu"),
            width=self.width(),
            height=self.height(),
        )
        self.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Ignored,
        )
        self.setMinimumSize(1, 1)
        self.lastMouse = None
        self.mouseCaptured = False
        self.mouseMode = None
        self._pressPosition = None
        self._dragTravel = 0.0

        # Separate panning sensitivity from rotation sensitivity.
        self.panSensitivity = 0.2

        self._renderTimer = QTimer(self)
        self._renderTimer.setSingleShot(True)
        self._renderTimer.timeout.connect(self._doRender)
        self.lastRenderMs = None
        self.renderCount = 0
        self._lastFrameEnd = None
        self._rendering = False
        self._pendingRender = False

        # Held movement keys, polled by _keyTickTimer (see docstring).
        self._heldKeys = set()
        self._lastKeyTick = None
        self._keyTickTimer = QTimer(self)
        self._keyTickTimer.setInterval(self.FRAME_INTERVAL_MS)
        self._keyTickTimer.timeout.connect(self._onKeyTick)

        self._markers = []            # [(id, np.ndarray(3,))]
        self._selectedMarkerId = None
        self._overlay = None

        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Scoped by object name: a bare stylesheet here is inherited by
        # child widgets (the notation sidebar overlay), blackening e.g.
        # the primary Save button behind its near-black text.
        self.setStyleSheet("#viewport { background-color: black; }")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------- rendering

    def setSplat(self, splat):
        self.splats = splat
        self.camera.device = self.splats.device
        self._lastFrameEnd = None
        self.setMarkers([])
        self.setFocus()
        self.frameScene()
        self.renderScene()

    def frameScene(self):
        if self.splats is None or self.splats.splats is None:
            return

        means = (
            self.splats.splats.get_xyz
            .detach()
            .cpu()
            .numpy()
        )

        self.camera.frame(means)

    def _isInteracting(self):
        return self.mouseCaptured or bool(self._heldKeys)

    def requestRender(self):
        """Render now if the frame interval has elapsed, else schedule
        one coalesced frame at the deadline (latest camera wins)."""
        if self.splats is None:
            return
        if self._rendering:
            self._pendingRender = True
            return
        if self._renderTimer.isActive():
            return
        now = time.perf_counter()
        if self._lastFrameEnd is None:
            waitMs = 0.0
        else:
            waitMs = self.FRAME_INTERVAL_MS - (now - self._lastFrameEnd) * 1000.0
        if waitMs <= 0:
            self._doRender()
        else:
            self._renderTimer.setInterval(max(1, int(waitMs)))
            self._renderTimer.start()

    def _renderSize(self, displayWidth, displayHeight):
        scale = self.INTERACTION_RENDER_SCALE if self._isInteracting() else 1.0
        longEdge = max(displayWidth, displayHeight)
        if longEdge > 0:
            scale = min(scale, self.MAX_RENDER_LONG_EDGE / longEdge)
        width = max(64, int(round(displayWidth * scale)))
        height = max(64, int(round(displayHeight * scale)))
        return width, height

    def renderScene(self):
        """Synchronous frame at the current interaction scale."""
        self._doRender()

    def _doRender(self):
        if self.splats is None or self._rendering:
            if self.splats is not None:
                self._pendingRender = True
            return
        self._renderTimer.stop()
        self._rendering = True

        displayWidth, displayHeight = max(1, self.width()), max(1, self.height())
        renderWidth, renderHeight = self._renderSize(displayWidth, displayHeight)
        started = time.perf_counter()
        try:
            self.camera.resize(renderWidth, renderHeight)
            view_matrix = self.camera.view_matrix_with_roll()

            with torch.no_grad():
                rendered, _info = self.splats.Render(
                    self.camera,
                    view_matrix,
                )
            # One GPU-side conversion + one host copy, instead of a
            # float numpy array allocated on the CPU then clipped/cast.
            image = (
                rendered.clamp(0, 1) * 255.0
            ).to(torch.uint8).detach().cpu().numpy()
            image = np.ascontiguousarray(image)

            if self._markers:
                self._drawMarkers(image, renderWidth, renderHeight)

            # QPixmap.fromImage copies, so wrapping the buffer without
            # QImage.copy() ('image' stays alive until below) is safe.
            qimage = QImage(
                image.data,
                image.shape[1],
                image.shape[0],
                image.strides[0],
                QImage.Format.Format_RGB888,
            )
            pixmap = QPixmap.fromImage(qimage)
            if pixmap.size() != QSize(displayWidth, displayHeight):
                pixmap = pixmap.scaled(
                    QSize(displayWidth, displayHeight),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.FastTransformation,
                )
            self.setPixmap(pixmap)
        finally:
            # Between frames the camera always describes the widget, so
            # picking/projection by other code sees display pixels.
            self.camera.resize(displayWidth, displayHeight)
            self.lastRenderMs = (time.perf_counter() - started) * 1000.0
            self.renderCount += 1
            self._lastFrameEnd = time.perf_counter()
            self._rendering = False
            if self._pendingRender:
                self._pendingRender = False
                self.requestRender()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.positionOverlay()
        if self.splats is not None:
            self.requestRender()

    # --------------------------------------------------------------- markers

    def setMarkers(self, markers, selectedId=None):
        """World points to draw as rings: [(id, position), ...]."""
        self._markers = [
            (markerId, np.asarray(position, dtype=np.float64).reshape(3))
            for markerId, position in (markers or [])
        ]
        self._selectedMarkerId = selectedId
        if self.splats is not None:
            self.requestRender()

    def _drawMarkers(self, image, renderWidth, renderHeight):
        try:
            viewMatrix = (
                self.camera.view_matrix_with_roll()
                .detach().cpu().numpy().astype(np.float64)
            )
        except Exception:
            return
        fov = np.radians(float(getattr(self.camera, "fovDegrees", 60.0)))
        focal = renderHeight / (2.0 * np.tan(fov / 2.0))
        centreX, centreY = renderWidth / 2.0, renderHeight / 2.0
        height, width = image.shape[:2]
        # Keep markers roughly constant on screen across render scales.
        screenScale = renderWidth / max(1, self.width())

        rotation, translation = viewMatrix[:3, :3], viewMatrix[:3, 3]
        for markerId, position in self._markers:
            camPoint = rotation @ position + translation
            if camPoint[2] <= 0.05:
                continue
            px = focal * camPoint[0] / camPoint[2] + centreX
            py = focal * camPoint[1] / camPoint[2] + centreY
            if not (-32 <= px < width + 32 and -32 <= py < height + 32):
                continue
            selected = markerId == self._selectedMarkerId
            radius = max(3, int(round((10 if selected else 7) * screenScale)))
            color = self.MARKER_SELECTED_COLOR if selected else self.MARKER_COLOR
            cx, cy = int(round(px)), int(round(py))
            for dy in range(-radius - 1, radius + 2):
                for dx in range(-radius - 1, radius + 2):
                    distance = (dx * dx + dy * dy) ** 0.5
                    x, y = cx + dx, cy + dy
                    if not (0 <= x < width and 0 <= y < height):
                        continue
                    if radius - 0.5 <= distance <= radius + 0.5:
                        image[y, x] = color
                    elif distance < 1.5:
                        image[y, x] = color

    # ---------------------------------------------------------------- overlay

    def setOverlayWidget(self, widget):
        """Dock a child widget (e.g. NotationSidebar) to the right edge;
        it re-docks on every resize and never receives viewport drags."""
        self._overlay = widget
        if widget is not None:
            if widget.parent() is not self:
                widget.setParent(self)
            self.positionOverlay()

    def positionOverlay(self):
        widget = self._overlay
        if widget is None:
            return
        desired = widget.width() if widget.width() > 0 else 308
        width = min(desired, max(1, self.width()))
        widget.setGeometry(self.width() - width, 0, width, self.height())
        widget.raise_()

    # ------------------------------------------------------------------- input

    # -- held-key movement --------------------------------------------------
    # WASD etc. are polled, not event-driven: OS auto-repeat (one press,
    # ~0.5 s repeat delay, then repeats) is what made movement jerk,
    # wait, then step. _heldKeys is the set of movement keys currently
    # down; _keyTickTimer applies moveSpeed*HELD_KEY_RATE*dt per tick.

    _MOVE_KEYS = frozenset({
        Qt.Key.Key_W, Qt.Key.Key_A, Qt.Key.Key_S, Qt.Key.Key_D,
        Qt.Key.Key_Q, Qt.Key.Key_E, Qt.Key.Key_1, Qt.Key.Key_3,
    })

    def keyPressEvent(self, event):
        key = event.key()
        if key not in self._MOVE_KEYS:
            super().keyPressEvent(event)
            return
        isAutoRepeat = getattr(event, "isAutoRepeat", lambda: False)
        if isAutoRepeat():
            return  # polling drives movement; repeats would double-step

        wasEmpty = not self._heldKeys
        self._heldKeys.add(key)
        if wasEmpty and not self._keyTickTimer.isActive():
            # Move one nominal tick worth right away (a quick tap still
            # moves, and holding starts continuously instead of
            # stepping once then waiting for the repeat delay).
            self._lastKeyTick = time.perf_counter()
            self._applyHeldKeyMovement(self.FRAME_INTERVAL_MS / 1000.0)
            self._keyTickTimer.start()
            self.requestRender()

    def keyReleaseEvent(self, event):
        isAutoRepeat = getattr(event, "isAutoRepeat", lambda: False)
        if not isAutoRepeat() and event.key() in self._heldKeys:
            self._heldKeys.discard(event.key())
            if not self._heldKeys:
                self._stopHeldKeyPolling()
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        # A release can be missed on focus loss (e.g. clicking into the
        # notation editor); never let movement stick on.
        self._heldKeys.clear()
        self._stopHeldKeyPolling()
        super().focusOutEvent(event)

    def _stopHeldKeyPolling(self):
        self._keyTickTimer.stop()
        self._lastKeyTick = None
        if self.splats is not None:
            # Interaction scale -> full-res settle frame.
            self.requestRender()

    def _onKeyTick(self):
        now = time.perf_counter()
        dt = now - self._lastKeyTick if self._lastKeyTick else 0.016
        self._lastKeyTick = now
        # Clamp hiccups (stalls, debugger, tab switch): a long gap
        # must not teleport the camera across the scene.
        self._applyHeldKeyMovement(min(dt, 0.05))
        self.requestRender()

    def _applyHeldKeyMovement(self, dt):
        held = self._heldKeys
        if not held:
            return
        speed = self.camera.moveSpeed
        step = speed * self.HELD_KEY_RATE * dt

        # Camera.move axes: x screen-right, y screen-down, z forward
        # (same mapping the old per-repeat-event handler used).
        direction = np.zeros(3, dtype=np.float64)
        if Qt.Key.Key_D in held:
            direction[0] += 1.0
        if Qt.Key.Key_A in held:
            direction[0] -= 1.0
        if Qt.Key.Key_Q in held:
            direction[1] += 1.0
        if Qt.Key.Key_E in held:
            direction[1] -= 1.0
        if Qt.Key.Key_W in held:
            direction[2] += 1.0
        if Qt.Key.Key_S in held:
            direction[2] -= 1.0

        magnitude = float(np.linalg.norm(direction))
        if magnitude > 0:
            # Diagonal normalised (Camera.move's stated intent), then
            # applied in <=1-unit chunks because Camera.move itself
            # caps a single call's vector magnitude at 1.
            delta = direction / magnitude * step
            remaining = float(np.linalg.norm(delta))
            unit = delta / remaining if remaining > 0 else delta
            while remaining > 1e-12:
                chunk = min(1.0, remaining)
                self.camera.move(
                    float(unit[0] * chunk),
                    float(unit[1] * chunk),
                    float(unit[2] * chunk),
                )
                remaining -= chunk

        rollStep = speed * 10.0 * self.HELD_KEY_RATE * dt
        if Qt.Key.Key_1 in held:
            self.camera.rotate_roll(-rollStep)
        if Qt.Key.Key_3 in held:
            self.camera.rotate_roll(rollStep)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.lastMouse = event.position()
            self._pressPosition = event.position()
            self._dragTravel = 0.0
            self.mouseCaptured = True
            self.mouseMode = "rotate"
            self.grabMouse()
            self.setCursor(Qt.CursorShape.BlankCursor)

        elif event.button() == Qt.MouseButton.RightButton:
            self.lastMouse = event.position()
            self._pressPosition = event.position()
            self._dragTravel = 0.0
            self.mouseCaptured = True
            self.mouseMode = "pan"
            self.grabMouse()
            self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mouseMoveEvent(self, event):
        if not self.mouseCaptured or self.lastMouse is None:
            return

        current = event.position()

        dx = current.x() - self.lastMouse.x()
        dy = current.y() - self.lastMouse.y()
        self._dragTravel += (dx * dx + dy * dy) ** 0.5
        self.lastMouse = current

        if self.mouseMode == "rotate":
            # Rotation changes orientation only, never position.
            self.camera.rotate(dx, dy)

        elif self.mouseMode == "pan":
            # Qt's positive dy points down.
            # Camera.pan's positive dy moves up.
            pan_scale = (
                self.camera.moveSpeed
                * self.panSensitivity
            )

            self.camera.pan(
                -dx * pan_scale,
                -dy * pan_scale,
            )

        self.requestRender()

    def mouseReleaseEvent(self, event):
        if event.button() not in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
        ):
            return

        wasClick = (
            event.button() == Qt.MouseButton.LeftButton
            and self._pressPosition is not None
            and self._dragTravel <= self.CLICK_TRAVEL_THRESHOLD_PX
        )
        clickPosition = event.position()

        self.mouseCaptured = False
        self.mouseMode = None
        self.lastMouse = None
        self._pressPosition = None
        self._dragTravel = 0.0
        self.releaseMouse()
        self.setCursor(Qt.CursorShape.ArrowCursor)

        if wasClick:
            self.pointPicked.emit(clickPosition.x(), clickPosition.y())
        else:
            # Full-resolution settle frame once interaction ends.
            self.requestRender()

    def wheelEvent(self, event):
        delta = event.angleDelta().y()

        if delta > 0:
            self.camera.adjustSpeed(1.15)
        elif delta < 0:
            self.camera.adjustSpeed(0.87)

    def resetCamera(self):
        self.camera.reset()
        self.renderScene()
