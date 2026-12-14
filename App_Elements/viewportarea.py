
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QTabWidget,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QMessageBox,
)

import numpy as np

from .viewport import Viewport
from .notationsidebar import NotationSidebar
from .notationitems import NotationItem
from .projectitems import ImageItem
from gaussplat import GaussianSplat
from notations import (
    LookAtYawPitch,
    NotationStore,
    NotationStorePathForSplat,
    PickPoint,
    RelatedImagePaths,
)


class ImageViewer(QScrollArea):

    def __init__(self, image_path, parent=None):
        super().__init__(parent)

        self.image_path = Path(image_path)

        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Ignored
        )

        self.setWidget(self.image)
        self.setWidgetResizable(True)

        self.pixmap = QPixmap(str(self.image_path))

        self.image.setPixmap(self.pixmap)
        self.image.resize(self.pixmap.size())


class ViewportArea(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.open_tabs = {}
        self.k = 0
        # Per-splat-tab notation state, keyed by the Viewport widget.
        self._notationStores = {}
        self._notationSidebars = {}
        self.build_ui()

    def build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()

        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.setDocumentMode(True)

        self.tabs.tabCloseRequested.connect(
            self.close_tab
        )

        layout.addWidget(self.tabs)

    def open_tab(self, key, name, widget):

        if key in self.open_tabs:
            self.tabs.setCurrentWidget(
                self.open_tabs[key]
            )
            return self.open_tabs[key]

        self.open_tabs[key] = widget

        index = self.tabs.addTab(widget, name)
        self.tabs.setCurrentIndex(index)

        return widget

    def close_tab(self, index):
        widget = self.tabs.widget(index)

        if widget is None:
            return
        
        for key, value in list(self.open_tabs.items()):
            if value is widget:
                del self.open_tabs[key]
                break

        # Per-tab notation state dies with the tab (notations themselves
        # are already on disk; a reopened tab reloads them).
        self._notationStores.pop(widget, None)
        self._notationSidebars.pop(widget, None)

        self.tabs.removeTab(index)
        widget.deleteLater()


    def show_image(self, path):
        path = Path(path)
        key = f"image:{path.resolve()}"

        if key in self.open_tabs:
            self.tabs.setCurrentWidget(
                self.open_tabs[key]
            )
            return

        viewer = ImageViewer(path)

        if viewer.pixmap.isNull():
            QMessageBox.warning(
                self,
                "Image Error",
                f"Could not load image:\n{path}"
            )
            viewer.deleteLater()
            return

        self.open_tab(
            key,
            path.name,
            viewer
        )

    def show_splat(self, splat, name, key=None):
        # One tab per splat object (previously a fresh tab per call, which
        # made it impossible to navigate an already-open viewport).
        # Returns the Viewport widget so callers can move its camera.
        key = key or f"splat:{id(splat)}"
        if key in self.open_tabs:
            self.tabs.setCurrentWidget(
                self.open_tabs[key]
            )
            return self._wireSplatViewport(self.open_tabs[key])

        viewport = Viewport()
        viewport.setSplat(splat)
        self._wireSplatViewport(viewport)

        self.open_tab(
            key,
            name,
            viewport
        )
        return viewport

    def load_ply(self, path):
        path = Path(path)
        key = f"ply:{path.resolve()}"

        if key in self.open_tabs:
            self.tabs.setCurrentWidget(
                self.open_tabs[key]
            )
            self._wireSplatViewport(self.open_tabs[key])
            return

        try:
            splat = GaussianSplat.FromPLY2D(
                str(path),
                device="cuda"
            )
            # FromPLY2D leaves imgPath=None; keep the PLY path on the splat
            # so segmentation can derive its build directory (source
            # images + COLMAP cameras) and find cached semantics.
            splat.plyPath = path

            viewport = Viewport()
            viewport.setSplat(splat)
            self._wireSplatViewport(viewport)

            self.open_tab(
                key,
                path.name,
                viewport
            )

        except Exception as e:
            import traceback
            traceback.print_exc()

            QMessageBox.critical(
                self,
                "PLY Loading Failed",
                str(e)
            )

    # --------------------------------------------------------------- notations
    #
    # This area owns, per splat tab: the NotationStore (notations.py, JSON
    # sidecar next to the PLY), the overlay NotationSidebar, the viewport
    # markers and ProjectItem wrapping of related images. Picking, path
    # resolution and related-image scoring live in notations.py; the
    # sidebar and items only ever see ProjectItems and call select().

    def _wireSplatViewport(self, viewport):
        """Attach notation picking + sidebar to a splat tab (idempotent).
        Returns the viewport, preserving show_splat's return contract."""
        if viewport is None or not hasattr(viewport, "splats"):
            return viewport
        if getattr(viewport, "_notationsWired", False):
            return viewport
        viewport._notationsWired = True

        sidebar = NotationSidebar(viewport)
        sidebar.hide()
        viewport.setOverlayWidget(sidebar)
        self._notationSidebars[viewport] = sidebar

        viewport.pointPicked.connect(
            lambda x, y, v=viewport: self._OnPointPicked(v, x, y)
        )
        # Polymorphic: ImageItem opens an image tab, NotationItem re-opens
        # its notation - both via ProjectItem.select(viewportArea).
        sidebar.itemActivated.connect(lambda item: item.select(self))
        sidebar.notationsChanged.connect(
            lambda store, v=viewport, s=sidebar: self._RefreshNotationUI(
                v, getattr(getattr(s, "_notation", None), "id", None)
            )
        )

        self._RefreshNotationUI(viewport)
        return viewport

    def _StoreFor(self, viewport):
        if viewport not in self._notationStores:
            path = NotationStorePathForSplat(getattr(viewport, "splats", None))
            self._notationStores[viewport] = NotationStore(path)
        return self._notationStores[viewport]

    def _RefreshNotationUI(self, viewport, selectedNotationId=None):
        store = self._StoreFor(viewport)
        splat = getattr(viewport, "splats", None)
        items = [NotationItem(notation, splat) for notation in store.all()]

        viewport.setMarkers(
            [(notation.id, notation.position) for notation in store.all()],
            selectedId=selectedNotationId,
        )
        sidebar = self._notationSidebars.get(viewport)
        if sidebar is not None:
            sidebar.setNotationItems(items, selectedNotationId)

    def _RelatedItems(self, splat, position):
        try:
            paths = RelatedImagePaths(position, splat=splat)
        except Exception as error:
            print(f"notations: related-image lookup failed ({error})")
            return []
        items = []
        for path in paths:
            try:
                items.append(ImageItem(Path(path)))
            except Exception:
                continue
        return items

    def _OnPointPicked(self, viewport, x, y):
        # Settle one full-res frame so the camera/render state the pick
        # projects with is the one on screen (clicks are infrequent).
        viewport.renderScene()
        sidebar = self._notationSidebars.get(viewport)
        if sidebar is None:
            return

        splat = getattr(viewport, "splats", None)
        pick = PickPoint(
            splat, viewport.camera, x, y,
            displaySize=(viewport.width(), viewport.height()),
        )
        if pick is None:
            self._RefreshNotationUI(viewport)
            sidebar.showNoSurface()
            return

        store = self._StoreFor(viewport)
        existing = store.byGaussianIndex(pick.gaussianIndex)
        if existing is None and pick.gaussianScale > 0:
            existing = store.nearest(
                pick.position, maxDistance=3.0 * pick.gaussianScale
            )

        self._RefreshNotationUI(
            viewport, existing.id if existing is not None else None
        )
        detail = (
            f"Gaussian #{pick.gaussianIndex} · "
            f"{pick.screenDistancePx:.1f}px from the click"
        )
        if existing is not None and existing.gaussianIndex != pick.gaussianIndex:
            detail += " · showing the nearest saved notation"
        sidebar.showFor(
            pick.position,
            pick.gaussianIndex,
            store,
            notation=existing,
            relatedItems=self._RelatedItems(splat, pick.position),
            detail=detail,
        )

    def show_analysis(self, item):
        """ProjectItem.select() target for forensic report items: open (or
        reuse) the analysis tab for ``item``. Kind-agnostic - the item
        builds/refreshes its own tab (ForensicItem.make_tab/refresh_tab)
        and its evidence items navigate back into the splat tabs."""
        path = getattr(item, "path", None)
        if path is not None:
            key = f"analysis:{Path(path).resolve()}"
        else:
            key = f"analysis:{id(item)}"

        existing = self.open_tabs.get(key)
        if existing is not None:
            self.tabs.setCurrentWidget(existing)
            refresh = getattr(item, "refresh_tab", None)
            if callable(refresh):
                refresh(existing)
            return existing

        makeTab = getattr(item, "make_tab", None)
        if not callable(makeTab):
            return None
        widget = makeTab(self)
        if widget is None:
            return None
        titleOf = getattr(item, "tab_title", None)
        title = titleOf() if callable(titleOf) else getattr(item, "name", "Analysis")
        return self.open_tab(key, title, widget)

    def show_notation(self, item):
        """ProjectItem.select() target for NotationItem: open the splat
        tab, show its sidebar on this notation and fly the camera to it."""
        notation = getattr(item, "notation", None)
        splat = getattr(item, "splat", None)
        if notation is None or splat is None:
            return

        # Reuse the tab already showing this splat (a PLY tab is keyed by
        # path, so show_splat's splat-id key would open a duplicate).
        viewport = None
        for widget in self.open_tabs.values():
            if getattr(widget, "splats", None) is splat:
                viewport = widget
                break
        if viewport is not None:
            self.tabs.setCurrentWidget(viewport)
        else:
            viewport = self.show_splat(splat, "Gaussian Splat")
        if viewport is None or not hasattr(viewport, "splats"):
            viewport = self.tabs.currentWidget()
        if viewport is None or not hasattr(viewport, "splats"):
            return
        self._wireSplatViewport(viewport)

        store = self._StoreFor(viewport)
        record = store.get(notation.id) or notation
        sidebar = self._notationSidebars.get(viewport)
        if sidebar is None:
            return

        position = np.asarray(notation.position, dtype=np.float64).reshape(3)
        self._RefreshNotationUI(
            viewport, record.id if store.get(record.id) is not None else None
        )
        detail = ""
        if notation.gaussianIndex is not None:
            detail = f"Gaussian #{notation.gaussianIndex}"
        sidebar.showFor(
            position,
            notation.gaussianIndex,
            store,
            notation=record,
            relatedItems=self._RelatedItems(splat, position),
            detail=detail,
        )
        self._FlyToPoint(viewport, position)

    def _FlyToPoint(self, viewport, position):
        camera = getattr(viewport, "camera", None)
        if camera is None:
            return
        try:
            # Reuse the segment fly-to animation (segmentitems.py) rather
            # than growing a second camera animation in the viewport.
            from .segmentitems import _FlyTo
        except Exception:
            return
        yaw, pitch, roll = LookAtYawPitch(camera, position)
        target = (
            np.asarray(camera.position, dtype=np.float64).copy(),
            yaw, pitch, roll,
        )
        if hasattr(viewport, "setFocus"):
            viewport.setFocus()
        _FlyTo(viewport, target).start()
