"""Forensic reports as polymorphic ProjectItems (left panel + evidence hooks).

Three item roles, all following the project's ProjectItem.select(viewport)
contract so the left panel, the analysis tab and the viewport area never
branch on kind:

* ``ForensicItem`` subclasses (BloodstainItem / FootprintItem) - one per
  report file in the project tree. ``select()`` delegates to
  ``viewport.show_analysis(self)`` (duck-typed, like NotationItem); the
  item itself builds its tab (``make_tab`` -> the per-kind tab subclass).
* ``EvidenceImageItem`` - one per evidence picture in a tab. ``select()``
  is the navigation hook: fly the splat viewport to the stain/print the
  picture shows and highlight its Gaussians, reusing segmentitems'
  fly-to animation and semantic_segmentation's highlighting. No viewport
  or camera core code is touched.
* ``AnalysisFolderItem`` - a plain grouping node ("Analysis" under a build);
  selecting it does nothing (unlike FolderItem, which would try to build).

Tree construction helpers (``AddAnalysisFolder`` for loading a workspace,
``UpsertAnalysisItems`` for a just-finished analysis) live here too, so
SceneBuilder needs only one-line calls and learns nothing about kinds:
reports are discovered/created through forensic_analysis' registry and
``MakeForensicItem``'s kind -> class registry.
"""

import math
from pathlib import Path

import numpy as np

from abstractors.projectitem import ProjectItem, ItemType


def _samePath(first, second):
    if first is None or second is None:
        return False
    try:
        return Path(first).resolve() == Path(second).resolve()
    except Exception:
        return str(first) == str(second)


def _resolveEvidencePath(evidence, report):
    raw = getattr(evidence, "path", None)
    if raw is None:
        return None
    path = Path(raw)
    if path.is_absolute():
        return path
    reportDir = getattr(report, "dirPath", None) if report is not None else None
    if reportDir is not None:
        candidate = Path(reportDir) / path
        # Evidence paths are stored relative to the report's image folder
        # when the analyser saved them there; try the folder layout too.
        if candidate.exists() or not path.exists():
            suffixDir = None
            kind = getattr(report, "kind", None)
            if kind:
                from forensic_analysis import AnalyserForKind

                analyser = AnalyserForKind(kind)
                if analyser is not None:
                    suffixDir = Path(reportDir) / f"{analyser.reportSuffix}_images"
            if suffixDir is not None and (suffixDir / path.name).exists():
                return suffixDir / path.name
            return candidate
    return path


class EvidenceImageItem(ProjectItem):
    """An evidence image as a navigable ProjectItem.

    Carries everything its select() needs polymorphically - the world point
    to fly to and (for cluster evidence) the Gaussians to highlight - so the
    analysis tab can treat every image identically: click -> select(area).
    """

    def __init__(self, evidence, cluster=None, splat=None, report=None, parent=None):
        resolved = _resolveEvidencePath(evidence, report)
        super().__init__(evidence.label, ItemType.evidence, resolved, parent)
        self.evidence = evidence
        self.cluster = cluster
        self.splat = splat
        self.report = report
        point = getattr(evidence, "navigationPoint", None)
        if point is None and cluster is not None and cluster.centroid:
            point = list(cluster.centroid)
        self.navigationPoint = point
        self.navigationRadius = getattr(evidence, "navigationRadius", None)
        self.gaussianIndices = (
            np.asarray(cluster.gaussianIndices) if cluster is not None else None
        )
        if resolved is not None:
            self.setToolTip(0, f"{evidence.label}\n{resolved}\nClick to locate in the viewport.")

    # -- navigation (the image hook) ----------------------------------------

    def _findSplatWidget(self, area, splat):
        candidates = []
        openTabs = getattr(area, "open_tabs", None)
        if isinstance(openTabs, dict):
            candidates.extend(openTabs.values())
        tabs = getattr(area, "tabs", None)
        if tabs is not None:
            for index in range(tabs.count()):
                widget = tabs.widget(index)
                if widget is not None and widget not in candidates:
                    candidates.append(widget)
        if getattr(area, "currentWidget", None) is not None and hasattr(area, "splats"):
            candidates.append(area)

        for widget in candidates:
            if splat is not None and getattr(widget, "splats", None) is splat:
                return widget
        report = self.report
        plyPath = getattr(report, "plyPath", None) if report is not None else None
        buildPath = getattr(report, "buildPath", None) if report is not None else None
        for widget in candidates:
            widgetSplat = getattr(widget, "splats", None)
            if widgetSplat is None:
                continue
            if plyPath and _samePath(getattr(widgetSplat, "plyPath", None), plyPath):
                return widget
            if buildPath:
                try:
                    from notations import BuildPathForSplat

                    if _samePath(BuildPathForSplat(widgetSplat), buildPath):
                        return widget
                except Exception:
                    pass
        return None

    def select(self, viewport=None):
        if viewport is None:
            return
        area = viewport
        splat = self.splat
        widget = self._findSplatWidget(area, splat)

        if widget is None and splat is None and self.report is not None:
            plyPath = getattr(self.report, "plyPath", None)
            loadPly = getattr(area, "load_ply", None)
            if plyPath and callable(loadPly):
                try:
                    loadPly(Path(plyPath))
                except Exception:
                    pass
                widget = self._findSplatWidget(area, None)

        if widget is None and splat is not None:
            showSplat = getattr(area, "show_splat", None)
            if callable(showSplat):
                try:
                    widget = showSplat(splat, "Gaussian Splat")
                except TypeError:
                    showSplat(splat, "Gaussian Splat")

        if widget is None:
            return
        splat = getattr(widget, "splats", None) or splat
        camera = getattr(widget, "camera", None)
        if splat is None or camera is None:
            return

        tabs = getattr(area, "tabs", None)
        if tabs is not None:
            try:
                tabs.setCurrentWidget(widget)
            except Exception:
                pass

        from .segmentitems import _CameraBasis, _FlyTarget, _FlyTo
        from semantic_segmentation import SetHighlightRed, SegmentPoints

        # Synthetic disc points for point-only evidence (overview maps):
        # _FlyTarget needs extents, so frame a disc of the stored radius in
        # the camera plane around the navigation point.
        points = None
        if self.gaussianIndices is not None and len(np.asarray(self.gaussianIndices)):
            SetHighlightRed(splat, self.gaussianIndices)
            points = SegmentPoints(splat, self.gaussianIndices)
        elif self.navigationPoint is not None:
            point = np.asarray(self.navigationPoint, dtype=np.float64).reshape(3)
            radius = self.navigationRadius
            if radius is None or radius <= 0:
                position = np.asarray(getattr(camera, "position", point), dtype=np.float64)
                radius = max(float(np.linalg.norm(position - point)) * 0.08, 0.05)
            right, down, _forward = _CameraBasis(camera)
            ring = [point]
            for angle in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
                ring.append(
                    point
                    + (np.asarray(right) * math.cos(angle)
                       + np.asarray(down) * math.sin(angle)) * float(radius)
                )
            points = np.asarray(ring, dtype=np.float64)

        if points is None or len(np.asarray(points)) == 0:
            return
        target = _FlyTarget(camera, points)
        if target is None:
            return
        if hasattr(widget, "setFocus"):
            widget.setFocus()
        if hasattr(widget, "camera") and _isQtObject(widget):
            _FlyTo(widget, target).start()
        else:
            pos, yaw, pitch, roll = target
            camera.position = np.asarray(pos, dtype=np.float32)
            camera.yaw, camera.pitch, camera.roll = yaw, pitch, roll
            if hasattr(widget, "renderScene"):
                widget.renderScene()


def _isQtObject(value):
    try:
        from PySide6.QtCore import QObject

        return isinstance(value, QObject)
    except Exception:
        return False


class ForensicItem(ProjectItem):
    """Base for one report file in the project tree. Subclasses differ only
    in kind / ItemType / tab class - loading, naming, tab creation and
    evidence-item manufacture are shared, so no caller branches on kind."""

    kind = ""
    displayName = "Forensic analysis"

    def __init__(self, reportPath=None, report=None, splat=None, parent=None):
        if reportPath is None and report is not None:
            reportPath = getattr(report, "jsonPath", None)
        super().__init__(
            self._itemName(report), self.itemType, reportPath, parent
        )
        self._report = report
        self.splat = splat

    # -- per-kind hooks ----------------------------------------------------

    def tab_class(self):
        raise NotImplementedError

    # -- shared behaviour ----------------------------------------------------

    def _itemName(self, report):
        if report is not None and getattr(report, "clusters", None) is not None:
            return f"{report.displayName} analysis ({len(report.clusters)})"
        return f"{self.displayName} analysis"

    def report(self):
        if self._report is None and self.path is not None:
            from forensic_analysis import AnalysisReport

            self._report = AnalysisReport.load(self.path)
            self.setText(0, self._itemName(self._report))
        return self._report

    def tab_title(self):
        report = self._report
        if report is not None:
            return f"{report.displayName} analysis"
        return self._itemName(None)

    def make_tab(self, area):
        report = self.report()
        tab = self.tab_class()(
            report,
            self.make_evidence_item,
            lambda item: item.select(area),
        )
        return tab

    def refresh_tab(self, widget):
        if self.path is None:
            return
        from forensic_analysis import AnalysisReport

        self._report = AnalysisReport.load(self.path)
        self.setText(0, self._itemName(self._report))
        setReport = getattr(widget, "setReport", None)
        if callable(setReport):
            setReport(self._report)

    def make_evidence_item(self, evidence, cluster=None):
        return EvidenceImageItem(
            evidence, cluster=cluster, splat=self.splat, report=self.report()
        )

    def select(self, viewport=None):
        if viewport is None:
            return
        showAnalysis = getattr(viewport, "show_analysis", None)
        if callable(showAnalysis):
            showAnalysis(self)
        elif hasattr(viewport, "show_splat") and self.splat is not None:
            viewport.show_splat(self.splat, "Gaussian Splat")


class BloodstainItem(ForensicItem):
    kind = "bloodstain"
    displayName = "Bloodstain"
    itemType = ItemType.bloodstain

    def tab_class(self):
        from .analysistab import BloodstainTab

        return BloodstainTab


class FootprintItem(ForensicItem):
    kind = "footprint"
    displayName = "Footprint"
    itemType = ItemType.footprint

    def tab_class(self):
        from .analysistab import FootprintTab

        return FootprintTab


FORENSIC_ITEM_CLASSES = (BloodstainItem, FootprintItem)
_ITEM_CLASS_BY_KIND = {cls.kind: cls for cls in FORENSIC_ITEM_CLASSES}


def MakeForensicItem(kind, reportPath, report=None, splat=None, parent=None):
    """Kind -> item class registry lookup (the one place kinds are named
    outside the analysers themselves)."""
    cls = _ITEM_CLASS_BY_KIND.get(kind)
    if cls is None:
        return None
    return cls(reportPath=reportPath, report=report, splat=splat, parent=parent)


class AnalysisFolderItem(ProjectItem):
    """Grouping node for a build's forensic reports. Unlike FolderItem its
    select() is a no-op: clicking it must never start a build."""

    def __init__(self, path, parent=None):
        super().__init__("Analysis", ItemType.folder, path, parent)

    def select(self, viewport=None):
        return None


def AddAnalysisFolder(buildItem, buildPath, splat=None):
    """Add the Analysis folder + report items under a build tree item, for
    reports already on disk (workspace load / build finish). Returns the
    folder item or None when the build has no reports yet."""
    from forensic_analysis import DiscoverReports

    found = DiscoverReports(buildPath=buildPath)
    if not found:
        return None
    folder = AnalysisFolderItem(Path(buildPath) / "output", parent=buildItem)
    for kind, jsonPath in found:
        MakeForensicItem(kind, jsonPath, splat=splat, parent=folder)
    folder.setExpanded(True)
    return folder


def UpsertAnalysisItems(leftPanel, buildPath, reports, splat=None):
    """Insert/replace the Analysis items for a just-finished analysis run.

    Finds the build's tree item by path (no scene state is kept anywhere
    else), reuses its Analysis folder, and replaces each kind's previous
    item. Unknown/foreign builds are left untouched."""
    if not reports or buildPath is None:
        return None
    root = getattr(leftPanel, "root", None)
    if root is None:
        return None
    buildItem = None
    for index in range(root.childCount()):
        child = root.child(index)
        if _samePath(getattr(child, "path", None), buildPath):
            buildItem = child
            break
    if buildItem is None:
        # The build is not in the tree (e.g. the splat was opened without a
        # workspace reload populating it): create its build node so the
        # reports still show up, as Analyse promises. A later workspace
        # reload rebuilds the full node incl. Images/Output children.
        if not Path(buildPath).exists():
            return None
        from .projectitems import FolderItem

        buildItem = FolderItem(Path(buildPath).name, Path(buildPath), root)
        buildItem.setExpanded(True)

    folder = None
    for child in list(getattr(buildItem, "children", []) or []):
        if isinstance(child, AnalysisFolderItem):
            folder = child
            break
    if folder is None:
        folder = AnalysisFolderItem(Path(buildPath) / "output", parent=buildItem)

    for report in reports:
        jsonPath = getattr(report, "jsonPath", None)
        if jsonPath is None:
            continue
        for existing in list(getattr(folder, "children", []) or []):
            if getattr(existing, "kind", None) == report.kind:
                try:
                    folder.removeChild(existing)
                except Exception:
                    pass
                try:
                    folder.children.remove(existing)
                except Exception:
                    pass
        MakeForensicItem(
            report.kind, jsonPath, report=report, splat=splat, parent=folder
        )
    folder.setExpanded(True)
    return folder
