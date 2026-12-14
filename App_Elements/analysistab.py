"""Forensic analysis tab: metrics + evidence images for one report.

Opened by ForensicItem.select() via ViewportArea.show_analysis() (which is
kind-agnostic tab management). This widget is deliberately dumb about
navigation: it is handed

* ``make_evidence_item(evidence, cluster)`` - a factory (ForensicItem's)
  returning a polymorphic EvidenceImageItem, and
* ``on_item_activated(item)`` - called with that item on click, which in
  turn calls ``item.select(viewportArea)`` and so flies the viewport to the
  stain/print and highlights its Gaussians. The tab never touches the splat,
  camera or viewport itself (the NotationSidebar pattern).

Per-kind variation is confined to the subclasses below: which metrics are
shown and how clusters are titled. Everything else (layout, image grid,
rejected-candidate listing, cluster navigation button) is shared.
"""

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from forensic_analysis import EvidenceImage


def _fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt(v, digits) for v in value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


class EvidenceImageView(QLabel):
    """One evidence picture. Clicking it activates its EvidenceImageItem,
    whose select() navigates the viewport - the image is a hook, not just
    a picture (see analysisitems.EvidenceImageItem)."""

    def __init__(self, item, onActivated, parent=None):
        super().__init__(parent)
        self._item = item
        self._onActivated = onActivated
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to locate this in the viewport")
        # Responsive: the pixmap is rescaled to the *current* label width in
        # resizeEvent (height follows the aspect ratio, capped), and the
        # horizontal size policy ignores the pixmap's natural size hint, so
        # the layout can always shrink the image to its cell instead of
        # overflowing the scroll viewport.
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        path = getattr(item, "path", None)
        self._sourcePixmap = QPixmap(str(path)) if path is not None else QPixmap()
        if self._sourcePixmap.isNull():
            self.setText(f"(image unavailable)\n{path}")
            self.setFixedHeight(90)
        else:
            self.setPixmap(self._sourcePixmap.scaled(
                420, 320, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            self.setFixedHeight(320)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._sourcePixmap.isNull():
            return
        width = self.width()
        if width <= 0:
            return
        height = int(round(
            width * self._sourcePixmap.height() / max(1, self._sourcePixmap.width())
        ))
        height = max(60, min(340, height))
        scaled = self._sourcePixmap.scaled(
            width, height, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        current = self.pixmap()
        if current is None or current.size() != scaled.size():
            self.setPixmap(scaled)
        if abs(height - self.height()) > 1:
            self.setFixedHeight(height)

    def wheelEvent(self, event):
        # Let the enclosing QScrollArea handle scrolling instead of
        # swallowing the wheel over the image.
        event.ignore()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and callable(self._onActivated):
            self._onActivated(self._item)
        super().mousePressEvent(event)


class ForensicTab(QWidget):
    """Cluster list + detail (metrics, reasons, evidence images) for a report.

    ``make_evidence_item(evidence, cluster)`` and ``on_item_activated(item)``
    are supplied by the owning ForensicItem; subclasses override the
    ``*_title`` / ``*_rows`` hooks only."""

    def __init__(self, report, make_evidence_item, on_item_activated, parent=None):
        super().__init__(parent)
        self._report = report
        self._makeEvidenceItem = make_evidence_item
        self._onItemActivated = on_item_activated
        self._buildUi()
        self.setReport(report)

    # -- polymorphic hooks (overridden per kind) ---------------------------

    def report_heading(self):
        return f"{self._report.displayName} analysis"

    def overview_heading(self):
        return "Pattern overview"

    def cluster_title(self, cluster):
        return f"{cluster.id + 1}. {cluster.label}"

    def cluster_summary(self, cluster):
        return cluster.summary

    def metric_rows(self, cluster):
        return self._scalarRows(cluster.metrics, {})

    def report_metric_rows(self, report):
        return self._scalarRows(report.metrics, {})

    def empty_text(self, report):
        return (
            f"No {report.displayName.lower()} patterns were found in this scene. "
            "Candidate observations examined are listed below."
        )

    # -- shared helpers ------------------------------------------------------

    @staticmethod
    def _scalarRows(metrics, labels):
        rows = []
        skip = {"toeDirection", "majorAxis", "surfaceNormal", "meanColourRGB",
                "overviewNavigationPoint", "overviewNavigationRadius",
                "patternGroups", "orderedPrintIds"}
        for key, value in (metrics or {}).items():
            if key in skip or key in labels:
                continue
            if value is None or isinstance(value, (int, float, str, bool)):
                rows.append((labels.get(key, key), _fmt(value)))
        return rows

    @staticmethod
    def _labelledRows(metrics, spec):
        """spec: [(metricKey, label, digits)] in display order, then any
        remaining scalar metrics not in spec."""
        rows = []
        used = set()
        for key, label, digits in spec:
            if metrics is not None and key in metrics and metrics[key] is not None:
                rows.append((label, _fmt(metrics[key], digits)))
                used.add(key)
        for key, value in (metrics or {}).items():
            if key in used or value is None or not isinstance(value, (int, float, str, bool)):
                continue
            if key in {"toeDirection", "majorAxis", "surfaceNormal",
                       "meanColourRGB", "overviewNavigationPoint",
                       "overviewNavigationRadius", "patternGroups",
                       "orderedPrintIds"}:
                continue
            rows.append((key, _fmt(value)))
        return rows

    # -- ui ------------------------------------------------------------------

    def _buildUi(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self.titleLabel = QLabel("")
        self.titleLabel.setStyleSheet("font-size: 17px; font-weight: bold;")
        layout.addWidget(self.titleLabel)

        self.subLabel = QLabel("")
        self.subLabel.setObjectName("muted")
        self.subLabel.setWordWrap(True)
        layout.addWidget(self.subLabel)

        self.hintLabel = QLabel(
            "Click an evidence image (or Locate) to fly the viewport to that "
            "stain/print and highlight its Gaussians."
        )
        self.hintLabel.setObjectName("muted")
        self.hintLabel.setWordWrap(True)
        layout.addWidget(self.hintLabel)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.clusterList = QListWidget()
        self.clusterList.setMinimumWidth(150)
        self.clusterList.setMaximumWidth(320)
        self.clusterList.currentRowChanged.connect(self._showCurrentCluster)
        splitter.addWidget(self.clusterList)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        # Detail content is laid out to fit the viewport width (images
        # rescale, tables stretch); only vertical scrolling should ever
        # be needed, so never show a horizontal scrollbar.
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.detail = QWidget()
        self.detail.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.detailLayout = QVBoxLayout(self.detail)
        self.detailLayout.setContentsMargins(8, 8, 8, 8)
        self.detailLayout.setSpacing(10)
        self.scroll.setWidget(self.detail)
        splitter.addWidget(self.scroll)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([190, 520])
        layout.addWidget(splitter, 1)

    def setReport(self, report):
        self._report = report
        self.titleLabel.setText(self.report_heading())
        bits = [report.summary_line()]
        if getattr(report, "measurementSource", ""):
            bits.append(f"measured from {report.measurementSource}")
        if report.sourceLabels:
            bits.append("source segments: " + ", ".join(sorted(set(report.sourceLabels))))
        if report.createdAt:
            bits.append(f"analysed {str(report.createdAt)[:19].replace('T', ' ')}")
        self.subLabel.setText(" - ".join(bits))
        self.clusterList.clear()
        for cluster in report.clusters:
            self.clusterList.addItem(self.cluster_title(cluster))
        if report.clusters:
            self.clusterList.setCurrentRow(0)
        self._showCurrentCluster(0 if report.clusters else -1)

    # -- detail construction ---------------------------------------------------

    def _clearDetail(self):
        while self.detailLayout.count():
            child = self.detailLayout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.deleteLater()

    def _addSectionHeading(self, text):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.detailLayout.addWidget(label)
        return label

    def _addMetricsTable(self, rows):
        if not rows:
            return
        table = QTableWidget(len(rows), 2)
        table.setHorizontalHeaderLabels(["Metric", "Value"])
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setMinimumWidth(0)
        header = table.horizontalHeader()
        header.setStretchLastSection(True)
        header.setMinimumSectionSize(40)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.setColumnWidth(0, 185)
        for row, (name, value) in enumerate(rows):
            table.setItem(row, 0, QTableWidgetItem(str(name)))
            table.setItem(row, 1, QTableWidgetItem(str(value)))
        table.setMaximumHeight(46 + 26 * len(rows))
        self.detailLayout.addWidget(table)

    def _addEvidenceGrid(self, items):
        if not items:
            return
        gridWidget = QWidget()
        gridWidget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        grid = QGridLayout(gridWidget)
        grid.setSpacing(10)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setContentsMargins(0, 0, 0, 0)
        for position, item in enumerate(items):
            cell = QVBoxLayout()
            view = EvidenceImageView(item, self._onItemActivated)
            caption = QLabel(item.name)
            caption.setWordWrap(True)
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cell.addWidget(view)
            cell.addWidget(caption)
            grid.addLayout(cell, position // 2, position % 2)
        self.detailLayout.addWidget(gridWidget)

    def _addRejected(self, report):
        if not report.rejected:
            return
        self._addSectionHeading("Examined but excluded")
        lines = []
        for entry in report.rejected:
            label = entry.get("label") or "segment"
            if entry.get("viewName"):
                label += f" [{entry['viewName']}]"
            reason = entry.get("reason") or ""
            lines.append(f"{label}: {reason}" if reason else label)
        label = QLabel("\n".join(lines))
        label.setWordWrap(True)
        self.detailLayout.addWidget(label)

    def _showOverview(self):
        report = self._report
        if report.evidence:
            self._addSectionHeading(self.overview_heading())
            summary = report.metrics.get("overviewSummary")
            if summary:
                label = QLabel(str(summary))
                label.setWordWrap(True)
                self.detailLayout.addWidget(label)
            items = [
                self._makeEvidenceItem(evidence, None) for evidence in report.evidence
            ]
            self._addEvidenceGrid(items)
        rows = self.report_metric_rows(report)
        if rows:
            self._addSectionHeading("Report metrics")
            self._addMetricsTable(rows)
        # Bloodstain pattern groups get a compact textual listing.
        groups = report.metrics.get("patternGroups")
        if groups:
            self._addSectionHeading("Pattern groups")
            lines = []
            for number, group in enumerate(groups, start=1):
                ids = ", ".join(str(int(i) + 1) for i in group.get("clusterIds", []))
                line = f"Group {number}: stains {ids}"
                if group.get("linearTrail"):
                    line += " - stains aligned in a linear trail (cast-off-like pattern)"
                if group.get("convergencePoint"):
                    line += (
                        f" - area of convergence at "
                        + ", ".join(_fmt(v) for v in group["convergencePoint"])
                    )
                    if group.get("convergenceSpread") is not None:
                        line += f" (spread {_fmt(group['convergenceSpread'])})"
                lines.append(line)
            label = QLabel("\n".join(lines))
            label.setWordWrap(True)
            self.detailLayout.addWidget(label)

    def _showCurrentCluster(self, row):
        self._clearDetail()
        report = self._report
        if not report.clusters or row < 0 or row >= len(report.clusters):
            label = QLabel(self.empty_text(report))
            label.setWordWrap(True)
            self.detailLayout.addWidget(label)
            self._showOverview()
            self._addRejected(report)
            self.detailLayout.addStretch(1)
            return

        self._showOverview()
        cluster = report.clusters[row]
        self._addSectionHeading(self.cluster_title(cluster))

        summaryText = self.cluster_summary(cluster)
        if summaryText:
            label = QLabel(summaryText)
            label.setWordWrap(True)
            self.detailLayout.addWidget(label)

        # Stacked (not side-by-side) so the row's minimum width stays small
        # enough for narrow windows - a side-by-side note+button row forced
        # the whole detail wider than the scroll viewport.
        locateCol = QVBoxLayout()
        confidence = cluster.classificationConfidence
        if confidence:
            note = QLabel(f"classification confidence {confidence:.0%}")
            note.setObjectName("muted")
            note.setWordWrap(True)
            locateCol.addWidget(note)
        locateRow = QHBoxLayout()
        locateButton = QPushButton("Locate")
        locateButton.setToolTip("Fly the viewport to this stain/print and highlight it")
        locateButton.clicked.connect(
            lambda _checked=False, c=cluster: self._onItemActivated(
                self._clusterItem(c)
            )
        )
        locateRow.addWidget(locateButton)
        locateRow.addStretch(1)
        locateCol.addLayout(locateRow)
        self.detailLayout.addLayout(locateCol)

        self._addMetricsTable(self.metric_rows(cluster))

        if cluster.reasons:
            heading = QLabel("Reasoning")
            heading.setStyleSheet("font-weight: bold;")
            self.detailLayout.addWidget(heading)
            label = QLabel("\n".join(f"- {reason}" for reason in cluster.reasons))
            label.setWordWrap(True)
            self.detailLayout.addWidget(label)

        items = [
            self._makeEvidenceItem(evidence, cluster) for evidence in cluster.evidence
        ]
        if items:
            self._addSectionHeading("Evidence images")
            self._addEvidenceGrid(items)
        self.detailLayout.addStretch(1)

    def _clusterItem(self, cluster):
        evidence = EvidenceImage(
            kind="cluster",
            label=self.cluster_title(cluster),
            navigationPoint=list(cluster.centroid) if cluster.centroid else None,
        )
        return self._makeEvidenceItem(evidence, cluster)


class BloodstainTab(ForensicTab):
    def report_heading(self):
        return "Bloodstain pattern analysis"

    def overview_heading(self):
        return "Bloodstain pattern overview"

    def cluster_title(self, cluster):
        return f"Stain {cluster.id + 1} - {cluster.label}"

    def metric_rows(self, cluster):
        metrics = cluster.metrics
        rows = self._labelledRows(metrics, [
            ("pointCount", "Measured points", 0),
            ("highlightGaussianCount", "Gaussians highlighted", 0),
            ("length", "Length (scene units)", 3),
            ("width", "Width (scene units)", 3),
            ("thickness", "Thickness (scene units)", 3),
            ("lengthWidthRatio", "Elongation (length/width)", 2),
            ("eccentricity", "Eccentricity", 2),
            ("circularity", "Circularity (hull)", 2),
            ("planarity", "Planarity", 2),
            ("ellipseArea", "Ellipse area (units^2)", 3),
            ("hullArea", "Hull area (units^2)", 3),
            ("angleOfImpactDegrees", "Angle of impact (deg)", 0),
            ("nearbyStainCount", "Nearby stains", 0),
            ("surface", "Surface", 3),
            ("redness", "Redness (R - (G+B)/2)", 2),
            ("reddishFraction", "Reddish fraction", 2),
        ])
        colour = metrics.get("meanColourRGB")
        if colour:
            rows.append(("Mean colour RGB", ", ".join(_fmt(v, 2) for v in colour)))
        return rows

    def report_metric_rows(self, report):
        return self._labelledRows(report.metrics, [
            ("patternGroupCount", "Pattern groups", 0),
        ])


class FootprintTab(ForensicTab):
    def report_heading(self):
        return "Footprint analysis"

    def overview_heading(self):
        return "Gait overview"

    def cluster_title(self, cluster):
        index = cluster.id + 1
        order = (self._report.metrics or {}).get("orderedPrintIds") or []
        if cluster.id in order:
            index = int(order.index(cluster.id)) + 1
        return f"Print {index} - footprint"

    def metric_rows(self, cluster):
        metrics = cluster.metrics
        rows = self._labelledRows(metrics, [
            ("pointCount", "Measured points", 0),
            ("highlightGaussianCount", "Gaussians highlighted", 0),
            ("length", "Length (scene units)", 3),
            ("width", "Width (scene units)", 3),
            ("lengthWidthRatio", "Length/width ratio", 2),
            ("heelWidth", "Heel width (scene units)", 3),
            ("midfootWidth", "Midfoot width", 3),
            ("ballWidth", "Ball width (scene units)", 3),
            ("toeEndWidth", "Toe-end width (scene units)", 3),
            ("archIndex", "Arch index (midfoot occupancy)", 2),
            ("archType", "Arch type (indicative)", 3),
            ("lengthRelativeToMedian", "Length vs median print", 2),
            ("sideRelativeToTravel", "Side relative to travel", 3),
            ("planarity", "Planarity", 2),
            ("thickness", "Thickness (scene units)", 3),
            ("surface", "Surface", 3),
        ])
        return rows

    def report_metric_rows(self, report):
        return self._labelledRows(report.metrics, [
            ("printCount", "Prints found", 0),
            ("meanStepLength", "Mean step length (scene units)", 3),
            ("meanStrideLength", "Mean stride length (scene units)", 3),
            ("stepLengthStdDev", "Step length std. dev.", 3),
            ("strideWidthMeanAbsDeviation", "Stride width (mean |lateral dev.|)", 3),
            ("gaitRegularityCv", "Gait regularity (step CV)", 2),
            ("lengthCv", "Print length consistency (CV)", 2),
            ("widthCv", "Print width consistency (CV)", 2),
            ("medianLength", "Median print length (scene units)", 3),
            ("directionOfTravelAzimuthDegrees", "Direction of travel azimuth (deg)", 0),
        ])
