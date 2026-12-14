
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLineEdit,
    QPushButton,
    QLabel,
    QSlider,
    QTreeWidget
)
from PySide6.QtWidgets import QTreeWidgetItem

from App_Elements.segmentitems import SegmentItem

class RightPanel(QWidget):
    def __init__(self, parent=None, viewport=None, on_segment=None):
        super().__init__(parent)

        # ViewportArea items navigate/highlight in (their select() takes it);
        # on_segment is the segmentation button's callback (SceneBuilder).
        self.viewport = viewport
        self.on_segment = on_segment
        self.sceneCategory = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        self.searchBar = QLineEdit()
        self.searchBar.setPlaceholderText("Search scene objects...")

        self.segmentButton = QPushButton("Analyse Scene")
        self.segmentButton.setToolTip(
            "Segment the open Gaussian scene, then run bloodstain pattern "
            "and footprint analysis on it (reports appear in the project "
            "tree's Analysis folder)."
        )
        self.segmentButton.clicked.connect(self._OnSegmentClicked)

        self.confidenceLabel = QLabel("Min confidence: 0%")
        self.confidenceSlider = QSlider(Qt.Orientation.Horizontal)
        self.confidenceSlider.setRange(0, 100)
        self.confidenceSlider.setValue(0)
        self.confidenceSlider.valueChanged.connect(self._OnConfidenceChanged)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)

        layout.addWidget(self.searchBar)
        layout.addWidget(self.segmentButton)
        layout.addWidget(self.confidenceLabel)
        layout.addWidget(self.confidenceSlider)
        layout.addWidget(self.tree)

        self.searchBar.textChanged.connect(self.FilterTree)
        self.tree.itemDoubleClicked.connect(self.OnItemDoubleClicked)
        self.tree.itemClicked.connect(self.OnItemClicked)

    def AddCategory(self, name, parent=None):

        category = QTreeWidgetItem([name])

        if parent is None:
            self.tree.addTopLevelItem(category)
        else:
            parent.addChild(category)

        return category

    def AddProjectItem(self, projectItem, parent):
        parent.addChild(projectItem)

    def _OnSegmentClicked(self):
        if callable(self.on_segment):
            self.on_segment()

    def setSegmentEnabled(self, enabled):
        self.segmentButton.setEnabled(enabled)

    def _OnConfidenceChanged(self, value):
        self.confidenceLabel.setText(f"Min confidence: {value}%")
        self.FilterTree(self.searchBar.text())

    def _ConfidenceThreshold(self):
        slider = getattr(self, "confidenceSlider", None)
        return (slider.value() / 100.0) if slider is not None else 0.0

    def _SelectItem(self, item):
        if not hasattr(item, "select"):
            return
        # ProjectItem.select() takes the ViewportArea (older items were
        # called with no argument here and silently did nothing useful).
        try:
            item.select(self.viewport)
        except TypeError:
            item.select()

    def OnItemClicked(self, item, column=0):
        if isinstance(item, SegmentItem):
            self._SelectItem(item)

    def OnItemDoubleClicked(self, item, column=0):
        self._SelectItem(item)

    def PopulateSegments(self, records, splat):
        self.ClearSegments()

        category = self.AddCategory("Scene Objects")

        # Records may form a part/whole forest (parentId/childrenIds);
        # nest children under their parent item. Records without parent
        # info (older sidecars) are simply top-level.
        items = {}
        for position, record in enumerate(records):
            key = record.get("id", position)
            items[key] = SegmentItem(record, splat, parent=None)

        roots = []
        for position, record in enumerate(records):
            key = record.get("id", position)
            item = items[key]
            parentId = record.get("parentId")
            parentItem = items.get(parentId) if parentId is not None else None
            if parentItem is not None and parentItem is not item:
                parentItem.addChild(item)
                if isinstance(parentItem, SegmentItem):
                    parentItem.children.append(item)
            else:
                category.addChild(item)
                roots.append(item)

        category.setExpanded(True)
        for root in roots:
            root.setExpanded(True)
        self.sceneCategory = category
        self.FilterTree(self.searchBar.text())

    def ClearSegments(self):
        if self.sceneCategory is not None:
            index = self.tree.indexOfTopLevelItem(self.sceneCategory)
            if index >= 0:
                self.tree.takeTopLevelItem(index)
            self.sceneCategory = None

    def FilterTree(self, text):
        text = text.lower().strip()
        threshold = self._ConfidenceThreshold()

        def FilterItem(item):
            childMatches = False

            for i in range(item.childCount()):
                if FilterItem(item.child(i)):
                    childMatches = True

            ownMatch = text in item.text(0).lower()
            if ownMatch and threshold > 0 and isinstance(item, SegmentItem):
                # Records without confidence (older/hand-made) always pass;
                # ancestors of a passing descendant stay visible via
                # childMatches even if they are below the threshold.
                confidence = item.record.get("confidence")
                if confidence is not None and confidence < threshold:
                    ownMatch = False
            visible = ownMatch or childMatches

            item.setHidden(not visible)

            if text and childMatches:
                item.setExpanded(True)

            return visible

        for i in range(self.tree.topLevelItemCount()):
            FilterItem(self.tree.topLevelItem(i))
