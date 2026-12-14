"""NotationSidebar: the in-viewport panel shown for a clicked point.

It floats over the right edge of a Viewport tab (see Viewport.setOverlayWidget)
and is driven entirely by ViewportArea:

* ``showFor(...)`` for a picked point (optionally backed by an existing
  notation), or ``showNoSurface(...)`` when the click hit no Gaussian;
* Save/Delete talk to the NotationStore handed to showFor (which persists
  to disk on every mutation) and emit ``notationsChanged`` so the owner can
  refresh markers/the notation list;
* related images and the all-notations list hold ProjectItems; clicking one
  emits ``itemActivated(item)`` and the owner calls ``item.select(area)`` -
  ImageItem opens its image tab, NotationItem re-opens its notation. The
  sidebar itself never branches on item type (maximum polymorphism via the
  existing ProjectItem.select() contract).

The sidebar never touches the splat, camera or store-file layout: the owner
resolves those (notations.py) and passes plain results in."""

from pathlib import Path

from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QFrame,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_THUMB_SIZE = QSize(124, 92)


class NotationSidebar(QWidget):
    """Right-docked overlay panel for one splat tab."""

    WIDTH = 308

    notationsChanged = Signal(object)   # NotationStore
    itemActivated = Signal(object)      # ProjectItem (polymorphic .select)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("panel")
        self.setFixedWidth(self.WIDTH)
        self.setStyleSheet("QWidget#panel { border-left: 1px solid #23232a; }")

        # Context set by showFor/showNoSurface; None until first shown.
        self._store = None
        self._notation = None
        self._position = None
        self._gaussianIndex = None
        self._relatedItems = []
        self._notationItems = []
        self._rowsByItemId = {}

        self._buildUi()
        self.hide()

    # ------------------------------------------------------------------- ui

    def _buildUi(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        self.titleLabel = QLabel("Notation")
        self.titleLabel.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.closeButton = QPushButton("✕")
        self.closeButton.setToolTip("Close")
        self.closeButton.clicked.connect(self._hideAndRefocusParent)
        header.addWidget(self.titleLabel, 1)
        header.addWidget(self.closeButton)
        layout.addLayout(header)

        self.detailLabel = QLabel("")
        self.detailLabel.setObjectName("muted")
        self.detailLabel.setWordWrap(True)
        layout.addWidget(self.detailLabel)

        self.positionLabel = QLabel("")
        self.positionLabel.setObjectName("muted")
        self.positionLabel.setWordWrap(True)
        layout.addWidget(self.positionLabel)

        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("Add a notation for this point…")
        self.editor.setFixedHeight(84)
        layout.addWidget(self.editor)

        buttons = QHBoxLayout()
        self.saveButton = QPushButton("Save notation")
        self.saveButton.setObjectName("primary")
        self.saveButton.clicked.connect(self._onSaveClicked)
        self.deleteButton = QPushButton("Delete")
        self.deleteButton.clicked.connect(self._onDeleteClicked)
        buttons.addWidget(self.saveButton)
        buttons.addWidget(self.deleteButton)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.statusLabel = QLabel("")
        self.statusLabel.setObjectName("muted")
        self.statusLabel.setWordWrap(True)
        layout.addWidget(self.statusLabel)

        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(separator)

        layout.addWidget(QLabel("Related images"))

        self.relatedList = QListWidget()
        self.relatedList.setViewMode(QListWidget.ViewMode.IconMode)
        self.relatedList.setIconSize(_THUMB_SIZE)
        self.relatedList.setMovement(QListWidget.Movement.Static)
        self.relatedList.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.relatedList.setSpacing(6)
        self.relatedList.setUniformItemSizes(True)
        self.relatedList.itemClicked.connect(self._onRelatedClicked)
        layout.addWidget(self.relatedList, 1)

        layout.addWidget(QLabel("All notations in this scene"))

        self.notationList = QListWidget()
        self.notationList.setFixedHeight(128)
        self.notationList.itemClicked.connect(self._onNotationClicked)
        layout.addWidget(self.notationList)

    # ------------------------------------------------------------- population

    def showFor(self, position, gaussianIndex, store, notation=None,
                relatedItems=(), detail=""):
        """Present one picked point: its notation (new or existing), the
        related-image ProjectItems and (via setNotationItems) every
        notation in the scene."""
        self._store = store
        self._notation = notation
        self._position = position
        self._gaussianIndex = gaussianIndex

        self.titleLabel.setText("Notation" if notation is None else "Notation — saved")
        self.detailLabel.setText(detail)
        self.detailLabel.setVisible(bool(detail))
        if position is not None:
            x, y, z = (float(position[0]), float(position[1]), float(position[2]))
            where = f"X {x:.3f}   Y {y:.3f}   Z {z:.3f}"
            if gaussianIndex is not None:
                where += f"\nGaussian #{gaussianIndex}"
            self.positionLabel.setText(where)
        else:
            self.positionLabel.setText("")

        self.editor.setPlainText(notation.text if notation is not None else "")
        self.saveButton.setText("Update notation" if notation is not None else "Save notation")
        self.deleteButton.setVisible(notation is not None)
        self.editor.setVisible(True)
        self.saveButton.setVisible(True)
        self.statusLabel.setText(self._storeStatusText())
        self.statusLabel.setVisible(True)

        self._populateRelated(list(relatedItems))
        self.show()
        self.raise_()
        self.editor.setFocus()

    def showNoSurface(self, detail="No Gaussian at this pixel — click on the scene itself."):
        """Clicked empty space: say so, offer no editor."""
        self._store = None
        self._notation = None
        self._position = None
        self._gaussianIndex = None
        self.titleLabel.setText("No surface here")
        self.detailLabel.setText(detail)
        self.detailLabel.setVisible(True)
        self.positionLabel.setText("")
        self.editor.setVisible(False)
        self.saveButton.setVisible(False)
        self.deleteButton.setVisible(False)
        self.statusLabel.setVisible(False)
        self.relatedList.clear()
        self._relatedItems = []
        self.show()
        self.raise_()

    def setNotationItems(self, items, selectedNotationId=None):
        """Rebuild the all-notations list from NotationItems (owner-built,
        so the sidebar never needs the splat or the store layout)."""
        self._notationItems = list(items)
        self._rowsByItemId = {}
        self.notationList.clear()
        for row, item in enumerate(self._notationItems):
            entry = QListWidgetItem(item.name)
            entry.setToolTip(item.toolTip(0))
            self.notationList.addItem(entry)
            self._rowsByItemId[row] = item
            if selectedNotationId is not None and getattr(item, "notation", None) is not None \
                    and item.notation.id == selectedNotationId:
                self.notationList.setCurrentRow(row)

    # ------------------------------------------------------------ save/delete

    def _hideAndRefocusParent(self):
        self.hide()
        self._refocusParent()

    def _refocusParent(self):
        parent = self.parentWidget()
        if parent is not None and hasattr(parent, "setFocus"):
            parent.setFocus()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self._hideAndRefocusParent()
        else:
            super().keyPressEvent(event)

    def _storeStatusText(self):
        if self._store is None:
            return ""
        path = getattr(self._store, "path", None)
        if path is None:
            return "No file to save to for this scene — changes last only this session."
        return f"Saved to {Path(path).name} next to the scene file."

    def _onSaveClicked(self):
        if self._store is None or self._position is None:
            return
        text = self.editor.toPlainText().strip()
        if not text:
            self.statusLabel.setText("Type a notation first.")
            self.statusLabel.setVisible(True)
            return
        if self._notation is not None and self._store.get(self._notation.id) is not None:
            notation = self._store.update(self._notation.id, text)
        else:
            notation = self._store.add(text, self._position, self._gaussianIndex)
        self._notation = notation
        self.titleLabel.setText("Notation — saved")
        self.saveButton.setText("Update notation")
        self.deleteButton.setVisible(True)
        self.statusLabel.setText(f"Saved. {self._storeStatusText()}")
        self.statusLabel.setVisible(True)
        self.notationsChanged.emit(self._store)
        # Hand the keyboard back to the viewport (WASD navigation).
        self._refocusParent()

    def _onDeleteClicked(self):
        if self._store is None or self._notation is None:
            return
        self._store.remove(self._notation.id)
        self._notation = None
        self.editor.clear()
        self.titleLabel.setText("Notation")
        self.saveButton.setText("Save notation")
        self.deleteButton.setVisible(False)
        self.statusLabel.setText("Notation deleted.")
        self.statusLabel.setVisible(True)
        self.notationsChanged.emit(self._store)
        self._refocusParent()

    # -------------------------------------------------------------- item lists

    def _populateRelated(self, items):
        self._relatedItems = list(items)
        self.relatedList.clear()
        for item in self._relatedItems:
            entry = QListWidgetItem(item.name)
            path = getattr(item, "path", None)
            if path is not None:
                pixmap = QPixmap(str(path))
                if not pixmap.isNull():
                    entry.setIcon(
                        pixmap.scaled(
                            _THUMB_SIZE, Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
            entry.setToolTip(str(path) if path is not None else item.name)
            self.relatedList.addItem(entry)

    def _onRelatedClicked(self, entry):
        row = self.relatedList.row(entry)
        if 0 <= row < len(self._relatedItems):
            self.itemActivated.emit(self._relatedItems[row])

    def _onNotationClicked(self, entry):
        item = self._rowsByItemId.get(self.notationList.row(entry))
        if item is not None:
            self.itemActivated.emit(item)
