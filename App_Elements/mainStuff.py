
import os
from pathlib import Path

os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QLabel,
    QFileDialog,
    QSplitter,
    QProgressBar,
    QMessageBox,
    QInputDialog
)
import shutil
from .projectitems import *

from abstractors.workers import BuildWorker
from segmentworker import SegmentationWorker
from analysisworker import AnalysisWorker
from .analysisitems import AddAnalysisFolder, UpsertAnalysisItems
from videoconvert import VIDEO_FILE_FILTER
from videoworker import VideoConvertWorker
from .leftpanel import LeftPanel
from .viewportarea import ViewportArea
from .rightpanel import RightPanel
class SceneBuilder(QWidget):

    imageExtensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    threadpool = QThreadPool()

    def __init__(self, workspacePath,parent=None):
        super().__init__(parent)
        self.workspace_path = workspacePath
        self.buildPath = None
        self.worker = None
        self.viewportArea = ViewportArea()

        self.leftPanel = LeftPanel(
            viewport=self.viewportArea,
            on_new_build=self.CreateBuild,
            threadpool=self.threadpool,
            update_status=self.BuildStartUIStuff,
            build_failed=self.onBuildFailed,
            build_finished=self.onBuildFinished
        )
        self.rightPanel = RightPanel(
            viewport=self.viewportArea,
            on_segment=self.StartSegmentation
        )
        self.gaussianSplat = None
        self.segmentWorker = None
        self.analysisWorker = None
        self._analysisBuildPath = None
        self.videoWorker = None
        self._segmenting = False
        # Bumped whenever a new build starts, so a segmentation result
        # from the previous scene is recognised as stale on arrival.
        self._segmentEpoch = 0
        self._segmentForEpoch = 0
        self.buildUi()

    def buildUi(self):
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.leftPanel)
        splitter.addWidget(self.viewportArea)
        splitter.addWidget(self.rightPanel)
        splitter.setSizes([250, 600,250])

        layout.addWidget(splitter,1)

        self.statusLabel = QLabel("Ready")

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()

        layout.addWidget(self.statusLabel)
        layout.addWidget(self.progress)

    def selectImages(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Image Folder"
        )

        if not folder:
            return

        imagePath = Path(folder)
        imageList = []

        images = sorted(
            p for p in imagePath.iterdir()
            if p.suffix.lower() in self.imageExtensions
        )

        for image in images:
            imageList.append(image)

        return imageList,imagePath

    def selectVideo(self):
        file, _filter = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            VIDEO_FILE_FILTER
        )

        if not file:
            return None

        return Path(file)

    def buildScene(self,imagePath):
        if imagePath is None:
            QMessageBox.warning(
                self,
                "No Images",
                "Select an image folder first."
            )
            return

        self.BuildStartUIStuff("Starting Build...")

        self.worker = BuildWorker(imagePath)

        self.worker.signals.statusChanged.connect(
            self.BuildStartUIStuff
        )

        self.worker.signals.finished.connect(
            self.onBuildFinished
        )

        self.worker.signals.failed.connect(
            self.onBuildFailed
        )

        self.threadpool.start(self.worker)

    def BuildStartUIStuff(self,txt):
        self.leftPanel.new_build_button.setEnabled(False)
        self._segmentEpoch = getattr(self, "_segmentEpoch", 0) + 1
        self.rightPanel.ClearSegments()
        if getattr(self, "gaussianSplat", None) is not None:
            try:
                from semantic_segmentation import ClearHighlight
                ClearHighlight(self.gaussianSplat)
            except Exception:
                pass
        self.progress.show()
        self.statusLabel.setText(txt)
        
    def onBuildFinished(self, gaussianSplat):
        self.gaussianSplat = gaussianSplat

        try:

            # buildPath is only set by CreateBuild(); builds selected from the
            # workspace tree (FolderBuildWorker) never set it (and it would be
            # stale for a second build). Both workers train <build>/images, so
            # derive the build root from the finished splat instead.
            if getattr(self.gaussianSplat, "imgPath", None):
                self.buildPath = Path(self.gaussianSplat.imgPath).parent

            self.GetProjectItems(self.buildPath)

            self.viewportArea.show_splat(
                self.gaussianSplat, "Gaussian Splat"
            )

            self.statusLabel.setText("Gaussian scene ready")

            # Segment automatically after a build; failures here must not
            # fail the build itself (handled in StartSegmentation).
            self.StartSegmentation(auto=True)

        except Exception as e:
            QMessageBox.critical(self, "Build Failed", str(e))

        finally:
            self.leftPanel.new_build_button.setEnabled(True)
            if not getattr(self, "_segmenting", False):
                self.progress.hide()

    def onBuildFailed(self, message, tb):
        self.statusLabel.setText("Build failed")

        QMessageBox.critical(
            self,
            "Build Failed",
            f"{message}\n\nSee console for full traceback."
        )

        self.leftPanel.new_build_button.setEnabled(True)
        self.progress.hide()


    # ---------------------------------------------------- segmentation

    def _CurrentSplatAndBuild(self):
        # The splat in the currently-viewed tab wins (this is the PLY
        # opened from the project tree); fall back to the last built scene.
        builtSplat = getattr(self, "gaussianSplat", None)
        splat = None
        widget = self.viewportArea.tabs.currentWidget() \
            if hasattr(self.viewportArea, "tabs") else None
        if widget is not None and getattr(widget, "splats", None) is not None:
            splat = widget.splats
        if splat is None:
            splat = builtSplat

        # self.buildPath only describes the built scene; never apply it
        # to a different (e.g. tree-opened PLY) splat.
        buildPath = getattr(self, "buildPath", None) \
            if splat is builtSplat else None
        plyPath = getattr(splat, "plyPath", None) if splat is not None else None

        if plyPath is not None:
            plyPath = Path(plyPath)
            try:
                from semantic_segmentation import DeriveBuildPath
                derived = DeriveBuildPath(plyPath)
            except Exception:
                derived = None
            # The PLY's own location is authoritative when it resolves;
            # a tracked buildPath may belong to an earlier scene.
            if derived is not None:
                buildPath = derived
        if buildPath is None and splat is not None \
                and getattr(splat, "imgPath", None):
            buildPath = Path(splat.imgPath).parent
        if plyPath is None and buildPath is not None:
            candidate = Path(buildPath) / "output" / "gsplat.ply"
            if candidate.exists():
                plyPath = candidate
        return splat, buildPath, plyPath

    def StartSegmentation(self, auto=False):
        if getattr(self, "_segmenting", False):
            return

        splat, buildPath, plyPath = self._CurrentSplatAndBuild()
        if splat is None:
            if not auto:
                QMessageBox.warning(
                    self, "No Scene",
                    "Build or open a Gaussian scene first, then analyse it."
                )
            return

        self._segmenting = True
        self._segmentForEpoch = getattr(self, "_segmentEpoch", 0)
        # Image-based forensic analysis needs segmentation's mask hand-off.
        # If neither the in-memory hand-off nor the forensic mask sidecar
        # exists yet (e.g. semantics cached by an older run), force one
        # fresh segmentation pass to produce it; afterwards the sidecar
        # makes cached runs image-based too.
        forceResegment = not getattr(splat, "forensicObservations", None)
        if forceResegment and plyPath is not None:
            try:
                from forensic_analysis import _ObservationsSidecarPaths
                if _ObservationsSidecarPaths(plyPath)[0].exists():
                    forceResegment = False
            except Exception:
                pass
        self.segmentWorker = SegmentationWorker(
            splat, buildPath=buildPath, plyPath=plyPath,
            forceResegment=forceResegment,
        )
        self.segmentWorker.signals.statusChanged.connect(
            self._OnSegmentStatus
        )
        self.segmentWorker.signals.finished.connect(
            self._OnSegmentationFinished
        )
        self.segmentWorker.signals.failed.connect(
            self._OnSegmentationFailed
        )
        self.rightPanel.setSegmentEnabled(False)
        self.progress.show()
        self.statusLabel.setText("Analysing scene (segmenting)...")
        self.threadpool.start(self.segmentWorker)

    def _OnSegmentStatus(self, txt):
        self.statusLabel.setText(txt)

    def _EndSegmentationUI(self):
        self._segmenting = False
        self.segmentWorker = None
        self.analysisWorker = None
        self.rightPanel.setSegmentEnabled(True)
        self.progress.hide()

    def _OnSegmentationFinished(self, records, splat):
        # A new build may have started while this ran; only populate the
        # search tree when the result belongs to the current scene. (A
        # tree-opened PLY legitimately differs from the last built splat,
        # so staleness is tracked by build epoch, not object identity.)
        if getattr(self, "_segmentForEpoch", 0) != getattr(self, "_segmentEpoch", 0):
            self._EndSegmentationUI()
            self.statusLabel.setText("Segmentation finished for a previous scene")
            return
        self.gaussianSplat = splat
        self.rightPanel.PopulateSegments(records, splat)
        self.statusLabel.setText(
            f"Found {len(records)} scene objects - search above"
            if records else "No scene objects found"
        )
        # Stage 2 of Analyse: forensic pattern analysis of these segments.
        # _segmenting stays true (button disabled, progress up) across both
        # stages; if analysis cannot start, end the busy state now.
        if not self._StartAnalysis(records, splat):
            self._EndSegmentationUI()

    # ---------------------------------------------------- forensic analysis

    def _AnalysisTarget(self, splat):
        """(buildPath, plyPath) for the *segmented* splat specifically -
        records' Gaussian indices belong to it, even if the user switched
        viewport tabs while segmentation ran."""
        buildPath = None
        plyPath = getattr(splat, "plyPath", None) if splat is not None else None
        if plyPath is not None:
            plyPath = Path(plyPath)
            try:
                from semantic_segmentation import DeriveBuildPath
                buildPath = DeriveBuildPath(plyPath)
            except Exception:
                buildPath = None
        if buildPath is None and splat is not None \
                and getattr(splat, "imgPath", None):
            buildPath = Path(splat.imgPath).parent
        if buildPath is None and splat is not None:
            try:
                from notations import BuildPathForSplat
                buildPath = BuildPathForSplat(splat)
            except Exception:
                buildPath = None
        if plyPath is None and buildPath is not None:
            candidate = Path(buildPath) / "output" / "gsplat.ply"
            if candidate.exists():
                plyPath = candidate
        return buildPath, plyPath

    def _StartAnalysis(self, records, splat):
        if splat is None:
            return False
        buildPath, plyPath = self._AnalysisTarget(splat)
        self._analysisBuildPath = buildPath
        self.analysisWorker = AnalysisWorker(
            splat, records, buildPath=buildPath, plyPath=plyPath
        )
        self.analysisWorker.signals.statusChanged.connect(self._OnSegmentStatus)
        self.analysisWorker.signals.finished.connect(self._OnAnalysisFinished)
        self.analysisWorker.signals.failed.connect(self._OnAnalysisFailed)
        self.rightPanel.setSegmentEnabled(False)
        self.progress.show()
        self.statusLabel.setText(
            "Segmentation done - analysing bloodstains and footprints..."
        )
        self.threadpool.start(self.analysisWorker)
        return True

    def _OnAnalysisFinished(self, reports, splat):
        stale = getattr(self, "_segmentForEpoch", 0) != getattr(self, "_segmentEpoch", 0)
        buildPath = getattr(self, "_analysisBuildPath", None)
        self._EndSegmentationUI()
        if stale:
            self.statusLabel.setText("Analysis finished for a previous scene")
            return
        # Reports are per-kind objects; the tree upsert and the status line
        # are kind-agnostic (each report summarises itself).
        try:
            UpsertAnalysisItems(self.leftPanel, buildPath, reports, splat=splat)
        except Exception as error:
            print(f"WARNING: could not add analysis items to the project tree ({error})")
        summary = ", ".join(report.summary_line() for report in reports or [])
        self.statusLabel.setText(
            f"Analysis complete: {summary} - see the Analysis folder in the project tree"
            if summary else "Analysis complete"
        )

    def _OnAnalysisFailed(self, message, tb):
        self._EndSegmentationUI()
        self.statusLabel.setText("Forensic analysis failed")
        print(tb)
        QMessageBox.warning(
            self, "Analysis Failed",
            f"{message}\n\nSegmentation results are unaffected; the "
            "bloodstain/footprint reports were not written. "
            "See console for the full traceback."
        )

    def _OnSegmentationFailed(self, message, tb):
        self._EndSegmentationUI()
        self.statusLabel.setText("Segmentation failed")
        print(tb)
        QMessageBox.warning(
            self, "Segmentation Failed",
            f"{message}\n\nThe Gaussian scene is unaffected. "
            "See console for the full traceback."
        )

    def LoadWorkspace(self):
        self.leftPanel.clear_project()
        self.rightPanel.ClearSegments()

        workspace_path = Path(self.workspace_path)

        for item_path in sorted(workspace_path.iterdir()):
            if item_path.is_dir():
                self.GetProjectItems(item_path)


    def GetProjectItems(self, build_path):

        build_item = FolderItem(
            build_path.name,
            build_path,
            self.leftPanel.root
        )

        images_path = build_path / "images"
        output_path = build_path / "output"

        images_folder = FolderItem(
            "Images", images_path, build_item
        )

        output_folder = FolderItem(
            "Output", output_path, build_item
        )

        if images_path.exists():
            for path in sorted(images_path.iterdir()):
                if path.suffix.lower() in self.imageExtensions:
                    ImageItem(path, images_folder)

        if output_path.exists():
            for path in sorted(output_path.glob("*.ply")):
                PlyItem(path, output_folder)

        # Forensic reports from a previous Analyse run (bloodstains /
        # footprints sidecars next to the PLY) appear as project items;
        # discovery is kind-agnostic (see analysisitems.AddAnalysisFolder).
        try:
            AddAnalysisFolder(
                build_item, build_path,
                splat=getattr(self, "gaussianSplat", None),
            )
        except Exception as error:
            print(f"WARNING: could not load analysis items for {build_path} ({error})")

        build_item.setExpanded(True)
        images_folder.setExpanded(True)
        output_folder.setExpanded(True)

        return build_item


    def CreateBuild(self):
        name, ok = QInputDialog.getText(
            self, "New Build", "Enter build name:"
        )

        if not ok or not name.strip():
            return

        name = name.strip()

        if any(c in name for c in '<>:"/\\|?*'):
            QMessageBox.warning(self, "Invalid Name", "Invalid build name.")
            return

        build_path = Path(self.workspace_path) / name

        if build_path.exists():
            QMessageBox.warning(self, "Build Exists", "Build already exists.")
            return

        source, ok = QInputDialog.getItem(
            self, "New Build", "Select source:",
            ["Image folder", "Video file"], editable=False
        )

        if not ok:
            return

        if source == "Video file":
            videoPath = self.selectVideo()

            if not videoPath:
                return

            self._startVideoBuild(build_path, videoPath)
            return

        selected = self.selectImages()

        if not selected:
            return

        images, imagePath = selected

        if not images:
            QMessageBox.warning(self, "No Images", "No supported images found.")
            return

        try:
            self.buildPath = build_path
            self.outputPath = build_path / "output"

            images_path = build_path / "images"

            images_path.mkdir(parents=True)
            self.outputPath.mkdir()

            for image in images:
                shutil.copy2(image, images_path / image.name)

            self.buildScene(images_path)

        except Exception as e:
            if build_path.exists():
                shutil.rmtree(build_path)

            QMessageBox.critical(self, "Build Creation Failed", str(e))

    # ---------------------------------------------------- video -> frames

    def _startVideoBuild(self, build_path, videoPath):
        # Create the build layout up front (same as the image-folder flow);
        # frames are extracted straight into build_path/images by the worker,
        # then the normal build runs on that folder.
        try:
            self.buildPath = build_path
            self.outputPath = build_path / "output"

            images_path = build_path / "images"

            images_path.mkdir(parents=True)
            self.outputPath.mkdir()

        except Exception as e:
            if build_path.exists():
                shutil.rmtree(build_path, ignore_errors=True)

            QMessageBox.critical(self, "Build Creation Failed", str(e))
            return

        self.leftPanel.new_build_button.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.statusLabel.setText("Extracting frames from video...")

        self.videoWorker = VideoConvertWorker(videoPath, images_path)

        self.videoWorker.signals.statusChanged.connect(
            self._onVideoConversionStatus
        )
        self.videoWorker.signals.progressChanged.connect(
            self._onVideoConversionProgress
        )
        self.videoWorker.signals.finished.connect(
            self._onVideoConversionFinished
        )
        self.videoWorker.signals.failed.connect(
            self._onVideoConversionFailed
        )

        self.threadpool.start(self.videoWorker)

    def _onVideoConversionStatus(self, txt):
        self.statusLabel.setText(txt)

    def _onVideoConversionProgress(self, done, total):
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        self.statusLabel.setText(
            f"Extracting frames from video... {done}/{total}"
        )

    def _onVideoConversionFinished(self, images_dir, frames):
        self.videoWorker = None
        # Back to the indeterminate bar used by the build itself.
        self.progress.setRange(0, 0)
        self.progress.setValue(0)

        if not frames:
            self._onVideoConversionFailed(
                "No frames could be extracted from the video.", ""
            )
            return

        self.buildScene(Path(images_dir))

    def _onVideoConversionFailed(self, message, tb):
        self.videoWorker = None
        self.statusLabel.setText("Video conversion failed")

        if self.buildPath and Path(self.buildPath).exists():
            shutil.rmtree(self.buildPath, ignore_errors=True)
        self.buildPath = None

        QMessageBox.critical(
            self,
            "Video Conversion Failed",
            f"{message}\n\nSee console for full traceback."
        )

        self.leftPanel.new_build_button.setEnabled(True)
        self.progress.setRange(0, 0)
        self.progress.hide()

    def SetWorkspacePath(self,path):
        self.workspace_path = path
        self.LoadWorkspace()
