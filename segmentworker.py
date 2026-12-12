
import traceback

from PySide6.QtCore import QRunnable, QObject, Signal


class SegmentationWorkerSignals(QObject):
    statusChanged = Signal(str)
    finished = Signal(object, object)   # (records, splat)
    failed = Signal(str, str)


class SegmentationWorker(QRunnable):
    """Runs semantic_segmentation.SegmentScene off the UI thread.

    A previously computed sidecar next to the PLY (or segments already
    attached to the splat) is reused instead of re-running SAM/CLIP.
    """

    def __init__(self, splat, buildPath=None, plyPath=None, **options):
        super().__init__()
        self.splat = splat
        self.buildPath = buildPath
        self.plyPath = plyPath
        self.options = options
        self.signals = SegmentationWorkerSignals()

    def run(self):
        try:
            from semantic_segmentation import SegmentScene, TryLoadCachedSegments

            def status(message):
                self.signals.statusChanged.emit(message)

            cached = None
            try:
                cached = TryLoadCachedSegments(
                    self.splat, buildPath=self.buildPath, plyPath=self.plyPath
                )
            except Exception as error:
                print(f"WARNING: cached semantics check failed ({error})")
            if cached:
                status("Loaded cached scene objects from disk")
                self.signals.finished.emit(cached, self.splat)
                return

            records = SegmentScene(
                self.splat,
                buildPath=self.buildPath,
                plyPath=self.plyPath,
                onStatus=status,
                **self.options,
            )
            self.signals.finished.emit(records, self.splat)

        except Exception as e:
            tb = traceback.format_exc()
            print("\n========== SEGMENTATION ERROR ==========")
            print(type(e).__name__)
            print(e)
            print(tb)
            print("=========================================\n")
            self.signals.failed.emit(str(e), tb)
