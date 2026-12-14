
import traceback

from PySide6.QtCore import QRunnable, QObject, Signal


class AnalysisWorkerSignals(QObject):
    statusChanged = Signal(str)
    finished = Signal(object, object)   # (reports, splat)
    failed = Signal(str, str)


class AnalysisWorker(QRunnable):
    """Runs forensic_analysis.AnalyseScene off the UI thread.

    Mirrors SegmentationWorker: the Analyse button first segments (existing
    worker), then this worker analyses the resulting records for bloodstain
    and footprint patterns. Reports are AnalyseScene's per-kind results;
    a kind that fails is reported in the status stream, not fatal.
    """

    def __init__(self, splat, records, buildPath=None, plyPath=None):
        super().__init__()
        self.splat = splat
        self.records = records
        self.buildPath = buildPath
        self.plyPath = plyPath
        self.signals = AnalysisWorkerSignals()

    def run(self):
        try:
            from forensic_analysis import AnalyseScene

            def status(message):
                self.signals.statusChanged.emit(message)

            reports, errors = AnalyseScene(
                self.records,
                self.splat,
                buildPath=self.buildPath,
                plyPath=self.plyPath,
                onStatus=status,
            )
            for kind, message in errors:
                status(f"{kind} analysis failed ({message}); other results kept")
            if not reports and errors:
                raise RuntimeError(errors[0][1])
            self.signals.finished.emit(reports, self.splat)

        except Exception as e:
            tb = traceback.format_exc()
            print("\n========== FORENSIC ANALYSIS ERROR ==========")
            print(type(e).__name__)
            print(e)
            print(tb)
            print("==============================================\n")
            self.signals.failed.emit(str(e), tb)
