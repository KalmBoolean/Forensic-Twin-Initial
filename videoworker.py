import traceback

from PySide6.QtCore import QRunnable, QObject, Signal

from videoconvert import TARGET_VIDEO_FRAMES, extract_frames


class VideoConvertWorkerSignals(QObject):
    statusChanged = Signal(str)
    progressChanged = Signal(int, int)  # (frames done, frames planned)
    finished = Signal(str, object)      # (output dir, [frame Path, ...])
    failed = Signal(str, str)


class VideoConvertWorker(QRunnable):
    """Runs videoconvert.extract_frames off the UI thread.

    Converts a selected video into the frame images of a new build; on
    success the caller hands the output folder to the normal image build.
    """

    def __init__(self, videoPath, outputDir, maxFrames=TARGET_VIDEO_FRAMES):
        super().__init__()
        self.videoPath = videoPath
        self.outputDir = outputDir
        self.maxFrames = maxFrames
        self.signals = VideoConvertWorkerSignals()

    def run(self):
        try:
            self.signals.statusChanged.emit("Extracting frames from video...")

            def progress(done, total):
                self.signals.progressChanged.emit(done, total)

            frames = extract_frames(
                self.videoPath,
                self.outputDir,
                max_frames=self.maxFrames,
                on_progress=progress,
            )

            if not frames:
                raise ValueError(
                    f"No frames could be extracted from video: {self.videoPath}"
                )

            self.signals.statusChanged.emit(
                f"Extracted {len(frames)} frames from video"
            )
            self.signals.finished.emit(str(self.outputDir), frames)

        except Exception as e:
            tb = traceback.format_exc()
            print("\n========== VIDEO CONVERSION ERROR ==========")
            print(type(e).__name__)
            print(e)
            print(tb)
            print("============================================\n")
            self.signals.failed.emit(str(e), tb)
