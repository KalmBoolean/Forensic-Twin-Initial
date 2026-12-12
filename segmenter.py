
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


class SamSegmenter:
    def __init__(self, modelId="facebook/sam2.1-hiera-tiny", device="auto", maxSide=1024, pointsPerBatch=8, predIouThreshold=0.8, stabilityThreshold=0.88, minArea=100, maxMasks=0, dedupIou=0.9):
        self.modelId = modelId
        # Model actually loaded (falls back to SAM1 when this transformers
        # build has no SAM2 support - see Load()).
        self.modelIdUsed = None
        # Automatic mask generation returns many near-identical nested
        # masks; drop a mask whose IoU with a higher-scored kept mask is
        # >= dedupIou (genuine part/whole pairs score far below this).
        self.dedupIou = dedupIou
        self.device = 0 if device == "auto" and torch.cuda.is_available() else -1 if device == "auto" or device == "cpu" else 0
        self.maxSide = maxSide
        self.pointsPerBatch = pointsPerBatch
        self.predIouThreshold = predIouThreshold
        self.stabilityThreshold = stabilityThreshold
        self.minArea = minArea
        self.maxMasks = maxMasks
        self.generator = None

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        if device not in ("auto", "cuda", "cpu"):
            raise ValueError("Invalid device.")

    def Load(self):
        if self.generator is None:
            import transformers
            from transformers import pipeline

            modelDtype = torch.float16 if self.device >= 0 else torch.float32

            candidates = [self.modelId]
            # transformers < 4.42 has no SAM2 model class, so
            # facebook/sam2.1-hiera-tiny cannot load there at all
            # (Unrecognized configuration class "sam2"). Fall back to the
            # SAM1 pipeline this transformers version supports; upgrade
            # transformers if you want the SAM2.1 weights used above.
            if "sam2" in self.modelId.lower() and not hasattr(transformers, "Sam2Model"):
                candidates.append("facebook/sam-vit-base")

            lastError = None
            for candidate in candidates:
                try:
                    self.generator = pipeline(
                        "mask-generation",
                        model=candidate,
                        device=self.device,
                        model_kwargs={"torch_dtype": modelDtype}
                    )
                    self.modelIdUsed = candidate
                    if candidate != self.modelId:
                        print(
                            f"WARNING: {self.modelId} unavailable with "
                            f"transformers {transformers.__version__} "
                            f"(no SAM2 support); using {candidate} instead. "
                            "pip install -U transformers to use SAM2.1."
                        )
                    break
                except Exception as error:
                    lastError = error
                    self.generator = None

            if self.generator is None:
                raise lastError

    def SegmentImage(self, image):
        self.Load()

        if isinstance(image, (str, Path)):
            imagePath = Path(image)

            with Image.open(imagePath) as openedImage:
                originalImage = ImageOps.exif_transpose(openedImage).convert("RGB")

            source = str(imagePath)
        else:
            originalImage = ImageOps.exif_transpose(image).convert("RGB")
            source = None

        width, height = originalImage.size
        inferenceImage = originalImage

        if self.maxSide > 0 and max(width, height) > self.maxSide:
            scale = self.maxSide / max(width, height)
            newSize = (round(width * scale), round(height * scale))
            inferenceImage = originalImage.resize(newSize, Image.Resampling.BILINEAR)

        # The pipeline feeds fp32 pixels into fp16 weights (dtype mismatch
        # crash in older transformers); autocast casts per-op instead.
        autocast = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device >= 0 else nullcontext()
        )
        with torch.inference_mode(), autocast:
            result = self.generator(
                inferenceImage,
                points_per_batch=self.pointsPerBatch,
                pred_iou_thresh=self.predIouThreshold,
                stability_score_thresh=self.stabilityThreshold
            )

        rawMasks = result.get("masks", [])
        rawScores = result.get("scores", [])

        if isinstance(rawScores, torch.Tensor):
            rawScores = rawScores.detach().cpu().numpy()

        masks = []
        scores = []

        for index, rawMask in enumerate(rawMasks):
            if isinstance(rawMask, torch.Tensor):
                rawMask = rawMask.detach().cpu().numpy()

            mask = np.asarray(rawMask).squeeze() > 0

            if mask.shape != (height, width):
                maskImage = Image.fromarray(mask.astype(np.uint8) * 255)
                maskImage = maskImage.resize(
                    (width, height),
                    Image.Resampling.NEAREST
                )
                mask = np.asarray(maskImage) > 0

            area = int(mask.sum())

            if area < self.minArea:
                continue
            masks.append(mask)
            scores.append(float(rawScores[index]) if index < len(rawScores) else 1.0)

        order = np.argsort(scores)[::-1]

        if self.dedupIou is not None and self.dedupIou > 0 and len(order) > 1:
            order = self._DedupeMasks(masks, order)

        if self.maxMasks > 0:
            order = order[:self.maxMasks]

        if len(order):
            masks = np.stack([masks[index] for index in order])
        else:
            masks = np.zeros((0, height, width), dtype=bool)

        scores = np.asarray([scores[index] for index in order], dtype=np.float32)
        areas = masks.reshape(len(masks), -1).sum(axis=1).astype(np.int64)

        return {
            "masks": masks,
            "scores": scores,
            "areas": areas,
            "imageSize": (width, height),
            "source": source
        }

    def _DedupeMasks(self, masks, order):
        """Greedily drop masks that near-duplicate a higher-scored kept
        mask (IoU >= dedupIou, measured on a stride-subsampled grid so a
        full-image pairwise IoU never materialises). Order is preserved."""
        height, width = masks[0].shape
        # ~32k sampled pixels is plenty to tell duplicates from parts.
        step = max(1, int(np.sqrt(height * width / 32768)))
        sampled = np.stack([
            np.asarray(masks[index], dtype=bool)[::step, ::step].reshape(-1)
            for index in order
        ]).astype(np.float32)

        areas = sampled.sum(axis=1)
        intersections = sampled @ sampled.T

        kept = []
        for position in range(len(order)):
            duplicate = False
            for keptPosition in kept:
                union = areas[position] + areas[keptPosition] - intersections[position, keptPosition]
                if union > 0 and intersections[position, keptPosition] / union >= self.dedupIou:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(position)

        return order[kept]
