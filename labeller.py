
"""Zero-shot segment naming with CLIP.

DINOv2 (dino.py) produces image-only embeddings - it has no text encoder,
so a DINO feature can never be compared against a word. That gap is filled
here with CLIP: each segment is shown to CLIP's *image* encoder as a masked
crop, and the resulting embedding is scored against CLIP *text* embeddings
of a vocabulary of object names ("a photo of a chair", ...). The best word
is the segment's label.

SigLIP would also work (and is stronger zero-shot), but CLIP is used
because it is already supported by the transformers version in
requirements2.txt. The default is openai/clip-vit-large-patch14 (far
better zero-shot than base-patch32, which is the automatic fallback when
the large model cannot be downloaded or loaded), with prompt ensembling
over a few templates. Naming quality depends heavily on the crop: each
segment is embedded both as a blurred-background masked crop and as a
plain context crop, and the two are averaged (see EmbedMaskedSamples).
"""

from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps


# Object vocabulary for zero-shot naming (COCO-80 plus common indoor /
# outdoor / nature / vehicle names, deduplicated, singular nouns so the
# results read well as searchable scene-object names).
DEFAULT_VOCAB = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife",
    "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
    "building", "house", "tree", "grass", "road", "sidewalk", "sky",
    "cloud", "mountain", "rock", "river", "lake", "ocean", "sea", "beach",
    "bridge", "tower", "fence", "wall", "door", "window", "stairs",
    "floor", "ceiling", "lamp", "cabinet", "shelf", "desk", "wardrobe",
    "mirror", "curtain", "rug", "picture", "statue", "fountain", "van",
    "wheel", "tire", "helmet", "bag", "box", "pole", "sign", "poster",
    "monitor", "camera", "speaker", "guitar", "piano", "drum", "scooter",
    "ship", "helicopter", "balloon", "tent", "pig", "rabbit", "deer",
    "fox", "duck", "chicken", "fish", "turtle", "snake", "frog", "lion",
    "tiger", "monkey", "key", "lock", "chain", "ladder", "hammer",
    "screwdriver", "wrench", "bucket", "barrel", "crate", "pipe", "cable",
    "wire", "candle", "tool", "machine", "engine",
    "ground", "gravel", "sand", "snow", "ice", "forest", "bush", "flower",
    "leaf", "stone", "brick", "tile", "roof", "chimney", "balcony",
    "staircase", "elevator", "escalator", "traffic cone", "barrier",
    "billboard", "street light", "power line", "antenna", "satellite dish",
    "table", "stool", "sofa", "mattress", "pillow", "blanket", "towel",
    "shower", "bathtub", "faucet", "plant", "flower pot",
    "painting", "photograph", "frame", "calendar", "map",
    "globe", "wallet", "watch", "glasses", "hat", "shoe",
    "boot", "jacket", "shirt", "dress", "toy", "ball", "bat", "racket",
    # Part-level names for hierarchical (part-of) segments:
    "handle", "knob", "headlight", "bumper", "leg", "arm", "neck", "tail",
    "wing", "beak", "eye", "ear", "nose", "mouth", "hair", "branch",
    "trunk", "root", "petal", "button", "zipper", "strap", "sole", "heel",
    "lace", "panel", "lens", "dial", "lever", "switch", "socket",
    "headrest", "armrest", "backrest", "seat cushion", "footrest",
    "spout", "lid", "cap", "plug", "cord",
]


class ClipLabeller:
    """CLIP image/text embeddings for zero-shot word labelling."""

    def __init__(self, modelId="openai/clip-vit-large-patch14", device="auto",
                 vocab=None, templates=("a photo of a {}", "a close-up photo of a {}", "a photo of the {}", "{}")):
        self.modelId = modelId
        # Model actually loaded (falls back to base-patch32 when the large
        # model cannot be fetched/loaded - see Load()).
        self.modelIdUsed = None
        self.vocab = list(dict.fromkeys(vocab or DEFAULT_VOCAB))
        self.templates = tuple(templates)
        self.processor = None
        self.tokenizer = None
        self.imageProcessor = None
        self.model = None
        self.textEmbeddings = None

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device in ("cuda", "cpu"):
            self.device = device
        else:
            raise ValueError("Invalid device.")

        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

    def Load(self):
        if self.model is not None:
            return
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

        # NOTE: CLIPProcessor loads the *fast* tokenizer, whose Rust
        # backend segfaults on this machine's tokenizers build (hard
        # crash, not a catchable exception). The slow tokenizer +
        # separate image processor produce identical inputs.
        candidates = [self.modelId]
        if self.modelId != "openai/clip-vit-base-patch32":
            # The large model is much better zero-shot, but if it cannot
            # be downloaded/loaded (offline machine, small disk) the
            # cached base model still produces usable labels.
            candidates.append("openai/clip-vit-base-patch32")

        modelDtype = (
            torch.float16 if self.device == "cuda" else torch.float32
        )
        lastError = None
        for candidate in candidates:
            try:
                self.tokenizer = CLIPTokenizer.from_pretrained(
                    candidate, use_fast=False
                )
                self.imageProcessor = CLIPImageProcessor.from_pretrained(candidate)
                self.processor = self.imageProcessor
                self.model = CLIPModel.from_pretrained(
                    candidate, torch_dtype=modelDtype
                )
                self.model.to(self.device)
                self.model.eval()

                texts = [
                    template.format(word)
                    for template in self.templates
                    for word in self.vocab
                ]
                inputs = self.tokenizer(
                    text=texts, return_tensors="pt", padding=True, truncation=True
                )
                inputs = {
                    key: value.to(self.device) if torch.is_tensor(value) else value
                    for key, value in inputs.items()
                }
                context = (
                    torch.autocast("cuda", dtype=torch.float16)
                    if self.device == "cuda" else nullcontext()
                )
                with torch.inference_mode(), context:
                    textFeatures = self.model.get_text_features(**inputs)
                textFeatures = F.normalize(textFeatures.float(), dim=-1)
                grouped = textFeatures.reshape(
                    len(self.templates), len(self.vocab), -1
                )
                self.textEmbeddings = F.normalize(
                    grouped.mean(dim=0), dim=-1
                ).cpu()
                self.modelIdUsed = candidate
                if candidate != self.modelId:
                    print(
                        f"WARNING: {self.modelId} unavailable ({lastError}); "
                        f"labelling with {candidate} (weaker zero-shot)."
                    )
                return
            except Exception as error:
                lastError = error
                self.tokenizer = None
                self.imageProcessor = None
                self.processor = None
                self.model = None
                self.textEmbeddings = None
                if self.device == "cuda":
                    torch.cuda.empty_cache()

        raise lastError

    def Unload(self):
        self.processor = None
        self.tokenizer = None
        self.imageProcessor = None
        self.model = None
        self.textEmbeddings = None
        if self.device == "cuda":
            torch.cuda.empty_cache()

    @staticmethod
    def _BBoxCrop(image, mask, padFrac=0.15):
        """(crop array, crop mask) around the mask bbox, or (None, None)."""
        imageArray = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        maskArray = np.asarray(mask).astype(bool)
        if maskArray.shape != imageArray.shape[:2]:
            maskImage = Image.fromarray(maskArray.astype(np.uint8) * 255)
            maskImage = maskImage.resize(
                (imageArray.shape[1], imageArray.shape[0]),
                Image.Resampling.NEAREST,
            )
            maskArray = np.asarray(maskImage) > 0

        rows = np.where(maskArray.any(axis=1))[0]
        cols = np.where(maskArray.any(axis=0))[0]
        if len(rows) == 0 or len(cols) == 0:
            return None, None

        padY = max(2, int(padFrac * (rows[-1] - rows[0] + 1)))
        padX = max(2, int(padFrac * (cols[-1] - cols[0] + 1)))
        y0, y1 = max(0, rows[0] - padY), min(maskArray.shape[0], rows[-1] + padY + 1)
        x0, x1 = max(0, cols[0] - padX), min(maskArray.shape[1], cols[-1] + padX + 1)
        return imageArray[y0:y1, x0:x1].copy(), maskArray[y0:y1, x0:x1]

    @staticmethod
    def _SquarePad(crop):
        height, width = crop.shape[:2]
        side = max(height, width)
        square = np.full((side, side, 3), 127, dtype=np.uint8)
        yOffset, xOffset = (side - height) // 2, (side - width) // 2
        square[yOffset:yOffset + height, xOffset:xOffset + width] = crop
        return Image.fromarray(square)

    @classmethod
    def _MaskedCrop(cls, image, mask):
        """BBox crop with the background blurred away.

        Flat grey fill (the previous behaviour) destroys the context CLIP
        relies on - a greyed-out floor or wall becomes an anonymous texture
        that gets named after whatever object shares that texture ("boot",
        "tile", ...). Blurring keeps the scene's colours/layout as soft
        context while the segment itself stays sharp.
        """
        from PIL import ImageFilter

        crop, cropMask = cls._BBoxCrop(image, mask)
        if crop is None:
            return None
        blurred = np.asarray(
            Image.fromarray(crop).filter(ImageFilter.GaussianBlur(12))
        )
        composite = crop.copy()
        composite[~cropMask] = blurred[~cropMask]
        return cls._SquarePad(composite)

    @classmethod
    def _PlainCrop(cls, image, mask):
        """Unmasked bbox crop (full natural context). Averaged with the
        masked crop's embedding in EmbedMaskedSamples, this ensemble is far
        more reliable than either view alone: masked isolates the object,
        plain keeps the surroundings that disambiguate stuff classes
        (floor vs. wall vs. ground) and small objects."""
        crop, _cropMask = cls._BBoxCrop(image, mask)
        if crop is None:
            return None
        return cls._SquarePad(crop)

    def EmbedCrops(self, crops):
        """CLIP image embedding per PIL crop (None crops are skipped).

        Returns an array aligned with ``crops``; missing entries are zero
        vectors.
        """
        self.Load()
        valid = [(index, crop) for index, crop in enumerate(crops) if crop is not None]
        if not valid:
            return np.zeros((0, self.textEmbeddings.shape[-1]), dtype=np.float32)

        embeddings = []
        context = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device == "cuda" else nullcontext()
        )
        with torch.inference_mode(), context:
            for start in range(0, len(valid), 16):
                batch = [crop for _, crop in valid[start:start + 16]]
                inputs = self.imageProcessor(images=batch, return_tensors="pt")
                pixelValues = inputs["pixel_values"].to(self.device)
                features = self.model.get_image_features(pixel_values=pixelValues)
                embeddings.append(F.normalize(features.float(), dim=-1).cpu())

        result = torch.zeros(
            len(crops), self.textEmbeddings.shape[-1], dtype=torch.float32
        )
        for (index, _), embedding in zip(valid, torch.cat(embeddings)):
            result[index] = embedding
        norms = result.norm(dim=-1, keepdim=True)
        return torch.where(
            norms > 0, result / norms.clamp_min(1e-12), result
        ).numpy().astype(np.float32)

    def EmbedMaskedSamples(self, samples):
        """Embed ``(image, mask)`` pairs as blurred-masked + plain crops.

        Two embeddings per sample (see _MaskedCrop/_PlainCrop); callers
        average all rows, which ensembles both views.
        """
        crops = []
        for image, mask in samples:
            crops.append(self._MaskedCrop(image, mask))
            crops.append(self._PlainCrop(image, mask))
        return self.EmbedCrops(crops)

    def LabelEmbedding(self, embedding, topK=5):
        self.Load()
        vector = torch.as_tensor(
            np.asarray(embedding, dtype=np.float32)
        ).reshape(-1)
        if vector.numel() == 0 or not torch.isfinite(vector).all() or float(vector.norm()) == 0.0:
            return {"label": None, "score": 0.0, "top": []}

        vector = F.normalize(vector, dim=0)
        similarities = self.textEmbeddings @ vector
        scores, indices = torch.topk(
            similarities, k=min(topK, len(self.vocab))
        )
        top = [
            (self.vocab[int(index)], float(score))
            for score, index in zip(scores.tolist(), indices.tolist())
        ]
        return {"label": top[0][0], "score": top[0][1], "top": top}

    def LabelSamples(self, samples, topK=5):
        """Label a segment from up to a few (image, mask) views of it.

        Also returns ``agreement``: the fraction of individual views whose
        own top-1 label matches the averaged label. Views disagreeing is
        one of the strongest available signals that the name is a guess.
        """
        embeddings = self.EmbedMaskedSamples(samples)
        usable = embeddings[np.linalg.norm(embeddings, axis=1) > 0] if len(embeddings) else embeddings
        if len(usable) == 0:
            return {"label": None, "score": 0.0, "top": [],
                    "agreement": 0.0, "perSampleLabels": []}
        meanEmbedding = usable.mean(axis=0)
        result = self.LabelEmbedding(meanEmbedding, topK=topK)

        # EmbedMaskedSamples emits (masked, plain) rows per sample.
        perSampleLabels = []
        for index in range(len(samples)):
            rows = [
                embeddings[row] for row in (2 * index, 2 * index + 1)
                if row < len(embeddings)
                and float(np.linalg.norm(embeddings[row])) > 0
            ]
            if rows:
                perSampleLabels.append(
                    self.LabelEmbedding(np.mean(rows, axis=0), topK=1)["label"]
                )
        if perSampleLabels and result["label"] is not None:
            agreement = sum(
                label == result["label"] for label in perSampleLabels
            ) / len(perSampleLabels)
        else:
            agreement = 0.0
        result["agreement"] = float(agreement)
        result["perSampleLabels"] = perSampleLabels
        return result
