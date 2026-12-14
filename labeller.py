
"""Zero-shot segment naming with CLIP.

DINOv2 (dino.py) produces image-only embeddings - it has no text encoder,
so a DINO feature can never be compared against a word. That gap is filled
here with CLIP: each segment is shown to CLIP's *image* encoder as a masked
crop, and the resulting embedding is scored against CLIP *text* embeddings
of a vocabulary of object names ("a photo of a chair", ...). The best word
is the segment's label.

SigLIP would also work (and is stronger zero-shot), but CLIP is used
because it is already supported by the transformers version in
requirements2.txt. The default is openai/clip-vit-large-patch14-336
(far better zero-shot than base-patch32, which is the last automatic
fallback when the large model cannot be downloaded or loaded), with
prompt ensembling over several templates. Naming quality depends heavily on the crop: each
segment is embedded as a blurred-background masked crop, a plain crop, and
a wide context crop (see EmbedMaskedSamples), and the final scores are
reranked by a whole-scene gist prior (see LabelSamples) so labels must
also belong in the scene, not just resemble the crop in isolation. When
SigLIP loads, its z-scored similarities are fused with CLIP's (see
_LoadSiglip); labelling degrades gracefully to CLIP-only without it.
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
    "leaf", "stone", "brick", "tile", "roof", "chimney", "air conditioner",
    "air conditioning unit", "vent", "radiator", "shutter", "gutter", "stain",
    "bloodstain", "blood spatter", "footprint", "shoeprint", "balcony",
    "fan", "exhaust fan", "grille",
    "staircase", "elevator", "escalator", "traffic cone", "barrier",
    "billboard", "street light", "power line", "antenna", "satellite dish",
    "table", "stool", "sofa", "mattress", "pillow", "blanket", "towel",
    "shower", "bathtub", "faucet", "plant", "flower pot",
    "painting", "photograph", "frame", "calendar", "map",
    "globe", "wallet", "watch", "glasses", "hat", "shoe",
    "boot", "jacket", "shirt", "dress", "toy", "ball", "racket",
    # Part-level names for hierarchical (part-of) segments:
    "handle", "knob", "headlight", "bumper", "leg", "arm", "neck", "tail",
    "wing", "beak", "eye", "ear", "nose", "mouth", "hair", "branch",
    "trunk", "root", "petal", "button", "zipper", "strap", "sole", "heel",
    "lace", "panel", "lens", "dial", "lever", "switch", "socket",
    "headrest", "armrest", "backrest", "seat cushion", "footrest",
    "spout", "lid", "cap", "plug", "cord",
]

# Descriptive phrases for commonly confused labels. Bare-word templates
# ("a photo of a speaker") match on shape/texture alone - a white outdoor
# AC box with a circular grille is a near-perfect speaker look-alike, and
# the fan disc inside it reads as a frisbee. Averaging these context-rich
# phrases into each label's text embedding forces the match to use the
# surroundings (wall-mounted outdoors with pipes vs. a music cabinet).
LABEL_PHRASES = {
    "air conditioner": [
        "an outdoor air conditioning unit mounted on a wall with a circular fan grille",
        "a white outdoor air conditioner condenser unit with a round fan behind a grille",
        "an air conditioning unit on the outside of a building",
    ],
    "air conditioning unit": [
        "an outdoor air conditioning unit mounted on a wall with a circular fan grille",
        "a white outdoor air conditioner condenser unit with a round fan behind a grille",
    ],
    "speaker": [
        "a loudspeaker cabinet for playing music with a circular speaker cone",
        "a home audio speaker box with a round woofer cone",
    ],
    "fan": [
        "a circular fan grille on the front of an air conditioner",
        "a cooling fan behind a protective grille",
        "an exhaust fan vent on a wall",
    ],
    "exhaust fan": [
        "a square exhaust fan with spinning blades behind a grille on a wall",
    ],
    "grille": [
        "a metal grille vent cover with horizontal slats on a wall",
    ],
    "frisbee": [
        "a flat plastic flying disc toy",
        "a frisbee toy thrown for a game of catch",
    ],
    "chimney": [
        "a brick chimney stack rising from a roof",
        "a tall narrow chimney made of bricks",
    ],
    "wall": [
        "a flat exterior wall of a building",
        "a concrete wall surface",
    ],
    "brick": [
        "a wall surface made of bricks",
        "red brickwork texture",
    ],
    "window": [
        "a window with glass panes in a wall",
    ],
    "door": [
        "a door in a wall",
    ],
    "roof": [
        "a sloped roof surface",
    ],
    "vent": [
        "a ventilation vent grille on a wall",
    ],
    "pipe": [
        "a long pipe running along a wall",
        "a cylindrical metal pipe",
    ],
    "cable": [
        "a black cable or wire running along a wall",
    ],
    "pole": [
        "a tall vertical pole",
    ],
    "gutter": [
        "a rain gutter along the edge of a roof",
    ],
    "balcony": [
        "a balcony platform on the side of a building",
    ],
    "elevator": [
        "an elevator shaft with metal lift doors",
    ],
    "stain": [
        "a dark stain mark on a surface",
    ],
    # NOTE: no descriptive phrases for "bloodstain"/"blood spatter" - at
    # 50/50 blend weight they pulled every dark-reddish segment in this
    # scene (brick, rust, shadowed wall) toward bloodstain. Bare template
    # scoring was already winning correctly on the real stains.
    "footprint": [
        "a footprint shoe print on the floor",
        "muddy shoe prints on the ground",
    ],
    "shoeprint": [
        "a shoe tread print on the floor",
    ],
}


class ClipLabeller:
    """CLIP image/text embeddings for zero-shot word labelling."""

    def __init__(self, modelId="openai/clip-vit-large-patch14-336", device="auto",
                 vocab=None, templates=("a photo of a {}", "a close-up photo of a {}", "a photo of the {}",
                                         "a cropped photo of a {}", "a cropped photo of the {}",
                                         "a photo of a {} in a scene",
                                         "a photo of a {} with a blurred background", "{}"),
                 siglipModel=None):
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
        # Optional second embedder fused with CLIP in LabelSamples
        # (see _LoadSiglip); None means CLIP-only labelling.
        self.siglipModelId = siglipModel
        self.siglipModel = None
        self.siglipProcessor = None
        self.siglipTokenizer = None
        self.siglipTextEmbeddings = None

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
        # The large models are much better zero-shot, but if one cannot
        # be downloaded/loaded (offline machine, small disk) fall back
        # through the 224px large model to the cached base model, which
        # still produces usable labels.
        for extra in ("openai/clip-vit-large-patch14",
                      "openai/clip-vit-base-patch32"):
            if extra not in candidates:
                candidates.append(extra)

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

                # Per-word texts: generic templates plus descriptive phrases
                # for confusable labels (LABEL_PHRASES). Encoding in chunks
                # keeps peak memory bounded at ~2k prompts.
                perWord = [
                    [template.format(word) for template in self.templates]
                    + LABEL_PHRASES.get(word, [])
                    for word in self.vocab
                ]
                flatTexts = [text for texts in perWord for text in texts]
                counts = [len(texts) for texts in perWord]
                context = (
                    torch.autocast("cuda", dtype=torch.float16)
                    if self.device == "cuda" else nullcontext()
                )
                chunks = []
                with torch.inference_mode(), context:
                    for start in range(0, len(flatTexts), 256):
                        inputs = self.tokenizer(
                            text=flatTexts[start:start + 256],
                            return_tensors="pt", padding=True, truncation=True)
                        inputs = {
                            key: value.to(self.device) if torch.is_tensor(value) else value
                            for key, value in inputs.items()
                        }
                        feats = self.model.get_text_features(**inputs)
                        chunks.append(F.normalize(feats.float(), dim=-1).cpu())
                textFeatures = torch.cat(chunks)
                # Words with descriptive phrases blend template-mean and
                # phrase-mean 50/50: phrases are few (2-4) vs templates (8),
                # so a plain mean over all texts dilutes them 3:1 - yet the
                # phrases are exactly what disambiguates confusable labels
                # (fan grille vs. frisbee disc, AC unit vs. speaker cabinet).
                grouped = []
                offset = 0
                for count in counts:
                    nTpl = len(self.templates)
                    tplMean = F.normalize(
                        textFeatures[offset:offset + nTpl].mean(dim=0), dim=-1)
                    if count > nTpl:
                        phMean = F.normalize(
                            textFeatures[offset + nTpl:offset + count].mean(dim=0), dim=-1)
                        grouped.append(F.normalize(0.5 * tplMean + 0.5 * phMean, dim=-1))
                    else:
                        grouped.append(tplMean)
                    offset += count
                self.textEmbeddings = F.normalize(
                    torch.stack(grouped), dim=-1
                ).cpu()
                self.modelIdUsed = candidate
                if candidate != self.modelId:
                    print(
                        f"WARNING: {self.modelId} unavailable ({lastError}); "
                        f"labelling with {candidate} (weaker zero-shot)."
                    )
                try:
                    self._LoadSiglip(perWord)
                except Exception as siglipError:
                    print(f"labeller: SigLIP unavailable "
                          f"({type(siglipError).__name__}: {siglipError}); "
                          f"CLIP-only labelling")
                    self._UnloadSiglip()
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
        self._UnloadSiglip()
        self.processor = None
        self.tokenizer = None
        self.imageProcessor = None
        self.model = None
        self.textEmbeddings = None
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def _UnloadSiglip(self):
        self.siglipModel = None
        self.siglipProcessor = None
        self.siglipTokenizer = None
        self.siglipTextEmbeddings = None

    def _LoadSiglip(self, perWord):
        """Best-effort second embedder (SigLIP-so400m) fused with CLIP in
        LabelSamples: SigLIP's wide-crop similarities separate look-alikes
        CLIP ties on (air conditioner vs. speaker). Manual processor around
        the *slow* tokenizer for the same reason as the CLIP path above -
        the fast tokenizer's Rust backend segfaults on this machine. Any
        failure (e.g. sentencepiece not installed) leaves CLIP-only
        labelling; the caller catches and continues."""
        if not self.siglipModelId:
            return  # disabled by default (siglipModel=None): CLIP-only
        from transformers import (SiglipImageProcessor, SiglipModel,
                                  SiglipProcessor, SiglipTokenizer)

        tokenizer = SiglipTokenizer.from_pretrained(
            self.siglipModelId, use_fast=False)
        imageProcessor = SiglipImageProcessor.from_pretrained(self.siglipModelId)
        processor = SiglipProcessor(image_processor=imageProcessor, tokenizer=tokenizer)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        model = SiglipModel.from_pretrained(self.siglipModelId, torch_dtype=dtype)
        model.to(self.device)
        model.eval()

        flatTexts = [text for texts in perWord for text in texts]
        counts = [len(texts) for texts in perWord]
        context = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device == "cuda" else nullcontext()
        )
        chunks = []
        with torch.inference_mode(), context:
            for start in range(0, len(flatTexts), 128):
                enc = processor(
                    text=flatTexts[start:start + 128],
                    padding="max_length", truncation=True, return_tensors="pt")
                attn = enc.get(
                    "attention_mask",
                    (enc["input_ids"] != tokenizer.pad_token_id).long())
                feats = model.get_text_features(
                    input_ids=enc["input_ids"].to(self.device),
                    attention_mask=attn.to(self.device))
                chunks.append(F.normalize(feats.float(), dim=-1).cpu())
        textFeatures = torch.cat(chunks)
        grouped = []
        offset = 0
        for count in counts:
            nTpl = len(self.templates)
            tplMean = F.normalize(
                textFeatures[offset:offset + nTpl].mean(dim=0), dim=-1)
            if count > nTpl:
                phMean = F.normalize(
                    textFeatures[offset + nTpl:offset + count].mean(dim=0), dim=-1)
                grouped.append(F.normalize(0.5 * tplMean + 0.5 * phMean, dim=-1))
            else:
                grouped.append(tplMean)
            offset += count
        self.siglipTextEmbeddings = F.normalize(
            torch.stack(grouped), dim=-1
        ).cpu()
        self.siglipTokenizer = tokenizer
        self.siglipProcessor = processor
        self.siglipModel = model

    def _SiglipEmbedCrops(self, crops):
        """SigLIP image embedding per PIL crop, aligned with ``crops``
        (zero rows for None), or None when SigLIP is not loaded."""
        if self.siglipModel is None or self.siglipTextEmbeddings is None:
            return None
        valid = [(index, crop) for index, crop in enumerate(crops) if crop is not None]
        if not valid:
            return np.zeros((0, self.siglipTextEmbeddings.shape[-1]), dtype=np.float32)
        embeddings = []
        context = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device == "cuda" else nullcontext()
        )
        with torch.inference_mode(), context:
            for start in range(0, len(valid), 8):
                batch = [crop for _, crop in valid[start:start + 8]]
                inputs = self.siglipProcessor(images=batch, return_tensors="pt")
                pixelValues = inputs["pixel_values"].to(self.device)
                features = self.siglipModel.get_image_features(pixel_values=pixelValues)
                embeddings.append(F.normalize(features.float(), dim=-1).cpu())
        result = torch.zeros(
            len(crops), self.siglipTextEmbeddings.shape[-1], dtype=torch.float32
        )
        for (index, _), embedding in zip(valid, torch.cat(embeddings)):
            result[index] = embedding
        norms = result.norm(dim=-1, keepdim=True)
        return torch.where(
            norms > 0, result / norms.clamp_min(1e-12), result
        ).numpy().astype(np.float32)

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

    @classmethod
    def _WideCrop(cls, image, mask):
        """Plain crop expanded ~2.5x around the mask bbox: the neighbouring
        objects and surfaces CLIP needs to tell look-alikes apart - an air
        conditioner's wall, brackets and pipes vs. a speaker's cabinet, a
        stain's surrounding floor vs. the stain itself. The tight bbox crops
        alone are where shape/texture-only mistakes come from."""
        crop, _cropMask = cls._BBoxCrop(image, mask, padFrac=0.75)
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

    def _SampleCrops(self, samples):
        """(masked, plain, wide) PIL crops per (image, mask) sample."""
        crops = []
        for image, mask in samples:
            crops.append(self._MaskedCrop(image, mask))
            crops.append(self._PlainCrop(image, mask))
            crops.append(self._WideCrop(image, mask))
        return crops

    def EmbedMaskedSamples(self, samples):
        """Embed ``(image, mask)`` pairs as masked + plain + wide crops.

        Three embeddings per sample (see _MaskedCrop/_PlainCrop/_WideCrop);
        callers average all rows, which ensembles segment, immediate
        surroundings, and wider scene context.
        """
        return self.EmbedCrops(self._SampleCrops(samples))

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

    # Weight of the whole-scene gist in the final label scores (see
    # LabelSamples): segment similarity dominates, scene similarity only
    # breaks ties toward labels that belong in this kind of scene.
    SCENE_PRIOR_WEIGHT = 0.2

    def LabelSamples(self, samples, topK=5):
        """Label a segment from up to a few (image, mask) views of it.

        The segment's own crops (masked/plain/wide, see EmbedMaskedSamples)
        are scored against the vocabulary, then reranked by a whole-scene
        prior: each sample's full image is embedded and its vocabulary
        similarities are added with SCENE_PRIOR_WEIGHT. A grey box on an
        exterior wall with pipes scores as "speaker" on its crop alone, but
        the building-exterior scene prior pushes it to "air conditioner";
        a brick patch in a chimney-shaped stack still scores "chimney" on
        its own, while a flat wall section's scene prior favours "wall".

        Also returns ``agreement``: the fraction of individual views whose
        own top-1 label (segment crops only, no scene prior) matches the
        final label. Views disagreeing is one of the strongest available
        signals that the name is a guess.
        """
        crops = self._SampleCrops(samples)
        embeddings = self.EmbedCrops(crops)
        # EmbedMaskedSamples emits (masked, plain, wide) rows per sample.
        # The wide context crop carries the surroundings that disambiguate
        # look-alikes (AC unit vs. speaker, fan grille vs. frisbee), while
        # the two tight crops are where those shape-only mistakes come
        # from - so the wide view counts double in every average below.
        rowWeights = []
        for _index in range(len(samples)):
            rowWeights.extend((1.0, 1.0, 2.0))
        usableMask = (
            np.linalg.norm(embeddings, axis=1) > 0 if len(embeddings)
            else np.zeros(0, dtype=bool)
        )
        if not usableMask.any():
            return {"label": None, "score": 0.0, "top": [],
                    "agreement": 0.0, "perSampleLabels": []}
        weights = np.asarray(rowWeights[:len(embeddings)], dtype=np.float32)
        weights = weights[usableMask]
        usable = embeddings[usableMask]
        meanEmbedding = (usable * weights[:, None]).sum(axis=0) / weights.sum()

        # Per-sample labels from segment crops only (agreement signal).
        perSampleLabels = []
        for index in range(len(samples)):
            rows, rowW = [], []
            for row, weight in ((3 * index, 1.0), (3 * index + 1, 1.0), (3 * index + 2, 2.0)):
                if row < len(embeddings) and float(np.linalg.norm(embeddings[row])) > 0:
                    rows.append(embeddings[row])
                    rowW.append(weight)
            if rows:
                rowsArr = np.asarray(rows)
                wArr = np.asarray(rowW, dtype=np.float32)
                perSampleLabels.append(
                    self.LabelEmbedding(
                        (rowsArr * wArr[:, None]).sum(axis=0) / wArr.sum(), topK=1
                    )["label"]
                )

        # Final scores: segment crops, reranked by the scene gist. When
        # SigLIP loaded, its similarities are z-score fused with CLIP's
        # (raw cosine scales differ ~3x, so a plain average would let CLIP
        # dominate); reported scores stay on the CLIP scale so downstream
        # confidence calibration is unchanged.
        vector = torch.as_tensor(
            np.asarray(meanEmbedding, dtype=np.float32)
        ).reshape(-1)
        vector = F.normalize(vector, dim=0)
        similarities = self.textEmbeddings @ vector
        sceneImages = [image for image, _mask in samples]
        sceneEmbeddings = self.EmbedCrops(sceneImages)
        usableScene = (
            sceneEmbeddings[np.linalg.norm(sceneEmbeddings, axis=1) > 0]
            if len(sceneEmbeddings) else sceneEmbeddings
        )
        if len(usableScene):
            sceneVector = F.normalize(
                torch.as_tensor(usableScene.mean(axis=0), dtype=torch.float32)
                .reshape(-1), dim=0
            )
            similarities = similarities + self.SCENE_PRIOR_WEIGHT * (
                self.textEmbeddings @ sceneVector
            )
        ranking = similarities
        sigEmbeddings = self._SiglipEmbedCrops(crops)
        if sigEmbeddings is not None and len(sigEmbeddings) == len(embeddings):
            sigUsable = sigEmbeddings[usableMask]
            if len(sigUsable):
                sigMean = (sigUsable * weights[:, None]).sum(axis=0) / weights.sum()
                sigVector = F.normalize(
                    torch.as_tensor(sigMean, dtype=torch.float32).reshape(-1), dim=0
                )
                sigSimilarities = self.siglipTextEmbeddings @ sigVector
                sigScene = self._SiglipEmbedCrops(sceneImages)
                if sigScene is not None and len(sigScene):
                    sigUsableScene = sigScene[
                        np.linalg.norm(sigScene, axis=1) > 0
                    ]
                    if len(sigUsableScene):
                        sigSceneVector = F.normalize(
                            torch.as_tensor(
                                sigUsableScene.mean(axis=0), dtype=torch.float32
                            ).reshape(-1), dim=0
                        )
                        sigSimilarities = sigSimilarities + self.SCENE_PRIOR_WEIGHT * (
                            self.siglipTextEmbeddings @ sigSceneVector
                        )

                def _z(values):
                    return (values - values.mean()) / values.std().clamp_min(1e-6)

                ranking = _z(similarities) + _z(sigSimilarities)
        _scores, indices = torch.topk(
            ranking, k=min(topK, len(self.vocab))
        )
        top = [
            (self.vocab[int(index)], float(similarities[int(index)]))
            for index in indices.tolist()
        ]
        result = {"label": top[0][0], "score": top[0][1], "top": top}

        # Agreement needs at least two samples to mean anything: with one
        # sample it is trivially 1.0 and inflates label confidence for
        # exactly the single-view fragments that need scrutiny most.
        if len(perSampleLabels) > 1 and result["label"] is not None:
            agreement = sum(
                label == result["label"] for label in perSampleLabels
            ) / len(perSampleLabels)
        else:
            agreement = None
        result["agreement"] = float(agreement) if agreement is not None else None
        result["perSampleLabels"] = perSampleLabels
        return result


# NOTE: VLM arbitration (OllamaNamer) was removed at the user's request -
# local VLMs that load on this stack were too slow/heavy for the naming
# pass. Labelling is CLIP-only (SigLIP fusion disabled by default above).
