from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class USOD10KDataset(Dataset):
    """USOD10K's explicit TR/VAL/TE layout, preserving grayscale soft GT labels."""

    def __init__(self, root: str | Path, split: str, image_size: int = 512, augment: bool = False):
        self.root = Path(root)
        self.split = split.upper()
        self.image_size = int(image_size)
        self.augment = bool(augment)
        if self.split not in {"TR", "VAL", "TE"}:
            raise ValueError(f"Unsupported split: {split}")

        self.images_dir = self.root / self.split / "RGB"
        self.masks_dir = self.root / self.split / "GT"
        if not self.images_dir.is_dir() or not self.masks_dir.is_dir():
            raise FileNotFoundError(f"Expected RGB/GT directories under {self.root / self.split}")

        image_files = sorted(p for p in self.images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        mask_by_stem: Dict[str, Path] = {}
        for p in self.masks_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                if p.stem in mask_by_stem:
                    raise RuntimeError(f"Duplicate GT stem in {self.masks_dir}: {p.stem}")
                mask_by_stem[p.stem] = p

        missing = [p.name for p in image_files if p.stem not in mask_by_stem]
        extra = sorted(set(mask_by_stem) - {p.stem for p in image_files})
        if missing or extra:
            raise RuntimeError(
                f"RGB/GT pairing mismatch in {self.split}: missing GT={missing[:5]}, extra GT={extra[:5]}"
            )
        self.samples = [(p, mask_by_stem[p.stem]) for p in image_files]
        if not self.samples:
            raise RuntimeError(f"No samples found in {self.images_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.15:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if random.random() < 0.15:
            k = random.randint(1, 3)
            image = image.rotate(90 * k, resample=Image.Resampling.BILINEAR)
            mask = mask.rotate(90 * k, resample=Image.Resampling.NEAREST)
        if random.random() < 0.15:
            angle = random.uniform(-10.0, 10.0)
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0))
            mask = mask.rotate(angle, resample=Image.Resampling.NEAREST, fillcolor=0)

        # Mild appearance changes: avoid strong hue shifts that can destroy underwater color cues.
        if random.random() < 0.35:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.90, 1.10))
        if random.random() < 0.35:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.90, 1.10))
        if random.random() < 0.25:
            image = ImageEnhance.Color(image).enhance(random.uniform(0.92, 1.08))
        return image, mask

    def __getitem__(self, index: int) -> Dict[str, object]:
        image_path, mask_path = self.samples[index]
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        with Image.open(mask_path) as gm:
            mask = gm.convert("L")

        original_w, original_h = image.size
        if mask.size != image.size:
            raise RuntimeError(f"RGB/GT size mismatch: {image_path.name} {image.size} vs {mask.size}")
        original_mask = np.asarray(mask, dtype=np.uint8).copy()

        scale = self.image_size / max(original_w, original_h)
        resized_w = max(1, int(round(original_w * scale)))
        resized_h = max(1, int(round(original_h * scale)))
        image = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
        # Match the official S3OD transform's nearest-neighbour mask resizing.
        mask = mask.resize((resized_w, resized_h), Image.Resampling.NEAREST)

        pad_left = (self.image_size - resized_w) // 2
        pad_top = (self.image_size - resized_h) // 2
        image_canvas = Image.new("RGB", (self.image_size, self.image_size), (0, 0, 0))
        mask_canvas = Image.new("L", (self.image_size, self.image_size), 0)
        image_canvas.paste(image, (pad_left, pad_top))
        mask_canvas.paste(mask, (pad_left, pad_top))
        image, mask = image_canvas, mask_canvas

        if self.augment:
            image, mask = self._augment(image, mask)

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        image_np = (image_np - IMAGENET_MEAN) / IMAGENET_STD
        mask_np = np.asarray(mask, dtype=np.float32) / 255.0

        return {
            "images": torch.from_numpy(image_np.transpose(2, 0, 1).copy()).float(),
            "masks": torch.from_numpy(mask_np.copy()).float(),
            "original_masks": torch.from_numpy(original_mask.astype(np.float32) / 255.0),
            "meta": {
                "original_h": original_h,
                "original_w": original_w,
                "resized_h": resized_h,
                "resized_w": resized_w,
                "pad_top": pad_top,
                "pad_left": pad_left,
            },
            "filename": image_path.name,
        }

