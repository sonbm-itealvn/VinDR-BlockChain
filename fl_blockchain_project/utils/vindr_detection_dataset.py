import hashlib
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from config import get_logger

logger = get_logger("VinDrDetectionDataset")


def detection_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


class VinDrSpineDetectionDataset(Dataset):
    """
    Detection dataset for VinDr-SpineXR.
    Supports CSV annotation files with common bbox column naming schemes.
    """

    BOX_COLUMN_CANDIDATES = [
        ("x_min", "y_min", "x_max", "y_max"),
        ("xmin", "ymin", "xmax", "ymax"),
        ("x1", "y1", "x2", "y2"),
    ]

    def __init__(
        self,
        annotation_file: str,
        image_dir: str,
        transform: Optional[transforms.Compose] = None,
        num_classes: int = 14,
        include_empty: bool = False,
        verify_checksums: bool = False,
        checksum_file: Optional[str] = None,
    ):
        self.annotation_file = annotation_file
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.num_classes = num_classes
        self.include_empty = include_empty

        if not os.path.exists(self.annotation_file):
            raise FileNotFoundError(f"Annotation file not found: {self.annotation_file}")
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")

        self.annotations = pd.read_csv(self.annotation_file)
        self.box_cols = self._resolve_box_columns(self.annotations.columns.tolist())
        self.class_col = self._resolve_class_column(self.annotations.columns.tolist())
        self.image_col = self._resolve_image_column(self.annotations.columns.tolist())
        self.samples = self._build_samples()

        if verify_checksums and checksum_file and os.path.exists(checksum_file):
            self._verify_checksums(checksum_file)

        logger.info(
            f"Loaded detection dataset: images={len(self.samples)}, "
            f"ann_file={os.path.basename(self.annotation_file)}, image_dir={self.image_dir}"
        )

    @staticmethod
    def _resolve_box_columns(columns: List[str]) -> Tuple[str, str, str, str]:
        for cands in VinDrSpineDetectionDataset.BOX_COLUMN_CANDIDATES:
            if all(c in columns for c in cands):
                return cands
        raise ValueError(
            "Could not find bbox columns in annotation file. "
            "Expected one of: x_min/y_min/x_max/y_max, xmin/ymin/xmax/ymax, x1/y1/x2/y2."
        )

    @staticmethod
    def _resolve_class_column(columns: List[str]) -> str:
        for c in ("class_id", "label_id", "category_id", "class"):
            if c in columns:
                return c
        raise ValueError("Could not find class id column. Expected one of class_id/label_id/category_id/class.")

    @staticmethod
    def _resolve_image_column(columns: List[str]) -> str:
        for c in ("image_id", "image_name", "filename", "file_name"):
            if c in columns:
                return c
        raise ValueError("Could not find image id column. Expected one of image_id/image_name/filename/file_name.")

    def _build_samples(self) -> List[Dict]:
        x_min, y_min, x_max, y_max = self.box_cols
        grouped = self.annotations.groupby(self.image_col, sort=False)
        samples: List[Dict] = []
        for image_id, group in grouped:
            boxes = group[[x_min, y_min, x_max, y_max]].to_numpy(dtype=np.float32)
            labels = group[self.class_col].to_numpy(dtype=np.int64)
            # keep class ids >= 1 for detector (0 is background)
            labels = np.clip(labels, 1, self.num_classes)
            sample = {
                "image_id": str(image_id),
                "boxes": boxes,
                "labels": labels,
            }
            samples.append(sample)

        if self.include_empty:
            annotated_ids = {s["image_id"] for s in samples}
            for img_path in self.image_dir.glob("*"):
                if img_path.is_file() and img_path.stem not in annotated_ids:
                    samples.append({"image_id": img_path.stem, "boxes": np.zeros((0, 4), dtype=np.float32), "labels": np.zeros((0,), dtype=np.int64)})
        return samples

    def _verify_checksums(self, checksum_file: str) -> None:
        expected = {}
        with open(checksum_file, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2 and len(parts[0]) == 64:
                    expected[parts[-1].replace("\\", "/")] = parts[0].lower()

        checked = 0
        for sample in self.samples:
            img_path = self._resolve_image_path(sample["image_id"])
            if not img_path:
                continue
            rel_key = img_path.name
            if rel_key not in expected:
                continue
            actual = self._sha256_file(img_path)
            if actual != expected[rel_key]:
                logger.warning(f"Checksum mismatch: {img_path.name}")
            checked += 1
        logger.info(f"Checksum verification completed on {checked} files.")

    @staticmethod
    def _sha256_file(file_path: Path) -> str:
        h = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _resolve_image_path(self, image_id: str) -> Optional[Path]:
        candidates = [
            self.image_dir / f"{image_id}.dicom",
            self.image_dir / f"{image_id}.dcm",
            self.image_dir / image_id,
        ]
        for p in candidates:
            if p.exists():
                return p
        return None

    @staticmethod
    def _load_dicom_as_rgb(image_path: Path) -> np.ndarray:
        import pydicom

        ds = pydicom.dcmread(str(image_path))
        image = ds.pixel_array.astype(np.float32)
        if hasattr(ds, "PhotometricInterpretation") and ds.PhotometricInterpretation == "MONOCHROME1":
            image = np.max(image) - image
        img_min, img_max = float(np.min(image)), float(np.max(image))
        if img_max > img_min:
            image = (image - img_min) / (img_max - img_min) * 255.0
        else:
            image = np.zeros_like(image)
        image = image.astype(np.uint8)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        return image

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image_path = self._resolve_image_path(sample["image_id"])
        if image_path is None:
            raise FileNotFoundError(f"Image for id {sample['image_id']} not found in {self.image_dir}")

        image = self._load_dicom_as_rgb(image_path)
        h, w = image.shape[:2]

        boxes = sample["boxes"].copy()
        labels = sample["labels"].copy()
        # clamp invalid boxes
        if boxes.size > 0:
            boxes[:, 0] = np.clip(boxes[:, 0], 0, w - 1)
            boxes[:, 1] = np.clip(boxes[:, 1], 0, h - 1)
            boxes[:, 2] = np.clip(boxes[:, 2], 0, w - 1)
            boxes[:, 3] = np.clip(boxes[:, 3], 0, h - 1)
            keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[keep]
            labels = labels[keep]

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": (
                torch.as_tensor((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), dtype=torch.float32)
                if len(boxes) > 0
                else torch.zeros((0,), dtype=torch.float32)
            ),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return image, target


def get_vindr_detection_transforms(image_size: int = 800):
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )
