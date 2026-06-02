from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.data.parsers import SUPPORTED_LABEL_SUFFIXES, parse_label
from src.utils.submission import image_names_from_dir

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


@dataclass(frozen=True)
class GridSample:
    image_path: Path
    label_path: Path | None = None
    image_name: str | None = None
    fold: int | None = None


def read_rgb_image(path: str | Path) -> np.ndarray:
    image_path = Path(path)
    try:
        import cv2

        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(image_path)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    except Exception:
        from PIL import Image

        return np.asarray(Image.open(image_path).convert("RGB"))


def find_label_path(label_dir: str | Path, stem: str) -> Path | None:
    root = Path(label_dir)
    for suffix in SUPPORTED_LABEL_SUFFIXES:
        candidate = root / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def scan_image_samples(
    image_dir: str | Path,
    label_dir: str | Path | None = None,
    require_labels: bool = False,
) -> list[GridSample]:
    img_root = Path(image_dir)
    label_root = Path(label_dir) if label_dir is not None else None
    samples: list[GridSample] = []
    for image_path in sorted(p for p in img_root.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        label_path = find_label_path(label_root, image_path.stem) if label_root is not None else None
        if require_labels and label_path is None:
            raise FileNotFoundError(f"Missing label for {image_path.name} in {label_root}")
        samples.append(GridSample(image_path=image_path, label_path=label_path, image_name=image_path.name))
    return samples


class RoadGridDataset(Dataset):
    def __init__(
        self,
        image_dir: str | Path | None = None,
        label_dir: str | Path | None = None,
        samples: Sequence[GridSample | dict] | None = None,
        transform: Callable | None = None,
        require_labels: bool = False,
    ) -> None:
        if samples is None:
            if image_dir is None:
                raise ValueError("image_dir is required when samples are not provided")
            samples = scan_image_samples(image_dir, label_dir=label_dir, require_labels=require_labels)
        self.samples = [self._coerce_sample(sample) for sample in samples]
        self.transform = transform
        self.require_labels = require_labels

    @staticmethod
    def _coerce_sample(sample: GridSample | dict) -> GridSample:
        if isinstance(sample, GridSample):
            return sample
        return GridSample(
            image_path=Path(sample["image_path"]),
            label_path=Path(sample["label_path"]) if sample.get("label_path") else None,
            image_name=sample.get("image_name") or Path(sample["image_path"]).name,
            fold=int(sample["fold"]) if sample.get("fold") is not None else None,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        image = read_rgb_image(sample.image_path)
        target = None
        if sample.label_path is not None:
            target = parse_label(sample.label_path)
        elif self.require_labels:
            raise FileNotFoundError(f"Missing label for {sample.image_path}")

        if self.transform is not None:
            item = self.transform(image=image, mask=target)
            image_tensor = item["image"]
            target_tensor = item.get("mask")
        else:
            image_tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
            target_tensor = torch.from_numpy(target.astype(np.int64)) if target is not None else None

        output = {
            "image": image_tensor,
            "image_name": sample.image_name or sample.image_path.name,
            "index": index,
        }
        if target_tensor is not None:
            target_tensor = target_tensor.long()
            output["target"] = target_tensor
            output["loss_mask"] = torch.ones_like(target_tensor, dtype=torch.float32)
            output["loss_weight"] = torch.tensor(1.0, dtype=torch.float32)
            output["soft_target"] = F.one_hot(target_tensor, num_classes=4).permute(2, 0, 1).float()
            output["is_pseudo"] = torch.tensor(False)
        return output


class PseudoGridDataset(Dataset):
    def __init__(
        self,
        image_dir: str | Path,
        labels_path: str | Path,
        mask_path: str | Path,
        probs_path: str | Path | None = None,
        names_path: str | Path | None = None,
        transform: Callable | None = None,
        loss_weight: float = 0.2,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.labels = np.load(labels_path).astype(np.int64)
        self.mask = np.load(mask_path).astype(np.float32)
        if self.labels.shape != self.mask.shape:
            raise ValueError(f"Pseudo labels/mask shapes differ: {self.labels.shape} vs {self.mask.shape}")
        self.probs = np.load(probs_path).astype(np.float32) if probs_path is not None else None
        if self.probs is not None and (self.probs.shape[0] != self.labels.shape[0] or self.probs.shape[2:] != self.labels.shape[1:]):
            raise ValueError(f"Pseudo probs/labels shapes differ: {self.probs.shape} vs {self.labels.shape}")
        if names_path is not None and Path(names_path).exists():
            self.names = Path(names_path).read_text(encoding="utf-8").splitlines()
        else:
            self.names = image_names_from_dir(self.image_dir)
        if len(self.names) != self.labels.shape[0]:
            raise ValueError(f"Got {len(self.names)} pseudo names for {self.labels.shape[0]} labels")
        self.transform = transform
        self.loss_weight = float(loss_weight)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict:
        name = self.names[index]
        image = read_rgb_image(self.image_dir / name)
        target = self.labels[index]
        loss_mask = self.mask[index]
        if self.probs is not None:
            soft_target = self.probs[index]
        else:
            soft_target = np.eye(4, dtype=np.float32)[target].transpose(2, 0, 1)

        if self.transform is not None:
            item = self.transform(image=image, mask=target, loss_mask=loss_mask, soft_target=soft_target)
            image_tensor = item["image"]
            target_tensor = item["mask"].long()
            loss_mask_tensor = item["loss_mask"].float()
            soft_target_tensor = item["soft_target"].float()
        else:
            image_tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).float() / 255.0
            target_tensor = torch.from_numpy(target).long()
            loss_mask_tensor = torch.from_numpy(loss_mask).float()
            soft_target_tensor = torch.from_numpy(soft_target).float()

        return {
            "image": image_tensor,
            "target": target_tensor,
            "loss_mask": loss_mask_tensor,
            "loss_weight": torch.tensor(self.loss_weight, dtype=torch.float32),
            "soft_target": soft_target_tensor,
            "image_name": name,
            "index": index,
            "is_pseudo": torch.tensor(True),
        }
