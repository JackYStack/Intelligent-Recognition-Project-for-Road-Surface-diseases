from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TransformConfig:
    image_height: int = 640
    image_width: int = 1120
    train: bool = True
    hflip_p: float = 0.5
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


class GridTransform:
    def __init__(self, cfg: TransformConfig) -> None:
        self.cfg = cfg
        self.albumentations = self._build_albumentations()

    def _build_albumentations(self):
        try:
            import albumentations as A
            from albumentations.pytorch import ToTensorV2
        except Exception:
            return None

        transforms = [A.Resize(self.cfg.image_height, self.cfg.image_width)]
        if self.cfg.train:
            transforms.extend(
                [
                    A.RandomBrightnessContrast(p=0.35),
                    A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=12, val_shift_limit=8, p=0.2),
                    A.GaussNoise(std_range=(0.02, 0.08), p=0.15),
                ]
            )
        transforms.extend([A.Normalize(mean=self.cfg.mean, std=self.cfg.std), ToTensorV2()])
        return A.Compose(transforms)

    def _fallback_image(self, image: np.ndarray) -> torch.Tensor:
        try:
            import cv2

            resized = cv2.resize(image, (self.cfg.image_width, self.cfg.image_height), interpolation=cv2.INTER_LINEAR)
        except Exception:
            from PIL import Image

            resized = np.asarray(Image.fromarray(image).resize((self.cfg.image_width, self.cfg.image_height)))
        arr = resized.astype(np.float32) / 255.0
        mean = np.asarray(self.cfg.mean, dtype=np.float32)
        std = np.asarray(self.cfg.std, dtype=np.float32)
        arr = (arr - mean) / std
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()

    def __call__(
        self,
        image: np.ndarray,
        mask: np.ndarray | None = None,
        loss_mask: np.ndarray | None = None,
        soft_target: np.ndarray | None = None,
    ) -> dict:
        if self.cfg.train and self.cfg.hflip_p > 0 and random.random() < self.cfg.hflip_p:
            image = np.ascontiguousarray(image[:, ::-1])
            if mask is not None:
                mask = np.ascontiguousarray(mask[:, ::-1])
            if loss_mask is not None:
                loss_mask = np.ascontiguousarray(loss_mask[:, ::-1])
            if soft_target is not None:
                soft_target = np.ascontiguousarray(soft_target[..., ::-1])

        if self.albumentations is not None:
            image_tensor = self.albumentations(image=image)["image"]
        else:
            image_tensor = self._fallback_image(image)

        result = {"image": image_tensor}
        if mask is not None:
            result["mask"] = torch.from_numpy(mask.astype(np.int64, copy=False))
        if loss_mask is not None:
            result["loss_mask"] = torch.from_numpy(loss_mask.astype(np.float32, copy=False))
        if soft_target is not None:
            result["soft_target"] = torch.from_numpy(soft_target.astype(np.float32, copy=False))
        return result


def build_transforms(data_cfg: dict, train: bool = True) -> GridTransform:
    cfg = TransformConfig(
        image_height=int(data_cfg.get("image_height", 640)),
        image_width=int(data_cfg.get("image_width", 1120)),
        train=train,
        hflip_p=float(data_cfg.get("hflip_p", 0.5 if train else 0.0)),
    )
    return GridTransform(cfg)
