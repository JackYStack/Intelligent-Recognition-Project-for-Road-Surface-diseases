from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import RoadGridDataset
from src.data.transforms import build_transforms
from src.pipelines.calibrate import apply_class_bias
from src.models.factory import build_model
from src.utils.checkpointing import load_model_weights
from src.utils.seed import seed_everything
from src.utils.submission import image_names_from_dir, read_template, write_submission


def _load_model(cfg: dict, ckpt_path: str | Path, device: torch.device):
    model = build_model(cfg)
    load_model_weights(model, ckpt_path, strict=False)
    model.to(device)
    model.eval()
    return model


def _parse_tta_sizes(cfg: dict) -> list[tuple[int, int]]:
    data_cfg = cfg["data"]
    base = (int(data_cfg.get("image_height", 640)), int(data_cfg.get("image_width", 1120)))
    raw = cfg.get("infer", {}).get("tta_sizes")
    if not raw:
        return [base]
    sizes: list[tuple[int, int]] = []
    for item in raw:
        if isinstance(item, str):
            if "x" in item:
                h, w = item.lower().split("x", 1)
                sizes.append((int(h), int(w)))
            else:
                raise ValueError(f"Invalid tta size string: {item!r}")
        else:
            sizes.append((int(item[0]), int(item[1])))
    if base not in sizes:
        sizes.insert(0, base)
    return sizes


def _predict_size(cfg: dict, model, device: torch.device, height: int, width: int) -> tuple[list[str], np.ndarray]:
    size_cfg = deepcopy(cfg)
    size_cfg["data"]["image_height"] = height
    size_cfg["data"]["image_width"] = width
    data_cfg = size_cfg["data"]
    dataset = RoadGridDataset(
        image_dir=data_cfg["test_image_dir"],
        transform=build_transforms(data_cfg, train=False),
        require_labels=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(data_cfg.get("val_batch_size", data_cfg.get("batch_size", 4))),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=True,
    )
    probs_all = []
    names: list[str] = []
    tta_hflip = bool(cfg.get("infer", {}).get("tta_hflip", False))
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            if tta_hflip:
                flip_logits = model(torch.flip(images, dims=[3]))
                flip_probs = torch.softmax(torch.flip(flip_logits, dims=[3]), dim=1)
                probs = 0.5 * (probs + flip_probs)
            probs_all.append(probs.cpu().numpy())
            names.extend(list(batch["image_name"]))
    return names, np.concatenate(probs_all, axis=0)


def predict_proba(cfg: dict, ckpt_path: str | Path) -> tuple[list[str], np.ndarray]:
    seed_everything(int(cfg.get("seed", 20260410)), deterministic=False)
    data_cfg = cfg["data"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_model(cfg, ckpt_path, device)
    sizes = _parse_tta_sizes(cfg)
    names: list[str] | None = None
    probs_sum = None
    for height, width in sizes:
        size_names, size_probs = _predict_size(cfg, model, device, height, width)
        if names is None:
            names = size_names
            probs_sum = size_probs.astype(np.float32)
        else:
            if size_names != names:
                raise ValueError("Image ordering changed between TTA sizes")
            probs_sum = probs_sum + size_probs.astype(np.float32)
    probs = probs_sum / float(len(sizes))
    bias = cfg.get("infer", {}).get("class_bias")
    if bias is not None:
        probs = apply_class_bias(probs, bias, renormalize=True)
    return names or [], probs


def run_infer(cfg: dict, ckpt_path: str | Path, out_csv: str | Path | None = None) -> Path:
    names, probs = predict_proba(cfg, ckpt_path)
    infer_cfg = cfg.get("infer", {})
    template_path = cfg.get("data", {}).get("template_path")
    if template_path and Path(template_path).exists():
        _, template_names = read_template(template_path)
        if set(template_names) == set(names):
            original_names = names
            names = template_names
            index = {name: i for i, name in enumerate(original_names)}
            probs = np.stack([probs[index[name]] for name in names], axis=0)
    else:
        names = image_names_from_dir(cfg["data"]["test_image_dir"])

    probs_path = Path(infer_cfg.get("probs_path", "outputs/infer/probs.npy"))
    probs_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(probs_path, probs)
    probs_path.with_suffix(".names.txt").write_text("\n".join(names), encoding="utf-8")

    preds = probs.argmax(axis=1)
    csv_path = Path(out_csv or infer_cfg.get("out_csv", "outputs/infer/submission.csv"))
    return write_submission(names, preds, csv_path, template_path=template_path, strict_template=bool(template_path))
