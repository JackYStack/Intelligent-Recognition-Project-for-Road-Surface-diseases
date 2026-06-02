from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from src.data.dataset import PseudoGridDataset, RoadGridDataset
from src.data.splitters import class_counts_for_label, ensure_folds, split_samples
from src.data.transforms import build_transforms
from src.losses.focal import MulticlassFocalLoss
from src.losses.ordinal import OrdinalExpectationLoss
from src.losses.soft_f1 import SoftF1Loss
from src.metrics.competition import competition_score, macro_f1_accuracy
from src.metrics.confusion import per_class_report
from src.models.factory import build_model
from src.utils.checkpointing import load_model_weights
from src.utils.seed import seed_everything
from src.utils.submission import write_submission

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import TensorBoardLogger, WandbLogger
except Exception:
    pl = None
    EarlyStopping = None
    ModelCheckpoint = None
    TensorBoardLogger = None
    WandbLogger = None


class CompositeGridLoss(nn.Module):
    def __init__(self, cfg: dict, num_classes: int = 4) -> None:
        super().__init__()
        loss_cfg = cfg.get("loss", {})
        self.ce_weight = float(loss_cfg.get("ce_weight", 1.0))
        self.focal_weight = float(loss_cfg.get("focal_weight", 1.0))
        self.soft_f1_weight = float(loss_cfg.get("soft_f1_weight", 0.2))
        self.ordinal_weight = float(loss_cfg.get("ordinal_weight", 0.0))
        class_weights = loss_cfg.get("class_weights")
        focal_alpha = loss_cfg.get("focal_alpha")
        self.register_buffer(
            "class_weights",
            torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None,
        )
        self.focal = MulticlassFocalLoss(gamma=float(loss_cfg.get("focal_gamma", 2.0)), alpha=focal_alpha)
        self.soft_f1 = SoftF1Loss(num_classes=num_classes)
        self.ordinal = OrdinalExpectationLoss(num_classes=num_classes)

    @staticmethod
    def _masked_mean(loss: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return loss.mean()
        mask = mask.to(device=loss.device, dtype=loss.dtype)
        return (loss * mask).sum() / mask.sum().clamp_min(1.0)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        soft_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        losses: dict[str, torch.Tensor] = {}
        total = logits.new_tensor(0.0)
        if self.ce_weight:
            if soft_target is not None:
                log_probs = F.log_softmax(logits, dim=1)
                soft = soft_target.to(device=logits.device, dtype=logits.dtype)
                ce = -(soft * log_probs)
                if self.class_weights is not None:
                    weights = self.class_weights.to(device=logits.device, dtype=logits.dtype).view(1, -1, 1, 1)
                    ce = ce * weights
                losses["ce"] = self._masked_mean(ce.sum(dim=1), mask)
            else:
                weight = self.class_weights.to(device=logits.device, dtype=logits.dtype) if self.class_weights is not None else None
                ce = F.cross_entropy(logits, target, weight=weight, reduction="none")
                losses["ce"] = self._masked_mean(ce, mask)
            total = total + self.ce_weight * losses["ce"]
        if self.focal_weight:
            losses["focal"] = self.focal(logits, target, mask=mask, soft_target=soft_target)
            total = total + self.focal_weight * losses["focal"]
        if self.soft_f1_weight:
            losses["soft_f1"] = self.soft_f1(logits, target, mask=mask, soft_target=soft_target)
            total = total + self.soft_f1_weight * losses["soft_f1"]
        if self.ordinal_weight:
            losses["ordinal"] = self.ordinal(logits, target, mask=mask, soft_target=soft_target)
            total = total + self.ordinal_weight * losses["ordinal"]
        losses["total"] = total
        return total, losses


if pl is not None:

    class RoadGridLightningModule(pl.LightningModule):
        def __init__(self, cfg: dict) -> None:
            super().__init__()
            self.cfg = cfg
            self.save_hyperparameters({"cfg": cfg})
            self.model = build_model(cfg)
            num_classes = int(cfg.get("data", {}).get("num_classes", 4))
            self.loss_fn = CompositeGridLoss(cfg, num_classes=num_classes)
            self.val_outputs: list[dict[str, torch.Tensor]] = []

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model(x)

        @staticmethod
        def _batch_loss_args(batch: dict, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor | None]:
            mask = batch.get("loss_mask")
            if mask is not None:
                mask = mask.to(device=device)
                if "loss_weight" in batch:
                    weight = batch["loss_weight"].to(device=device, dtype=mask.dtype).view(-1, 1, 1)
                    mask = mask * weight
            soft_target = batch.get("soft_target")
            if soft_target is not None:
                soft_target = soft_target.to(device=device)
            return mask, soft_target

        def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
            logits = self(batch["image"])
            target = batch["target"]
            mask, soft_target = self._batch_loss_args(batch, logits.device)
            loss, losses = self.loss_fn(logits, target, mask=mask, soft_target=soft_target)
            for name, value in losses.items():
                self.log(f"train_{name}", value, on_step=True, on_epoch=True, prog_bar=name == "total", sync_dist=True)
            pred = logits.argmax(dim=1)
            acc = (pred == target).float().mean()
            self.log("train_acc", acc, on_step=True, on_epoch=True, prog_bar=False, sync_dist=True)
            return loss

        def on_validation_epoch_start(self) -> None:
            self.val_outputs = []

        def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
            logits = self(batch["image"])
            target = batch["target"]
            mask, soft_target = self._batch_loss_args(batch, logits.device)
            loss, losses = self.loss_fn(logits, target, mask=mask, soft_target=soft_target)
            pred = logits.argmax(dim=1)
            self.val_outputs.append({"pred": pred.detach().cpu(), "target": target.detach().cpu()})
            self.log("val_loss", loss, on_epoch=True, prog_bar=True, sync_dist=True)
            for name, value in losses.items():
                self.log(f"val_{name}", value, on_epoch=True, prog_bar=False, sync_dist=True)
            return loss

        def on_validation_epoch_end(self) -> None:
            if not self.val_outputs:
                return
            preds = torch.cat([x["pred"] for x in self.val_outputs], dim=0).numpy()
            targets = torch.cat([x["target"] for x in self.val_outputs], dim=0).numpy()
            metrics = macro_f1_accuracy(targets, preds, num_classes=int(self.cfg.get("data", {}).get("num_classes", 4)))
            self.log("val_macro_f1", metrics["macro_f1"], prog_bar=True, sync_dist=True)
            self.log("val_accuracy", metrics["accuracy"], prog_bar=True, sync_dist=True)

        def predict_step(self, batch: dict, batch_idx: int, dataloader_idx: int = 0) -> dict[str, Any]:
            logits = self(batch["image"])
            probs = torch.softmax(logits, dim=1)
            output: dict[str, Any] = {"probs": probs.detach().float().cpu(), "image_name": batch["image_name"]}
            if "target" in batch:
                output["target"] = batch["target"].detach().cpu()
            return output

        def configure_optimizers(self):
            train_cfg = self.cfg.get("train", {})
            lr = float(train_cfg.get("lr", 3e-4))
            weight_decay = float(train_cfg.get("weight_decay", 0.05))
            optimizer_name = str(train_cfg.get("optimizer", "adamw")).lower()
            if optimizer_name == "sgd":
                optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
            else:
                optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
            if str(train_cfg.get("scheduler", "cosine")).lower() == "none":
                return optimizer
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(1, int(train_cfg.get("max_epochs", 30))),
                eta_min=float(train_cfg.get("min_lr", 1e-6)),
            )
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

else:

    class RoadGridLightningModule:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise ImportError("lightning is required for training. Install project/requirements.txt first.")


if pl is not None:

    class RoadGridDataModule(pl.LightningDataModule):
        def __init__(self, cfg: dict, fold: int | None = None) -> None:
            super().__init__()
            self.cfg = cfg
            self.fold = fold
            self.train_samples = []
            self.val_samples = []
            self.pseudo_count = 0

        def setup(self, stage: str | None = None) -> None:
            data_cfg = self.cfg["data"]
            samples = ensure_folds(data_cfg, seed=int(self.cfg.get("seed", 20260410)))
            self.train_samples, self.val_samples = split_samples(samples, self.fold)
            pseudo_cfg = self.cfg.get("pseudo", {})
            self.pseudo_count = 0
            if bool(pseudo_cfg.get("enabled", False)):
                labels_path = pseudo_cfg.get("labels_path")
                mask_path = pseudo_cfg.get("mask_path")
                if labels_path and mask_path and Path(labels_path).exists() and Path(mask_path).exists():
                    self.pseudo_count = int(np.load(labels_path, mmap_mode="r").shape[0])

        def _build_train_dataset(self):
            data_cfg = self.cfg["data"]
            train_transform = build_transforms(data_cfg, train=True)
            supervised = RoadGridDataset(samples=self.train_samples, transform=train_transform, require_labels=True)
            pseudo_cfg = self.cfg.get("pseudo", {})
            if not bool(pseudo_cfg.get("enabled", False)):
                return supervised
            labels_path = pseudo_cfg.get("labels_path")
            mask_path = pseudo_cfg.get("mask_path")
            probs_path = pseudo_cfg.get("probs_path")
            if not labels_path or not mask_path:
                return supervised
            pseudo = PseudoGridDataset(
                image_dir=pseudo_cfg.get("image_dir", data_cfg.get("test_image_dir")),
                labels_path=labels_path,
                mask_path=mask_path,
                probs_path=probs_path if probs_path and Path(probs_path).exists() else None,
                names_path=pseudo_cfg.get("names_path"),
                transform=train_transform,
                loss_weight=float(pseudo_cfg.get("loss_weight", 0.2)),
            )
            self.pseudo_count = len(pseudo)
            return ConcatDataset([supervised, pseudo])

        def _rare_cell_weights(self, dataset_len: int) -> list[float]:
            data_cfg = self.cfg.get("data", {})
            sampler_cfg = data_cfg.get("rare_cell_sampler", {})
            class1_gain = float(sampler_cfg.get("class1_gain", 16.0))
            positive_gain = float(sampler_cfg.get("positive_gain", 4.0))
            pseudo_weight = float(self.cfg.get("pseudo", {}).get("sampler_weight", 0.25))
            weights: list[float] = []
            for sample in self.train_samples:
                counts = class_counts_for_label(sample.label_path)
                positive = float(counts[1:].sum()) / 700.0
                class1 = float(counts[1]) / 700.0
                weights.append(1.0 + positive_gain * positive + class1_gain * class1)
            if dataset_len > len(weights):
                weights.extend([pseudo_weight] * (dataset_len - len(weights)))
            return weights

        def train_dataloader(self):
            data_cfg = self.cfg["data"]
            ds = self._build_train_dataset()
            sampler = None
            shuffle = True
            if str(data_cfg.get("sampler", "none")).lower() == "rare_cell":
                weights = torch.as_tensor(self._rare_cell_weights(len(ds)), dtype=torch.double)
                sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
                shuffle = False
            return DataLoader(
                ds,
                batch_size=int(data_cfg.get("batch_size", 4)),
                shuffle=shuffle,
                sampler=sampler,
                num_workers=int(data_cfg.get("num_workers", 4)),
                pin_memory=True,
                persistent_workers=int(data_cfg.get("num_workers", 4)) > 0,
            )

        def val_dataloader(self):
            data_cfg = self.cfg["data"]
            ds = RoadGridDataset(samples=self.val_samples, transform=build_transforms(data_cfg, train=False), require_labels=True)
            return DataLoader(
                ds,
                batch_size=int(data_cfg.get("val_batch_size", data_cfg.get("batch_size", 4))),
                shuffle=False,
                num_workers=int(data_cfg.get("num_workers", 4)),
                pin_memory=True,
                persistent_workers=int(data_cfg.get("num_workers", 4)) > 0,
            )

else:

    class RoadGridDataModule:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            raise ImportError("lightning is required for training. Install project/requirements.txt first.")


def _build_logger(cfg: dict, fold: int | None):
    logger_cfg = cfg.get("logger", {})
    output_dir = Path(cfg.get("output_dir", "outputs"))
    name = str(logger_cfg.get("name", "tensorboard")).lower()
    run_name = f"fold_{fold}" if fold is not None else "full"
    if name == "wandb":
        return WandbLogger(project=logger_cfg.get("wandb_project", "road-distress-grid"), name=run_name, save_dir=str(output_dir))
    return TensorBoardLogger(save_dir=str(output_dir / "logs"), name=run_name)


def _build_callbacks(cfg: dict, fold: int | None):
    train_cfg = cfg.get("train", {})
    fold_name = f"fold_{fold}" if fold is not None else "full"
    ckpt_dir = Path(cfg.get("output_dir", "outputs")) / "checkpoints" / fold_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    monitor = train_cfg.get("monitor", "val_macro_f1")
    mode = train_cfg.get("monitor_mode", "max")
    return [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="{epoch:03d}-{" + str(monitor) + ":.5f}",
            monitor=monitor,
            mode=mode,
            save_top_k=int(train_cfg.get("save_top_k", 2)),
            save_last=bool(train_cfg.get("save_last", True)),
        ),
        EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=int(train_cfg.get("early_stopping_patience", 8)),
            verbose=True,
        ),
    ]


def _build_trainer(cfg: dict, fold: int | None):
    if pl is None:
        raise ImportError("lightning is required for training. Install project/requirements.txt first.")
    train_cfg = cfg.get("train", {})
    trainer_kwargs: dict[str, Any] = {
        "max_epochs": int(train_cfg.get("max_epochs", 30)),
        "precision": train_cfg.get("precision", "16-mixed"),
        "accelerator": train_cfg.get("accelerator", "auto"),
        "devices": train_cfg.get("devices", "auto"),
        "strategy": train_cfg.get("strategy", "auto"),
        "accumulate_grad_batches": int(train_cfg.get("accumulate_grad_batches", 1)),
        "gradient_clip_val": float(train_cfg.get("gradient_clip_val", 0.0)),
        "deterministic": bool(train_cfg.get("deterministic", True)),
        "fast_dev_run": bool(train_cfg.get("fast_dev_run", False)),
        "enable_progress_bar": bool(train_cfg.get("enable_progress_bar", False)),
        "logger": _build_logger(cfg, fold),
        "callbacks": _build_callbacks(cfg, fold),
    }
    for key in ("limit_train_batches", "limit_val_batches", "limit_predict_batches"):
        if train_cfg.get(key) is not None:
            trainer_kwargs[key] = train_cfg[key]
    return pl.Trainer(**trainer_kwargs)


def _collect_predictions(pred_batches: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray | None]:
    names: list[str] = []
    probs = []
    targets = []
    for batch in pred_batches:
        names.extend(list(batch["image_name"]))
        probs.append(batch["probs"].numpy())
        if "target" in batch:
            targets.append(batch["target"].numpy())
    probs_np = np.concatenate(probs, axis=0)
    targets_np = np.concatenate(targets, axis=0) if targets else None
    return names, probs_np, targets_np


def save_oof(
    trainer,
    module,
    datamodule,
    cfg: dict,
    fold: int | None,
    ckpt_path: str | Path | None = "best",
) -> dict[str, float]:
    output_dir = Path(cfg.get("output_dir", "outputs")) / "oof" / (f"fold_{fold}" if fold is not None else "full")
    output_dir.mkdir(parents=True, exist_ok=True)
    predict_kwargs: dict[str, Any] = {"dataloaders": datamodule.val_dataloader()}
    if ckpt_path is not None:
        predict_kwargs["ckpt_path"] = str(ckpt_path)
    pred_batches = trainer.predict(module, **predict_kwargs)
    names, probs, targets = _collect_predictions(pred_batches)
    np.save(output_dir / "oof_probs.npy", probs)
    with (output_dir / "oof_image_names.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(names))
    preds = probs.argmax(axis=1)
    submission_path = write_submission(names, preds, output_dir / "oof_submission.csv", strict_template=False)
    metrics: dict[str, float] = {}
    if targets is not None:
        np.save(output_dir / "oof_targets.npy", targets)
        metrics = competition_score(
            y_true=targets,
            y_pred=preds,
            pred_csv=submission_path,
            backend_scorer_path=cfg.get("metrics", {}).get("backend_scorer_path"),
            num_classes=int(cfg.get("data", {}).get("num_classes", 4)),
        )
        detail = per_class_report(targets, preds, num_classes=int(cfg.get("data", {}).get("num_classes", 4)))
        np.save(output_dir / "confusion_matrix.npy", np.asarray(detail["confusion_matrix"], dtype=np.int64))
        metrics.update(
            {
                "per_class": detail["per_class"],
                "confusion_matrix": detail["confusion_matrix"],
                "true_counts": detail["true_counts"],
                "pred_counts": detail["pred_counts"],
            }
        )
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def train_fold(cfg: dict, fold: int | None = 0) -> dict[str, Any]:
    seed_everything(int(cfg.get("seed", 20260410)), deterministic=bool(cfg.get("train", {}).get("deterministic", True)))
    module = RoadGridLightningModule(cfg)
    init_ckpt = cfg.get("train", {}).get("init_ckpt_path")
    if init_ckpt:
        load_model_weights(module.model, init_ckpt, strict=bool(cfg.get("train", {}).get("init_ckpt_strict", False)))
    datamodule = RoadGridDataModule(cfg, fold=fold)
    trainer = _build_trainer(cfg, fold)
    trainer.fit(module, datamodule=datamodule)
    ckpt_for_oof = None if bool(cfg.get("train", {}).get("fast_dev_run", False)) else "best"
    metrics = save_oof(trainer, module, datamodule, cfg, fold, ckpt_path=ckpt_for_oof)
    return {"fold": fold, "best_model_path": trainer.checkpoint_callback.best_model_path, "metrics": metrics}


def train(cfg: dict, fold: int | None = 0, all_folds: bool = False) -> list[dict[str, Any]]:
    if all_folds:
        n_splits = int(cfg.get("data", {}).get("fold_count", 5))
        return [train_fold(cfg, fold=i) for i in range(n_splits)]
    return [train_fold(cfg, fold=fold)]


def validate_checkpoint(cfg: dict, ckpt_path: str | Path, fold: int | None = 0) -> list[dict[str, Any]]:
    seed_everything(int(cfg.get("seed", 20260410)))
    module = RoadGridLightningModule(cfg)
    datamodule = RoadGridDataModule(cfg, fold=fold)
    trainer = _build_trainer(cfg, fold)
    lightning_result = trainer.validate(module, datamodule=datamodule, ckpt_path=str(ckpt_path))
    oof_metrics = save_oof(trainer, module, datamodule, cfg, fold, ckpt_path=ckpt_path)
    return [{"lightning": lightning_result, "oof_metrics": oof_metrics}]
