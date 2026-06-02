from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def parse_value(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except Exception:
        return raw


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    parts = key.split(".")
    cur = cfg
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        key, raw_value = item.split("=", 1)
        set_dotted(cfg, key, parse_value(raw_value))
    return cfg


def print_result(result: Any) -> None:
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("road-distress-grid")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--fold", type=int, default=0)
    train.add_argument("--all-folds", action="store_true")
    train.add_argument("--init-ckpt", default=None)
    train.add_argument("overrides", nargs="*")

    validate = sub.add_parser("validate")
    validate.add_argument("--config", required=True)
    validate.add_argument("--ckpt", required=True)
    validate.add_argument("--fold", type=int, default=0)
    validate.add_argument("overrides", nargs="*")

    infer = sub.add_parser("infer")
    infer.add_argument("--config", required=True)
    infer.add_argument("--ckpt", required=True)
    infer.add_argument("--out", default=None)
    infer.add_argument("overrides", nargs="*")

    ensemble = sub.add_parser("ensemble")
    ensemble.add_argument("--config", required=True)
    ensemble.add_argument("--inputs", nargs="+", required=True)
    ensemble.add_argument("--weights", nargs="*", type=float, default=None)
    ensemble.add_argument("--oof-input-groups", nargs="*", default=None)
    ensemble.add_argument("--oof-targets", nargs="*", default=None)
    ensemble.add_argument("--weight-step", type=float, default=0.05)
    ensemble.add_argument("--out", required=True)
    ensemble.add_argument("--out-probs", default=None)
    ensemble.add_argument("overrides", nargs="*")

    calibrate = sub.add_parser("calibrate")
    calibrate.add_argument("--config", required=True)
    calibrate.add_argument("--oof-probs", nargs="+", required=True)
    calibrate.add_argument("--oof-targets", nargs="+", required=True)
    calibrate.add_argument("--phase-probs", default=None)
    calibrate.add_argument("--out-dir", default="outputs/calibration")
    calibrate.add_argument("--out", default=None)
    calibrate.add_argument("--out-probs", default=None)
    calibrate.add_argument("overrides", nargs="*")

    pseudo = sub.add_parser("pseudo")
    pseudo.add_argument("--config", required=True)
    pseudo.add_argument("--probs", required=True)
    pseudo.add_argument("--vote-probs", nargs="*", default=None)
    pseudo.add_argument("--out-dir", default="outputs/pseudo")
    pseudo.add_argument("overrides", nargs="*")

    export = sub.add_parser("export_onnx")
    export.add_argument("--config", required=True)
    export.add_argument("--ckpt", required=True)
    export.add_argument("--out", required=True)
    export.add_argument("--opset", type=int, default=17)
    export.add_argument("overrides", nargs="*")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = apply_overrides(load_config(args.config), getattr(args, "overrides", []))

    if args.command == "train":
        from src.pipelines.train_module import train

        if args.init_ckpt:
            set_dotted(cfg, "train.init_ckpt_path", args.init_ckpt)
        print_result(train(cfg, fold=args.fold, all_folds=args.all_folds))
    elif args.command == "validate":
        from src.pipelines.train_module import validate_checkpoint

        print_result(validate_checkpoint(cfg, ckpt_path=args.ckpt, fold=args.fold))
    elif args.command == "infer":
        from src.pipelines.infer import run_infer

        print_result({"submission": run_infer(cfg, ckpt_path=args.ckpt, out_csv=args.out)})
    elif args.command == "ensemble":
        from src.pipelines.ensemble import run_ensemble

        print_result(
            {
                "submission": run_ensemble(
                    cfg,
                    inputs=args.inputs,
                    weights=args.weights,
                    out_csv=args.out,
                    out_probs=args.out_probs,
                    oof_input_groups=args.oof_input_groups,
                    oof_targets=args.oof_targets,
                    weight_step=args.weight_step,
                )
            }
        )
    elif args.command == "calibrate":
        from src.pipelines.calibrate import run_calibrate

        print_result(
            run_calibrate(
                cfg,
                oof_probs=args.oof_probs,
                oof_targets=args.oof_targets,
                phase_probs=args.phase_probs,
                out_dir=args.out_dir,
                out_csv=args.out,
                out_probs=args.out_probs,
            )
        )
    elif args.command == "pseudo":
        from src.pipelines.pseudo import run_pseudo

        print_result(run_pseudo(cfg, probs_path=args.probs, vote_probs=args.vote_probs, out_dir=args.out_dir))
    elif args.command == "export_onnx":
        from src.pipelines.export_onnx import export_onnx

        print_result({"onnx": export_onnx(cfg, ckpt_path=args.ckpt, out_path=args.out, opset=args.opset)})
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
