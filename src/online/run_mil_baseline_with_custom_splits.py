#!/usr/bin/env python3
"""
Run ABMIL / CLAM / TransMIL with custom split files and output directories.

This wrapper imports the original training scripts by path, overrides their
global configuration, then calls their original main() routine.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path


MODEL_SCRIPT_MAP = {
    "abmil": str(Path(__file__).resolve().parents[1] / "level" / "ABMIL_train.py"),
    "clam": str(Path(__file__).resolve().parents[1] / "level" / "CLAM_train.py"),
    "transmil": str(Path(__file__).resolve().parents[1] / "level" / "TransMIL_train.py"),
}


def load_module(module_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser(description="Run MIL baseline with custom split file")
    parser.add_argument("--model", type=str, required=True, choices=sorted(MODEL_SCRIPT_MAP.keys()))
    parser.add_argument("--splits-file", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--feat-dir", type=str, default=None)
    parser.add_argument("--label-csv", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    module_path = MODEL_SCRIPT_MAP[args.model]
    module_name = f"{args.model}_custom_runner_module"
    module = load_module(module_path, module_name)

    module.SPLITS_FILE = args.splits_file
    module.OUTPUT_DIR = args.output_dir

    if args.epochs is not None and hasattr(module, "EPOCHS"):
        module.EPOCHS = args.epochs
    if args.feat_dir is not None and hasattr(module, "FEAT_DIR"):
        module.FEAT_DIR = args.feat_dir
    if args.label_csv is not None and hasattr(module, "LABEL_CSV"):
        module.LABEL_CSV = args.label_csv
    if args.seed is not None and hasattr(module, "RANDOM_SEED"):
        module.RANDOM_SEED = args.seed

    print("=" * 60)
    print("MIL custom wrapper")
    print("=" * 60)
    print(f"model      : {args.model}")
    print(f"script     : {module_path}")
    print(f"splits     : {module.SPLITS_FILE}")
    print(f"output_dir : {module.OUTPUT_DIR}")
    if hasattr(module, "EPOCHS"):
        print(f"epochs     : {module.EPOCHS}")
    if hasattr(module, "FEAT_DIR"):
        print(f"feat_dir   : {module.FEAT_DIR}")
    if hasattr(module, "LABEL_CSV"):
        print(f"label_csv  : {module.LABEL_CSV}")
    if hasattr(module, "RANDOM_SEED"):
        print(f"seed       : {module.RANDOM_SEED}")
    print("=" * 60)

    module.main()


if __name__ == "__main__":
    main()
