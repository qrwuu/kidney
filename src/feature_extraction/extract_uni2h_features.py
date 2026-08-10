#!/usr/bin/env python3
"""Extract UNI2-h patch embeddings into downstream-compatible .npz files.

The UNI2-h weights are not distributed with this repository. Obtain the
checkpoint from the original provider and pass its local path with
`--checkpoint`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def build_uni2h_model(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    timm_kwargs = {
        "img_size": 224,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": timm.layers.SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }
    model = timm.create_model("vit_giant_patch14_224", **timm_kwargs)
    state = torch.load(checkpoint, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict):
        state = {str(k).removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    model.to(device)
    return model


def build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def discover_images(image_dir: Path, recursive: bool) -> list[Path]:
    iterator = image_dir.rglob("*") if recursive else image_dir.iterdir()
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def output_path_for(
    image_path: Path,
    image_dir: Path,
    output_dir: Path,
    preserve_subdirs: bool,
) -> Path:
    if preserve_subdirs:
        relative = image_path.relative_to(image_dir).with_suffix(".npz")
        return output_dir / relative
    return output_dir / f"{image_path.stem}.npz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract UNI2-h embeddings for patch images."
    )
    parser.add_argument("--image-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", default=None, help="Example: cuda:0 or cpu")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--preserve-subdirs", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image_dir.is_dir():
        raise FileNotFoundError(f"image directory not found: {args.image_dir}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")

    device_name = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = build_uni2h_model(args.checkpoint, device)
    transform = build_transform()
    image_paths = discover_images(args.image_dir, recursive=args.recursive)
    if not image_paths:
        raise RuntimeError(f"no patch images found in {args.image_dir}")

    for image_path in tqdm(image_paths, desc="Extracting UNI2-h features"):
        out_path = output_path_for(
            image_path=image_path,
            image_dir=args.image_dir,
            output_dir=args.output_dir,
            preserve_subdirs=args.preserve_subdirs,
        )
        if out_path.exists() and not args.overwrite:
            continue
        out_path.parent.mkdir(parents=True, exist_ok=True)

        image = Image.open(image_path).convert("RGB")
        tensor = transform(image).unsqueeze(0).to(device)
        with torch.inference_mode():
            embedding = model(tensor).detach().cpu().numpy().squeeze(0).astype(np.float32)
        np.savez_compressed(out_path, embedding)


if __name__ == "__main__":
    main()

