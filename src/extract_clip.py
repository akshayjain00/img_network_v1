from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class ClipContext:
    model: object
    processor: object
    device: str


def load_clip(model_name: str, device: str) -> ClipContext:
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:  # pragma: no cover - environment/setup path
        raise RuntimeError(
            "Missing CLIP dependencies. Install requirements.txt first."
        ) from exc

    processor = CLIPProcessor.from_pretrained(model_name, use_fast=True)
    model = CLIPModel.from_pretrained(model_name)
    model.to(device)
    model.eval()
    return ClipContext(model=model, processor=processor, device=device)


def embed_images(context: ClipContext, paths: list[Path], batch_size: int) -> np.ndarray:
    if not paths:
        return np.empty((0, 512), dtype=np.float32)

    import torch

    vectors: list[np.ndarray] = []
    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start : start + batch_size]
        images = []
        for path in batch_paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))

        inputs = context.processor(images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(context.device) for k, v in inputs.items()}

        with torch.no_grad():
            image_features = context.model.get_image_features(**inputs)

        vectors.append(image_features.detach().cpu().numpy().astype(np.float32))

    return np.vstack(vectors)


def embed_text(context: ClipContext, query: str) -> np.ndarray:
    import torch

    inputs = context.processor(text=[query], return_tensors="pt", padding=True)
    inputs = {k: v.to(context.device) for k, v in inputs.items()}

    with torch.no_grad():
        text_features = context.model.get_text_features(**inputs)

    return text_features.detach().cpu().numpy().astype(np.float32)[0]
