from __future__ import annotations


def resolve_device() -> str:
    """Return the best available torch device: cuda -> mps -> cpu.

    Lazy-imports torch so model-free callers never trigger the import.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "cpu"
