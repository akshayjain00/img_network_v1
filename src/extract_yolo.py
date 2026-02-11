from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.schemas import Detection


@dataclass
class YoloContext:
    model: object
    device: str


def load_yolo(model_name: str, device: str) -> YoloContext:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - environment/setup path
        raise RuntimeError(
            "Missing YOLO dependencies. Install requirements.txt first."
        ) from exc

    model = YOLO(model_name)
    return YoloContext(model=model, device=device)


def detect_objects(context: YoloContext, path: Path, conf_min: float) -> list[Detection]:
    results = context.model.predict(
        source=str(path),
        conf=conf_min,
        device=context.device,
        verbose=False,
    )

    if not results:
        return []

    result = results[0]
    names = result.names if hasattr(result, "names") else {}
    detections: list[Detection] = []

    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []

    for idx, box in enumerate(boxes):
        cls_id = int(box.cls.item())
        class_name = str(names.get(cls_id, cls_id)).strip().lower()
        confidence = float(box.conf.item())
        xyxy = box.xyxy[0].detach().cpu().tolist()
        center_x = (xyxy[0] + xyxy[2]) / 2.0
        center_y = (xyxy[1] + xyxy[3]) / 2.0

        detections.append(
            Detection(
                object_id=f"obj_{idx}",
                class_name=class_name,
                confidence=confidence,
                bbox_xyxy=[float(v) for v in xyxy],
                bbox_center_xy=[float(center_x), float(center_y)],
            )
        )

    return detections
