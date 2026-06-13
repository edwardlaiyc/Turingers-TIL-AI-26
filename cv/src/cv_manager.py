"""CV manager: YOLOv8l with noise augmentation training."""

import io
import logging
from typing import Any

import torch
from PIL import Image
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = "best_yolo.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONF = 0.15


class CVManager:

    def __init__(self):
        logger.info("Loading YOLOv8l on device: %s", DEVICE)
        self.model = YOLO(MODEL_PATH)
        self.model.to(DEVICE)

    def cv(self, image: bytes) -> list[dict[str, Any]]:
        return self.cv_batch([image])[0]

    def cv_batch(self, images: list[bytes]) -> list[list[dict[str, Any]]]:
        return [self._detect(img) for img in images]

    def _detect(self, image_bytes: bytes) -> list[dict[str, Any]]:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        result = self.model(
            [img], imgsz=1280, conf=CONF, half=True, verbose=False,
            device=DEVICE, agnostic_nms=True, iou=0.6,
        )[0]
        out = []
        for i in range(len(result.boxes)):
            x1, y1, x2, y2 = result.boxes.xyxy[i].tolist()
            out.append({
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "category_id": int(result.boxes.cls[i].item()),
                "score": float(result.boxes.conf[i].item()),
            })
        return out
