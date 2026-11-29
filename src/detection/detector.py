"""Thin wrapper around a YOLO model so the rest of the code does not depend on Ultralytics."""
from dataclasses import dataclass

from ultralytics import YOLO


@dataclass
class Detection:
    cls_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def height(self) -> float:
        return self.y2 - self.y1


class Detector:
    """Works with .pt and .onnx weights (same code, Ultralytics picks the backend)."""

    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 640, device=None):
        self.model = YOLO(weights, task="detect")
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def predict(self, image_bgr):
        result = self.model.predict(
            image_bgr, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        names = result.names
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                Detection(names[int(box.cls[0])], float(box.conf[0]), x1, y1, x2, y2)
            )
        return detections
