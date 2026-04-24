"""基于 YOLOv8 的垃圾识别服务端（C/S 架构中的 Server 端）。"""

from __future__ import annotations

import io
import os
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from ultralytics import YOLO


@dataclass
class DetectionItem:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]


class GarbageClassifierService:
    """YOLOv8 推理服务封装。"""

    def __init__(self, model_path: str, confidence_threshold: float = 0.25) -> None:
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = YOLO(model_path)

    def predict(self, image_bytes: bytes) -> list[DetectionItem]:
        image = self._decode_image(image_bytes)
        if image is None:
            raise ValueError("无法解析图像，请确认上传的是有效图片文件。")

        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            verbose=False,
        )

        detections: list[DetectionItem] = []
        for result in results:
            names: dict[int, str] = result.names  # type: ignore[assignment]
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                xyxy = box.xyxy.squeeze().tolist()
                if not isinstance(xyxy, list):
                    xyxy = [float(xyxy)]

                detections.append(
                    DetectionItem(
                        class_id=cls_id,
                        class_name=names.get(cls_id, f"unknown_{cls_id}"),
                        confidence=round(conf, 4),
                        bbox_xyxy=[round(float(v), 2) for v in xyxy],
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    @staticmethod
    def _decode_image(image_bytes: bytes) -> Any:
        np_array = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(np_array, cv2.IMREAD_COLOR)


MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "models/garbage_yolov8.pt")
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))

app = FastAPI(title="YOLOv8 垃圾识别分类系统", version="1.0.0")


@app.on_event("startup")
def startup_event() -> None:
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"未找到模型文件: {MODEL_PATH}。请将训练好的 YOLOv8 模型放到该路径，"
            "或通过环境变量 YOLO_MODEL_PATH 指定。"
        )
    app.state.classifier = GarbageClassifierService(MODEL_PATH, CONF_THRESHOLD)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="仅支持上传图片文件。")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="空文件，无法识别。")

    try:
        detections = app.state.classifier.predict(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"推理失败: {exc}") from exc

    top1 = detections[0] if detections else None
    return JSONResponse(
        {
            "count": len(detections),
            "top1": top1.__dict__ if top1 else None,
            "detections": [d.__dict__ for d in detections],
        }
    )
