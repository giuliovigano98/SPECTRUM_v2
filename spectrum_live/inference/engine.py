"""
InferenceEngine — the detection brain.

Loads the existing SPECTRUM YOLO weights (DS2-trained military model by
default, generic YOLO fallback) and runs detection on each frame. Optionally
applies the SPECTRUM scene-restoration preprocessing and a thermal-signature
estimate, then assigns a threat level per detection.
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np

from ..config import InferenceConfig, PERSON_CLASSES
from .types import Detection
from .enhancement import enhance_frame
from .thermal import estimate_signature

logger = logging.getLogger(__name__)

# Classes considered inherently higher-threat for scoring.
_MILITARY_HINTS = ("military", "weapon", "tank", "artillery", "warship", "aircraft")


class InferenceEngine:
    def __init__(self, cfg: InferenceConfig):
        self.cfg = cfg
        self._model = None
        self._model_names = dict(cfg.class_names)
        self._load_model()

    def _load_model(self) -> None:
        from ultralytics import YOLO  # imported lazily so import-time is cheap
        logger.info("Loading detection model: %s (device=%s)",
                    self.cfg.model_path, self.cfg.device)
        self._model = YOLO(self.cfg.model_path)
        # Prefer the model's own class names if present (generic YOLO ships COCO).
        names = getattr(self._model, "names", None)
        if names:
            self._model_names = {int(k): str(v) for k, v in names.items()}
        logger.info("Model loaded with %d classes", len(self._model_names))

    # -- threat scoring ----------------------------------------------------
    def _threat_level(self, class_name: str, confidence: float) -> str:
        name = class_name.lower()
        military = any(h in name for h in _MILITARY_HINTS)
        if military and confidence >= 0.8:
            return "critical"
        if military and confidence >= 0.6:
            return "high"
        if confidence >= 0.8:
            return "medium"
        return "low"

    # -- main entry --------------------------------------------------------
    def infer(self, image: np.ndarray) -> List[Detection]:
        """Run detection on a BGR frame; return a list of Detections."""
        frame = enhance_frame(image) if self.cfg.enable_enhancement else image

        results = self._model(
            frame,
            conf=self.cfg.confidence_threshold,
            iou=self.cfg.iou_threshold,
            imgsz=self.cfg.img_size,
            device=self.cfg.device,
            verbose=False,
        )

        detections: List[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                cid = int(clss[i])
                cname = self._model_names.get(cid, f"class_{cid}")
                conf = float(confs[i])
                bbox = [float(v) for v in xyxy[i]]
                is_person = cname.lower() in PERSON_CLASSES
                thermal = (estimate_signature(image, bbox)
                           if self.cfg.enable_thermal else None)
                detections.append(Detection(
                    class_id=cid,
                    class_name=cname,
                    confidence=conf,
                    bbox=bbox,
                    threat_level=self._threat_level(cname, conf),
                    is_person=is_person,
                    thermal_signature=thermal,
                ))
        return detections
