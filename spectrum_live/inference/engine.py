"""
InferenceEngine — the detection brain.

Loads the existing SPECTRUM YOLO weights (DS2-trained military model by
default, generic YOLO fallback) and runs detection on each frame. Optionally
applies the SPECTRUM scene-restoration preprocessing and a thermal-signature
estimate, then assigns a threat level per detection.
"""
from __future__ import annotations

import logging
import time
from typing import List

import numpy as np

from ..config import InferenceConfig, PERSON_CLASSES
from .types import Detection
from .enhancement import enhance_frame
from .outline import polygon_centroid, simplify_polygon, to_wire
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
        self.task = getattr(self._model, "task", "detect")
        self.is_seg = self.task == "segment"
        if str(self.cfg.model_path).endswith(".pt"):
            # YOLO26 heads carry a one-to-one (NMS-free) branch -> nms=False selects it.
            head = getattr(getattr(self._model, "model", None), "model", [None])[-1]
            self.end2end = bool(getattr(head, "one2one_cv2", None) is not None)
        else:
            # Exported formats: probe once, then read the backend's head selection.
            self._model.predict(np.zeros((640, 640, 3), np.uint8),
                                conf=self.cfg.confidence_threshold, imgsz=640,
                                device=self.cfg.device, verbose=False)
            ab = getattr(getattr(self._model, "predictor", None), "model", None)
            self.end2end = bool(getattr(ab, "end2end", False))
        self.last_timing: dict = {}
        logger.info("Model loaded with %d classes (task=%s, end2end=%s)",
                    len(self._model_names), self.task, self.end2end)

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
        t0 = time.perf_counter()
        frame = enhance_frame(image) if self.cfg.enable_enhancement else image
        t1 = time.perf_counter()

        kw = {"nms": False} if self.end2end else {"iou": self.cfg.iou_threshold}
        results = self._model(
            frame,
            conf=self.cfg.confidence_threshold,
            imgsz=self.cfg.img_size,
            rect=False,
            max_det=self.cfg.max_det,
            device=self.cfg.device,
            verbose=False,
            **kw,
        )

        detections: List[Detection] = []
        ul_speed = {}
        h, w = image.shape[:2]
        t2 = time.perf_counter()
        for result in results:
            ul_speed = getattr(result, "speed", {}) or ul_speed
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            t2 = time.perf_counter()
            polys = None
            if (self.is_seg and self.cfg.enable_masks
                    and getattr(result, "masks", None) is not None):
                polys = result.masks.xy
            for i in range(len(xyxy)):
                cid = int(clss[i])
                cname = self._model_names.get(cid, f"class_{cid}")
                conf = float(confs[i])
                bbox = [float(v) for v in xyxy[i]]
                polygon, ground = None, None
                if polys is not None and len(polys[i]) >= 3:
                    c = polygon_centroid(polys[i])
                    if c is not None:
                        ground = [c[0], c[1]]
                    polygon = to_wire(
                        simplify_polygon(polys[i], self.cfg.poly_eps_px,
                                         self.cfg.poly_max_vertices), w, h)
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
                    polygon=polygon,
                    ground_point=ground or [(bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0],
                ))
        t3 = time.perf_counter()
        self.last_timing = {
            "enhance_ms": (t1 - t0) * 1e3,
            "model_ms": (t2 - t1) * 1e3,
            "outline_ms": (t3 - t2) * 1e3,
            "ul_pre_ms": float(ul_speed.get("preprocess", 0.0)),
            "ul_inf_ms": float(ul_speed.get("inference", 0.0)),
            "ul_post_ms": float(ul_speed.get("postprocess", 0.0)),
        }
        return detections
