from pathlib import Path


class PlayerDetector:
    """Wrapper around the existing YOLO weights; does not train or modify them."""

    DEFAULT_THRESHOLDS = {0: 0.25, 1: 0.65, 2: 0.40, 3: 0.50}
    CLASS_NAMES = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}

    def __init__(self, weights_path="models/player_detector.pt", thresholds=None, device=None):
        path = Path(weights_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {path}. Place player_detector.pt in models/ "
                "or select the correct weights path in the sidebar."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError("Ultralytics is not installed. Run: pip install ultralytics") from exc
        self.model = YOLO(str(path))
        self.thresholds = dict(self.DEFAULT_THRESHOLDS)
        if thresholds:
            self.thresholds.update({int(k): float(v) for k, v in thresholds.items()})
        self.device = device

    def track_frame(self, frame, tracker=None, persist=True, iou=0.45):
        """Run one tracking step and return detections passing class-specific thresholds."""
        if tracker is None:
            tracker = str(Path(__file__).resolve().parents[1] / "tracking" / "bytetrack_custom.yaml")
        results = self.model.track(
            source=frame,
            persist=persist,
            tracker=tracker,
            conf=min(self.thresholds.values()),
            iou=iou,
            classes=[0, 1, 2, 3],
            device=self.device,
            verbose=False,
        )
        result = results[0]
        detections = []
        if result.boxes is None:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        scores = result.boxes.conf.cpu().numpy()
        ids = result.boxes.id
        track_ids = ids.int().cpu().tolist() if ids is not None else [None] * len(boxes)

        for box, class_id, score, track_id in zip(boxes, classes, scores, track_ids):
            if score < self.thresholds.get(int(class_id), 0.5):
                continue
            x1, y1, x2, y2 = [float(v) for v in box]
            detections.append({
                "track_id": int(track_id) if track_id is not None else None,
                "class_id": int(class_id),
                "class_name": (self.model.names.get(int(class_id), self.CLASS_NAMES.get(int(class_id), "unknown"))
                               if isinstance(self.model.names, dict) else self.model.names[int(class_id)]),
                "confidence": float(score),
                "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
                "center_x": (x1 + x2) / 2.0,
                "center_y": (y1 + y2) / 2.0,
                "footpoint_x": (x1 + x2) / 2.0,
                "footpoint_y": y2,
            })
        return detections
