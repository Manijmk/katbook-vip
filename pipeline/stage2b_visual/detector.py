from ultralytics import YOLO
import config


class ObjectDetector:
    def __init__(self):
        self.model = YOLO(config.YOLO_MODEL)
        print(f"[ObjectDetector] {config.YOLO_MODEL} on {config.YOLO_DEVICE}")

    def detect(self, image_path: str, conf: float = 0.35) -> list:
        results = self.model(image_path, conf=conf, device=config.YOLO_DEVICE, verbose=False)
        out = []
        for r in results:
            for box in r.boxes:
                out.append({
                    "class":      self.model.names[int(box.cls)],
                    "confidence": float(box.conf),
                    "bbox":       box.xyxy[0].tolist(),
                })
        return out
