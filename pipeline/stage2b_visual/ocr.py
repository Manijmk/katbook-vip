from paddleocr import PaddleOCR
import config


class FrameOCR:
    def __init__(self):
        self.model = PaddleOCR(
            use_angle_cls=True, lang=config.OCR_LANG,
            use_gpu=config.PADDLE_USE_GPU, show_log=False
        )
        mode = "GPU" if config.PADDLE_USE_GPU else "CPU"
        print(f"[FrameOCR] PaddleOCR v4 lang={config.OCR_LANG} ({mode})")

    def extract(self, image_path: str, min_conf: float = 0.70) -> list:
        result = self.model.ocr(image_path, cls=True)
        if not result or not result[0]:
            return []
        return [line[1][0] for block in result
                for line in block if line[1][1] >= min_conf]

    @staticmethod
    def laplacian_variance(image_path: str) -> float:
        import cv2
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0.0
        return float(cv2.Laplacian(img, cv2.CV_64F).var())
