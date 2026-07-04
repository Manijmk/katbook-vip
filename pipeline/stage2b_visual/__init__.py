from pathlib import Path
from .classifier import SceneClassifier
from .detector import ObjectDetector
from .ocr import FrameOCR
from .captioner import FrameCaptioner
import config

QUALITY_THRESHOLD = 80  # Laplacian variance — skip blurry frames


class VisualAnalyzer:
    def __init__(self):
        self.classifier = SceneClassifier()
        self.detector   = ObjectDetector()
        self.ocr        = FrameOCR()
        self.captioner  = FrameCaptioner()

    def run(self, frames_dir: str, duration: float = None) -> list:
        frames = sorted(Path(frames_dir).glob("*.jpg"))
        if not frames:
            print("[VisualAnalyzer] No frames found")
            return []

        # Quality filter
        good = [f for f in frames if FrameOCR.laplacian_variance(str(f)) >= QUALITY_THRESHOLD]
        if not good:
            good = frames

        paths    = [str(f) for f in good]
        captions = self.captioner.caption_batch(paths)

        results = []
        for frame, caption in zip(good, captions):
            ts = self._frame_to_seconds(frame, duration)
            results.append({
                "frame":     frame.name,
                "timestamp": ts,
                "scene":     self.classifier.classify(str(frame)),
                "objects":   self.detector.detect(str(frame)),
                "ocr_text":  self.ocr.extract(str(frame)),
                "caption":   caption,
            })
        print(f"[VisualAnalyzer] processed {len(results)} frames")
        return results

    @staticmethod
    def change_events(results: list) -> list:
        """Scene-change and OCR slide-change timestamps, for TemporalSegmenter.

        Both signals are already computed per-frame above but were never fed into
        segmentation (KAVES gap analysis §2.3) — segment() only ever saw embedding
        drift + speaker change. A slide change or scene cut is a strong boundary
        signal on its own, independent of anything the audio said at that instant.
        """
        events = []
        prev_scene, prev_ocr = None, None
        for f in results:
            scene = f.get("scene", {}).get("dominant")
            ocr   = " ".join(f.get("ocr_text", []))
            if prev_scene is not None and scene != prev_scene:
                events.append({"start": f["timestamp"], "type": "scene_change"})
            if prev_ocr is not None and ocr != prev_ocr and (ocr or prev_ocr):
                events.append({"start": f["timestamp"], "type": "slide_change"})
            prev_scene, prev_ocr = scene, ocr
        return events

    @staticmethod
    def _frame_to_seconds(frame: Path, duration: float = None) -> float:
        # ffmpeg names frames frame_0001.jpg, frame_0002.jpg … (1-indexed)
        frame_num = int(frame.stem.split("_")[-1])
        if config.FRAME_SCENE_DETECT:
            # Scene-detected frames have no fixed interval; distribute evenly
            # as a best-effort approximation until exact pts metadata is stored.
            return float(frame_num - 1)
        return float((frame_num - 1) * config.FRAME_INTERVAL_SECS)
