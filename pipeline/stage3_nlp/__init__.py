import config
from .ner import NERExtractor
from .keywords import KeywordExtractorHybrid
from .embedder import SegmentEmbedder


class NLPEnricher:
    def __init__(self):
        self.ner      = NERExtractor()
        self.keywords = KeywordExtractorHybrid()
        self.embedder = SegmentEmbedder()

    def run(self, transcript_text: str, visual_result: list,
            transcript: list = None, language: str = "en") -> dict:
        ocr_text = " ".join(t for f in visual_result for t in f.get("ocr_text", []))
        combined = f"{transcript_text} {ocr_text}".strip()

        entities = self.ner.extract(combined, language=language) if combined else []
        kws      = self.keywords.extract(combined, language=language) if combined else []

        # Build a {timestamp -> ocr_text} map so embedder can attach visual
        # context to whichever time-window each frame falls in.
        ocr_by_time = {
            f["timestamp"]: " ".join(f.get("ocr_text", []))
            for f in visual_result
            if f.get("ocr_text")
        }

        # Use real timestamped segments when available so windows carry
        # accurate start/end times for downstream segmentation.
        if transcript:
            segs = transcript
        elif transcript_text:
            segs = [{"text": transcript_text, "start": 0.0, "end": 9999.0}]
        else:
            segs = []

        windows = self.embedder.embed_windows(segs, ocr_by_time=ocr_by_time)

        result = {
            "entities":           entities,
            "keywords":           kws,
            "embedded_windows":   windows,
            "segment_embeddings": [w["embedding"] for w in windows],
            "ocr_by_time":        ocr_by_time,
        }
        print(f"[NLP] keywords={len(kws)} entities={len(entities)} windows={len(windows)}")
        return result