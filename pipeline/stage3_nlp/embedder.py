from sentence_transformers import SentenceTransformer
import numpy as np

WINDOW_SECONDS = 30


class SegmentEmbedder:
    def __init__(self):
        # Katbook needs Tamil/Hindi/Telugu alongside English; multi-qa-MiniLM-L6-cos-v1
        # is English-only. paraphrase-multilingual-MiniLM-L12-v2 covers 50+ languages
        # (built on XLM-R, includes Hindi/Tamil/Telugu) and is still 384-dim, so no
        # Qdrant collection migration is needed.
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        print("[Embedder] paraphrase-multilingual-MiniLM-L12-v2 ready")

    def embed(self, text: str) -> list:
        """Embed a single string of text directly — used to embed each FINAL
        segment's own transcript at storage time. NOT interchangeable with
        embed_windows() below: those windows are fixed ~30s chunks used only
        to feed TemporalSegmenter's boundary detection, and end up a different
        count/alignment than the segments TemporalSegmenter actually produces
        (which merge/split those windows). Indexing into embed_windows()'s
        output by final-segment position was silently storing the wrong
        segment's embedding in Qdrant for any video where segmentation didn't
        exactly preserve window boundaries — i.e. almost all of them."""
        if not text or not text.strip():
            return [0.0] * 384
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()

    def embed_windows(self, transcript: list, ocr_by_time: dict = None) -> list:
        if not transcript:
            return []
        windows = self._chunk(transcript)
        if not windows:
            return []

        # Enrich each window's text with OCR from frames that fall within it.
        # This grounds the embedding in both spoken AND on-screen content.
        if ocr_by_time:
            for w in windows:
                frame_ocr = " ".join(
                    text for ts, text in ocr_by_time.items()
                    if w["start"] <= ts <= w["end"] and text.strip()
                )
                if frame_ocr:
                    w["text"] = f"{w['text'].strip()} [VISUAL: {frame_ocr}]"

        texts = [w["text"] for w in windows]
        embs  = self.model.encode(texts, normalize_embeddings=True, batch_size=16)
        for w, e in zip(windows, embs):
            w["embedding"] = e.tolist()
        return windows

    def _chunk(self, segs: list) -> list:
        windows, cur = [], {"text": "", "start": 0.0, "end": 0.0}
        for seg in segs:
            if seg["start"] - cur["start"] >= WINDOW_SECONDS and cur["text"]:
                windows.append(cur)
                cur = {"text": seg["text"], "start": seg["start"], "end": seg["end"]}
            else:
                cur["text"] += " " + seg["text"]
                cur["end"]   = seg["end"]
        if cur["text"].strip():
            windows.append(cur)
        return windows