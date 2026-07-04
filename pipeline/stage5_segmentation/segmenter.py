import numpy as np
from scipy.spatial.distance import cosine
from kneed import KneeLocator


class TemporalSegmenter:
    MIN_SEGMENT = 90  # seconds

    def segment(self, embedded_windows: list, speaker_events: list = None,
                visual_events: list = None) -> list:
        if not embedded_windows:
            return []
        if len(embedded_windows) == 1:
            return [{"start": embedded_windows[0]["start"], "end": embedded_windows[0]["end"]}]

        embeddings  = [w["embedding"] for w in embedded_windows]
        similarities = [1 - cosine(embeddings[i], embeddings[i + 1])
                        for i in range(len(embeddings) - 1)]

        kl = KneeLocator(list(range(len(similarities))), similarities,
                         curve="concave", direction="decreasing")
        threshold = kl.knee_y if kl.knee_y else float(np.percentile(similarities, 25))

        boundaries = [embedded_windows[0]["start"]]
        last_time  = embedded_windows[0]["start"]

        for i, sim in enumerate(similarities):
            t = embedded_windows[i + 1]["start"]
            gap = t - last_time
            signal_change = (self._event_near(t, speaker_events) or
                              self._event_near(t, visual_events))
            if sim < threshold and (gap >= self.MIN_SEGMENT or signal_change):
                boundaries.append(t)
                last_time = t

        boundaries.append(embedded_windows[-1]["end"])
        segs = [{"start": boundaries[i], "end": boundaries[i + 1]}
                for i in range(len(boundaries) - 1)]
        print(f"[Segmenter] {len(segs)} segments from {len(embedded_windows)} windows")
        return segs

    @staticmethod
    def _event_near(t: float, events: list, win: float = 5.0) -> bool:
        return bool(events and any(abs(e["start"] - t) <= win for e in events))
