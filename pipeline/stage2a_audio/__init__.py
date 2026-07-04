import json
import os
import config
from .transcriber import Transcriber
from .features import AudioFeatureExtractor


class AudioAnalyzer:
    def __init__(self, hf_token: str = None):
        self.transcriber = Transcriber()
        self.feat = AudioFeatureExtractor()
        self._diarizer = None
        if config.DIARIZATION_ENABLED and hf_token:
            from .diarizer import Diarizer
            self._diarizer = Diarizer(hf_token)
        elif config.IS_DEV:
            print("[AudioAnalyzer] Diarization disabled in dev (DIARIZATION_ENABLED=False)")

    def run(self, demux: dict) -> dict:
        glossary = self._load_glossary()
        transcript = self.transcriber.transcribe(demux["audio_path"], domain_glossary=glossary)
        lang = transcript[0]["language"] if transcript else "en"
        speakers = self._diarizer.diarize(demux["audio_path"]) if self._diarizer else []
        audio_feats = self.feat.extract(demux["audio_path"])
        print(f"[AudioAnalyzer] {len(transcript)} segments lang={lang}")
        return {"transcript": transcript, "speakers": speakers,
                "audio_features": audio_feats, "language": lang}

    def _load_glossary(self) -> list:
        path = os.path.join(config.DOMAIN_DIR, "katbook_glossary.json")
        try:
            with open(path) as f:
                return json.load(f).get("terms", [])
        except FileNotFoundError:
            return []
