import librosa
import numpy as np


class AudioFeatureExtractor:
    def extract(self, audio_path: str) -> dict:
        try:
            y, sr = librosa.load(audio_path, sr=None)
        except Exception:
            return {}
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        rms = float(np.mean(librosa.feature.rms(y=y)))
        onsets = librosa.onset.onset_detect(y=y, sr=sr)
        dur_min = librosa.get_duration(y=y, sr=sr) / 60.0
        wpm = round((len(onsets) / 1.5) / max(dur_min, 0.01), 1)
        return {"tempo_bpm": float(tempo), "rms_energy": rms, "est_wpm": wpm}
