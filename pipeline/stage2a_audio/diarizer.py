from pyannote.audio import Pipeline
import config


class Diarizer:
    def __init__(self, hf_token: str):
        model = config.DIARIZATION_MODEL
        self.pipeline = Pipeline.from_pretrained(
            model,
            use_auth_token=hf_token,
        )
        if config.DIARIZATION_DEVICE == "cuda":
            import torch
            self.pipeline.to(torch.device("cuda"))
        print(f"[Diarizer] {model} loaded device={config.DIARIZATION_DEVICE}")

    def diarize(self, audio_path: str) -> list:
        diarization = self.pipeline(audio_path)
        events = [
            {"start": turn.start, "end": turn.end, "speaker": speaker}
            for turn, _, speaker in diarization.itertracks(yield_label=True)
        ]
        n_speakers = len({e["speaker"] for e in events})
        print(f"[Diarizer] {len(events)} speaker turns, {n_speakers} speakers")
        return events
