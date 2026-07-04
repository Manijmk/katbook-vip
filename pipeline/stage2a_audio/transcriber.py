from faster_whisper import WhisperModel
import config


class Transcriber:
    def __init__(self):
        self.model = WhisperModel(
            config.WHISPER_MODEL,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE,
        )
        print(f"[Transcriber] model={config.WHISPER_MODEL} "
              f"device={config.WHISPER_DEVICE} compute={config.WHISPER_COMPUTE}")

    def transcribe(self, audio_path: str, domain_glossary: list = None) -> list:
        initial_prompt = ", ".join(domain_glossary[:50]) if domain_glossary else None

        segments, info = self.model.transcribe(
            audio_path,
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
            best_of=5,
            initial_prompt=initial_prompt,
            condition_on_previous_text=True,
            temperature=[0.0, 0.2, 0.4],
        )
        result = [
            {
                "text":     seg.text.strip(),
                "start":    seg.start,
                "end":      seg.end,
                "words":    [{"word": w.word, "start": w.start, "end": w.end}
                             for w in (seg.words or [])],
                "language": info.language,
            }
            for seg in segments
        ]
        print(f"[Transcriber] {len(result)} segments lang={info.language}")
        return result
