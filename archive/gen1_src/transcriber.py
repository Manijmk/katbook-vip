from pathlib import Path
import json
import whisper

AUDIO_DIR = Path("data/audio")
TRANSCRIPT_DIR = Path("data/transcripts")

TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Whisper model...")
model = whisper.load_model("base")


def transcribe(audio_file: Path):
    print(f"Transcribing: {audio_file.name}")

    result = model.transcribe(str(audio_file))

    output_file = TRANSCRIPT_DIR / f"{audio_file.stem}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Saved transcript: {output_file}")

    return result


if __name__ == "__main__":
    audio_files = list(AUDIO_DIR.glob("*.wav"))

    if not audio_files:
        print("No audio files found.")
    else:
        for audio in audio_files:
            transcribe(audio)