from pathlib import Path
import subprocess

VIDEO_DIR = Path("data/videos")
AUDIO_DIR = Path("data/audio")

AUDIO_DIR.mkdir(parents=True, exist_ok=True)


def extract_audio(video_path: Path):
    audio_path = AUDIO_DIR / f"{video_path.stem}.wav"

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(audio_path),
    ]

    subprocess.run(command, check=True)

    return audio_path


if __name__ == "__main__":
    videos = list(VIDEO_DIR.glob("*.mp4"))

    if not videos:
        print("No videos found.")
    else:
        for video in videos:
            print(f"Processing: {video.name}")
            audio = extract_audio(video)
            print(f"Created: {audio}")