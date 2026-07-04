from pathlib import Path

VIDEO_DIR = Path("data/videos")

videos = list(VIDEO_DIR.glob("*.mp4"))

print(f"Found {len(videos)} video(s):")

for video in videos:
    print(video.name)