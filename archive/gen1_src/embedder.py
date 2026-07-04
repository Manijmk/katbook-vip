from pathlib import Path
import json
import pickle

from sentence_transformers import SentenceTransformer

TRANSCRIPT_DIR = Path("data/transcripts")
EMBEDDING_DIR = Path("data/embeddings")

EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

all_segments = []

for transcript_file in TRANSCRIPT_DIR.glob("*.json"):

    with open(transcript_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    for segment in data["segments"]:

        all_segments.append({
            "video": transcript_file.stem,
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

print(f"Loaded {len(all_segments)} transcript segments.")

texts = [s["text"] for s in all_segments]

embeddings = model.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True
)

with open(EMBEDDING_DIR / "segments.pkl", "wb") as f:
    pickle.dump(all_segments, f)

with open(EMBEDDING_DIR / "embeddings.pkl", "wb") as f:
    pickle.dump(embeddings, f)

print("Embeddings saved successfully.")