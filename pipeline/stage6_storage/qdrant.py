import uuid
import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import config

COLLECTION = "katbook_segments"
VECTOR_DIM = 384


class QdrantIndexer:
    def __init__(self):
        if config.IS_KAGGLE:
            db_path = os.path.join(config.WORK_DIR, "qdrant_db")
            os.makedirs(db_path, exist_ok=True)
            self.client = QdrantClient(path=db_path)
            print(f"[Qdrant] local file mode → {db_path}")
        else:
            self.client = QdrantClient(url=config.QDRANT_URL)

        existing = [c.name for c in self.client.get_collections().collections]
        if COLLECTION not in existing:
            self.client.create_collection(
                collection_name=COLLECTION,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
        print(f"[Qdrant] collection={COLLECTION} ready")

    def index(self, video_id: str, seg_index: int, embedding: list,
              tag: dict, start: float, end: float, transcript: str = ""):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{video_id}_{seg_index}"))
        self.client.upsert(
            collection_name=COLLECTION,
            points=[PointStruct(
                id=point_id,
                vector=embedding,
                payload={"video_id": video_id, "segment_index": seg_index,
                         "start_time": start, "end_time": end,
                         "topic": tag.get("topic"), "subject": tag.get("subject"),
                         "difficulty": tag.get("difficulty"), "tags": tag.get("tags", []),
                         # api/main.py search + chat read these back — without them
                         # every search result and chat context excerpt is empty.
                         "transcript": transcript, "summary": tag.get("summary", "")},
            )],
        )