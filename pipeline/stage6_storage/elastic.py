from datetime import datetime
import config

INDEX   = "katbook_segments"
# "english" analyzer applies English stemming/stopwords to every document — actively
# hurts relevance for Tamil/Hindi/Telugu content instead of being neutral (KAVES gap
# analysis §2.1). "standard" is language-agnostic. ES ships a built-in "hindi"
# analyzer (used via the .hi sub-field below) but has none for Tamil or Telugu, so
# those fall back to "standard" until that's addressed.
MAPPING = {"mappings": {"properties": {
    "video_id":      {"type": "keyword"},
    "segment_index": {"type": "integer"},
    "start_time":    {"type": "float"},
    "end_time":      {"type": "float"},
    "language":      {"type": "keyword"},
    "transcript":    {"type": "text", "analyzer": "standard",
                       "fields": {"en": {"type": "text", "analyzer": "english"},
                                  "hi": {"type": "text", "analyzer": "hindi"}}},
    "subject":       {"type": "keyword"},
    "topic":         {"type": "keyword"},
    "difficulty":    {"type": "keyword"},
    "tags":          {"type": "keyword"},
    "summary":       {"type": "text", "analyzer": "standard",
                       "fields": {"en": {"type": "text", "analyzer": "english"},
                                  "hi": {"type": "text", "analyzer": "hindi"}}},
    "confidence":    {"type": "float"},
    "created_at":    {"type": "date"},
}}}


class ElasticsearchIndexer:
    def __init__(self):
        if config.IS_KAGGLE:
            self._skip = True
            print("[Elasticsearch] skipped on Kaggle (full-text search via Qdrant payload filters)")
            return
        self._skip = False
        from elasticsearch import Elasticsearch
        self.es = Elasticsearch(config.ES_URL)
        if not self.es.indices.exists(index=INDEX):
            self.es.indices.create(index=INDEX, body=MAPPING)
        print(f"[Elasticsearch] index={INDEX} ready")

    def index(self, video_id: str, seg_index: int, start: float, end: float,
              transcript: str, tag: dict, confidence: float, language: str = "en"):
        if self._skip:
            return
        self.es.index(index=INDEX, id=f"{video_id}_{seg_index}", document={
            "video_id": video_id, "segment_index": seg_index,
            "start_time": start, "end_time": end, "transcript": transcript,
            "language": language,
            "subject": tag.get("subject"), "topic": tag.get("topic"),
            "difficulty": tag.get("difficulty"), "tags": tag.get("tags", []),
            "summary": tag.get("summary"), "confidence": confidence,
            "created_at": datetime.utcnow().isoformat(),
        })