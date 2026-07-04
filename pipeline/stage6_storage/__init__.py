from .postgres import PostgresWriter
from .qdrant import QdrantIndexer
from .elastic import ElasticsearchIndexer


class StorageWriter:
    def __init__(self):
        self.pg      = PostgresWriter()
        self.qdrant  = QdrantIndexer()
        self.elastic = ElasticsearchIndexer()

    def write(self, video_id, index, start, end, transcript, tag, embedding, confidence,
              language="en"):
        pending_review = confidence < 0.5
        self.pg.write(video_id, index, start, end, transcript, tag, embedding, confidence)
        # Fabricated/low-confidence tags (topic="Unknown") stay in Postgres + review_queue
        # for QA, but don't surface in search/chat until a human has confirmed them.
        if not pending_review:
            self.qdrant.index(video_id, index, embedding, tag, start, end, transcript)
            self.elastic.index(video_id, index, start, end, transcript, tag, confidence, language)
