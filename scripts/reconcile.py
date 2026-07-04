"""Cross-store consistency check: StorageWriter.write() fans a segment out to
Postgres, Qdrant, and Elasticsearch with no transaction across the three
(pipeline/stage6_storage/__init__.py). If the process dies between writes
(OOM kill, etc.) a segment can end up queryable in the timeline API but
invisible to semantic search, with nothing flagging it (KAVES gap analysis
§3.2). This compares per-video_id segment counts across all three stores and
reports drift, instead of that only turning up when a user notices.

Note: pending_review segments (fabricated/low-confidence, not yet QA'd) are
intentionally NOT in Qdrant/Elasticsearch — see pipeline/stage6_storage —
so this compares against the *cleared* Postgres count, not the raw count.

Usage: python -m scripts.reconcile [--video-id VIDEO_ID]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import psycopg2
import psycopg2.extras
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from elasticsearch import Elasticsearch
import config

QDRANT_COLLECTION = "katbook_segments"
ES_INDEX = "katbook_segments"


def _pg_counts(video_id: str = None) -> dict:
    conn = psycopg2.connect(config.POSTGRES_DSN, cursor_factory=psycopg2.extras.RealDictCursor)
    with conn, conn.cursor() as cur:
        if video_id:
            cur.execute("""SELECT video_id, COUNT(*) FILTER (WHERE NOT pending_review) AS n
                            FROM video_segments WHERE video_id = %s GROUP BY video_id""",
                       (video_id,))
        else:
            cur.execute("""SELECT video_id, COUNT(*) FILTER (WHERE NOT pending_review) AS n
                            FROM video_segments GROUP BY video_id""")
        return {r["video_id"]: r["n"] for r in cur.fetchall()}


def _qdrant_count(client: QdrantClient, video_id: str) -> int:
    result = client.count(
        collection_name=QDRANT_COLLECTION,
        count_filter=Filter(must=[FieldCondition(key="video_id", match=MatchValue(value=video_id))]),
        exact=True,
    )
    return result.count


def _es_count(es: Elasticsearch, video_id: str) -> int:
    try:
        resp = es.count(index=ES_INDEX, body={"query": {"term": {"video_id": video_id}}})
        return resp["count"]
    except Exception:
        return -1  # index missing / ES unreachable — flagged distinctly from a real 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-id", help="Check a single video instead of all of them")
    args = parser.parse_args()

    pg_counts = _pg_counts(args.video_id)
    if not pg_counts:
        print("[Reconcile] no cleared (non-pending_review) segments found in Postgres")
        return

    qdrant = QdrantClient(url=config.QDRANT_URL)
    es     = Elasticsearch(config.ES_URL)

    drifted, checked = 0, 0
    for video_id, pg_n in sorted(pg_counts.items()):
        checked += 1
        q_n = _qdrant_count(qdrant, video_id)
        e_n = _es_count(es, video_id)
        if q_n != pg_n or e_n != pg_n:
            drifted += 1
            print(f"[Reconcile] DRIFT video_id={video_id} "
                  f"postgres={pg_n} qdrant={q_n} elasticsearch={e_n}")

    print(f"[Reconcile] checked {checked} videos, {drifted} with drift, "
          f"{checked - drifted} consistent")


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    main()
