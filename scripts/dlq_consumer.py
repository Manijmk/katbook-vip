"""Drains katbook.vip.dlq, logs + alerts on every permanently-failed job, and
records it in Postgres so ops has a queryable trail instead of only the
RabbitMQ management UI's queue-depth counter (KAVES gap analysis §3.5).

Run as a long-lived process alongside orchestrator/worker.py (systemd service
or docker container — see gap analysis §5 step 5 for the hosting decision).

Usage: python -m scripts.dlq_consumer
Env:   ALERT_WEBHOOK_URL — optional. POSTed a JSON payload per failure;
       works as-is with Slack/Discord "Incoming Webhook" URLs.
"""
import json
import os
import sys
import traceback
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pika
import psycopg2
import config

QUEUE_DLQ = "katbook.vip.dlq"
ALERT_WEBHOOK_URL = os.environ.get("ALERT_WEBHOOK_URL")


def _ensure_table(conn):
    with conn.cursor() as cur:
        cur.execute("""
            CREATE EXTENSION IF NOT EXISTS pgcrypto;
            CREATE TABLE IF NOT EXISTS failed_jobs (
                id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                video_id     TEXT NOT NULL,
                source_path  TEXT,
                retry_count  TEXT,
                error        TEXT,
                failed_at    TIMESTAMPTZ DEFAULT NOW()
            );
        """)
    conn.commit()


def _alert(video_id: str, error: str):
    if not ALERT_WEBHOOK_URL:
        return
    payload = json.dumps({
        "text": f":rotating_light: Katbook VIP job permanently failed\n"
                f"video_id={video_id}\n```{error[:500]}```"
    }).encode()
    req = urllib.request.Request(ALERT_WEBHOOK_URL, data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5)
    except Exception as e:
        print(f"[DLQConsumer] alert webhook failed: {e}")


def _record(conn, video_id: str, source_path: str, retry_count, error: str):
    with conn.cursor() as cur:
        cur.execute("""
            INSERT INTO failed_jobs (video_id, source_path, retry_count, error)
            VALUES (%s, %s, %s, %s)
        """, (video_id, source_path, str(retry_count), error))
    conn.commit()


def _on_message(ch, method, props, body, pg_conn):
    try:
        job = json.loads(body)
    except json.JSONDecodeError:
        job = {}
    video_id    = job.get("video_id", "?")
    source_path = job.get("source_path", "?")
    headers     = props.headers or {}
    retry_count = headers.get("x-retry-count", "?")
    error       = headers.get("x-last-error", "(no error captured)")

    print(f"[DLQConsumer] PERMANENT FAILURE video_id={video_id} "
          f"retries={retry_count} error={error[:200]!r}")
    try:
        _record(pg_conn, video_id, source_path, retry_count, error)
        _alert(video_id, error)
        ch.basic_ack(method.delivery_tag)
    except Exception:
        traceback.print_exc()
        ch.basic_nack(method.delivery_tag, requeue=True)  # retry on next poll


def main():
    pg_conn = psycopg2.connect(config.POSTGRES_DSN)
    _ensure_table(pg_conn)

    conn = pika.BlockingConnection(pika.URLParameters(config.RMQ_URL))
    ch   = conn.channel()
    ch.queue_declare(queue=QUEUE_DLQ, durable=True)
    ch.basic_qos(prefetch_count=1)
    ch.basic_consume(QUEUE_DLQ, lambda *a: _on_message(*a, pg_conn=pg_conn))
    print(f"[DLQConsumer] watching {QUEUE_DLQ} "
          f"(alerting {'ON' if ALERT_WEBHOOK_URL else 'OFF — set ALERT_WEBHOOK_URL'})")
    ch.start_consuming()


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    main()
