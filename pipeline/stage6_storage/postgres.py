import json
import config


class PostgresWriter:
    def __init__(self):
        if config.IS_KAGGLE:
            import sqlite3
            import os
            db_path = os.path.join(config.WORK_DIR, "katbook.db")
            self._db = sqlite3.connect(db_path, check_same_thread=False)
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS video_segments (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id      TEXT NOT NULL,
                    segment_index INTEGER NOT NULL,
                    start_time    REAL NOT NULL,
                    end_time      REAL NOT NULL,
                    transcript    TEXT,
                    tag           TEXT NOT NULL,
                    embedding     TEXT NOT NULL,
                    confidence    REAL NOT NULL DEFAULT 0.0,
                    pending_review INTEGER NOT NULL DEFAULT 0,
                    created_at    TEXT DEFAULT (datetime('now')),
                    UNIQUE(video_id, segment_index)
                );
                CREATE TABLE IF NOT EXISTS review_queue (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id      TEXT NOT NULL,
                    segment_index INTEGER NOT NULL,
                    confidence    REAL NOT NULL,
                    suggested_tag TEXT,
                    status        TEXT DEFAULT 'pending',
                    created_at    TEXT DEFAULT (datetime('now'))
                );
            """)
            try:
                self._db.execute("ALTER TABLE video_segments ADD COLUMN pending_review INTEGER NOT NULL DEFAULT 0")
            except sqlite3.OperationalError:
                pass  # column already exists (pre-existing database)
            self._db.commit()
            self._kaggle = True
            print(f"[SQLite] database={db_path} ready")
        else:
            import psycopg2
            from psycopg2.extras import Json as _PgJson
            self._PgJson = _PgJson
            self._db = psycopg2.connect(config.POSTGRES_DSN)
            with self._db.cursor() as cur:
                cur.execute("""
                    CREATE EXTENSION IF NOT EXISTS pgcrypto;
                    CREATE TABLE IF NOT EXISTS video_segments (
                        id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        video_id      TEXT NOT NULL,
                        segment_index INT NOT NULL,
                        start_time    FLOAT NOT NULL,
                        end_time      FLOAT NOT NULL,
                        transcript    TEXT,
                        tag           JSONB NOT NULL,
                        embedding     FLOAT[] NOT NULL,
                        confidence    FLOAT NOT NULL DEFAULT 0.0,
                        pending_review BOOLEAN NOT NULL DEFAULT FALSE,
                        created_at    TIMESTAMPTZ DEFAULT NOW(),
                        UNIQUE(video_id, segment_index)
                    );
                    CREATE INDEX IF NOT EXISTS idx_seg_video   ON video_segments(video_id);
                    CREATE INDEX IF NOT EXISTS idx_seg_subject ON video_segments((tag->>'subject'));
                    CREATE INDEX IF NOT EXISTS idx_seg_topic   ON video_segments((tag->>'topic'));
                    CREATE TABLE IF NOT EXISTS review_queue (
                        id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                        video_id      TEXT NOT NULL,
                        segment_index INT NOT NULL,
                        confidence    FLOAT NOT NULL,
                        suggested_tag JSONB,
                        corrected_tag JSONB,
                        status        TEXT DEFAULT 'pending',
                        created_at    TIMESTAMPTZ DEFAULT NOW()
                    );
                    ALTER TABLE video_segments ADD COLUMN IF NOT EXISTS pending_review BOOLEAN NOT NULL DEFAULT FALSE;
                """)
            self._db.commit()
            self._kaggle = False
            print("[Postgres] connected and schema ready")

    def write(self, video_id: str, index: int, start: float, end: float,
              transcript: str, tag: dict, embedding: list, confidence: float):
        pending_review = confidence < 0.5
        if self._kaggle:
            with self._db:
                self._db.execute("""
                    INSERT OR REPLACE INTO video_segments
                        (video_id, segment_index, start_time, end_time,
                         transcript, tag, embedding, confidence, pending_review)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (video_id, index, start, end, transcript,
                      json.dumps(tag), json.dumps(embedding), confidence, int(pending_review)))
                if pending_review:
                    self._db.execute("""
                        INSERT OR IGNORE INTO review_queue
                            (video_id, segment_index, confidence, suggested_tag)
                        VALUES (?, ?, ?, ?)
                    """, (video_id, index, confidence, json.dumps(tag)))
        else:
            with self._db.cursor() as cur:
                cur.execute("""
                    INSERT INTO video_segments
                        (video_id, segment_index, start_time, end_time,
                         transcript, tag, embedding, confidence, pending_review)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (video_id, segment_index) DO UPDATE
                        SET tag = EXCLUDED.tag, confidence = EXCLUDED.confidence,
                            pending_review = EXCLUDED.pending_review
                """, (video_id, index, start, end, transcript,
                      self._PgJson(tag), embedding, confidence, pending_review))
                if pending_review:
                    cur.execute("""
                        INSERT INTO review_queue
                            (video_id, segment_index, confidence, suggested_tag)
                        VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING
                    """, (video_id, index, confidence, self._PgJson(tag)))
            self._db.commit()

    def get_timeline(self, video_id: str) -> list:
        """Cleared (non-pending_review) segments for one video, newest schema
        fields first. Used by api/main.py's /timeline endpoint — kept here
        rather than duplicated as raw SQL in the API layer so the SQLite-vs-
        Postgres branching lives in exactly one place."""
        if self._kaggle:
            cur = self._db.execute("""
                SELECT segment_index, start_time, end_time,
                       json_extract(tag, '$.subject')             AS subject,
                       json_extract(tag, '$.topic')                AS topic,
                       json_extract(tag, '$.subtopics')            AS subtopics,
                       json_extract(tag, '$.difficulty')           AS difficulty,
                       json_extract(tag, '$.grade_level')          AS grade_level,
                       json_extract(tag, '$.summary')               AS summary,
                       json_extract(tag, '$.content_type')          AS content_type,
                       json_extract(tag, '$.speaker_role')          AS speaker_role,
                       json_extract(tag, '$.language')              AS language,
                       json_extract(tag, '$.has_visual_content')    AS has_visual_content,
                       json_extract(tag, '$.tags')                 AS tags,
                       confidence
                FROM video_segments
                WHERE video_id = ? AND pending_review = 0
                ORDER BY segment_index
            """, (video_id,))
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, row)) for row in cur.fetchall()]
            for r in rows:
                r["tags"]      = json.loads(r["tags"]) if r["tags"] else []
                r["subtopics"] = json.loads(r["subtopics"]) if r["subtopics"] else []
                r["has_visual_content"] = bool(r["has_visual_content"])
            return rows
        else:
            with self._db.cursor() as cur:
                cur.execute("""
                    SELECT segment_index, start_time, end_time,
                           tag->>'subject'             AS subject,
                           tag->>'topic'                AS topic,
                           tag->'subtopics'              AS subtopics,
                           tag->>'difficulty'            AS difficulty,
                           tag->>'grade_level'           AS grade_level,
                           tag->>'summary'                AS summary,
                           tag->>'content_type'            AS content_type,
                           tag->>'speaker_role'            AS speaker_role,
                           tag->>'language'                AS language,
                           tag->'has_visual_content'       AS has_visual_content,
                           tag->'tags'                    AS tags,
                           confidence
                    FROM video_segments
                    WHERE video_id = %s AND pending_review = FALSE
                    ORDER BY segment_index
                """, (video_id,))
                cols = [d[0] for d in cur.description]
                rows = [dict(zip(cols, row)) for row in cur.fetchall()]
                for r in rows:
                    r["tags"]      = r["tags"] or []
                    r["subtopics"] = r["subtopics"] or []
                return rows

    def get_taxonomy_tree(self) -> list:
        """One row per (subject, topic, video_id) across ALL videos, for the
        Taxonomy tab's library-wide tree — grouped further into subject ->
        topic -> videos in api/main.py (titles aren't stored here, only in
        JobState, so the API layer enriches with those separately)."""
        if self._kaggle:
            cur = self._db.execute("""
                SELECT json_extract(tag, '$.subject') AS subject,
                       json_extract(tag, '$.topic')    AS topic,
                       video_id,
                       COUNT(*)   AS segment_count,
                       AVG(confidence) AS avg_confidence
                FROM video_segments
                WHERE pending_review = 0
                GROUP BY subject, topic, video_id
                ORDER BY subject, topic, video_id
            """)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]
        else:
            with self._db.cursor() as cur:
                cur.execute("""
                    SELECT tag->>'subject' AS subject,
                           tag->>'topic'   AS topic,
                           video_id,
                           COUNT(*)   AS segment_count,
                           AVG(confidence) AS avg_confidence
                    FROM video_segments
                    WHERE pending_review = FALSE
                    GROUP BY subject, topic, video_id
                    ORDER BY subject, topic, video_id
                """)
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
