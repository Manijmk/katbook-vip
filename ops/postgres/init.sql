CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE IF NOT EXISTS video_segments (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id        TEXT NOT NULL,
    segment_index   INT NOT NULL,
    start_time      FLOAT NOT NULL,
    end_time        FLOAT NOT NULL,
    transcript      TEXT,
    tag             JSONB NOT NULL,
    embedding       FLOAT[] NOT NULL,
    confidence      FLOAT NOT NULL DEFAULT 0.0,
    pending_review  BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(video_id, segment_index)
);

CREATE INDEX IF NOT EXISTS idx_seg_video    ON video_segments(video_id);
CREATE INDEX IF NOT EXISTS idx_seg_subject  ON video_segments((tag->>'subject'));
CREATE INDEX IF NOT EXISTS idx_seg_topic    ON video_segments((tag->>'topic'));
CREATE INDEX IF NOT EXISTS idx_seg_conf     ON video_segments(confidence);
CREATE INDEX IF NOT EXISTS idx_seg_pending  ON video_segments(pending_review);

CREATE TABLE IF NOT EXISTS review_queue (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    video_id      TEXT NOT NULL,
    segment_index INT NOT NULL,
    confidence    FLOAT NOT NULL,
    suggested_tag JSONB,
    corrected_tag JSONB,
    status        TEXT DEFAULT 'pending',
    created_at    TIMESTAMPTZ DEFAULT NOW(),
    reviewed_at   TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_review_status ON review_queue(status);
