import os
import json
import uuid
import shutil
import pika
import psycopg2
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, List
from dotenv import load_dotenv
load_dotenv()

import config
from orchestrator.job_state import Stage

# lazy singletons so heavy models load only on first request
_embedder = None
_qdrant   = None
_storage_reader   = None
_job_state_single = None
_kaggle_worker     = None
_kaggle_job_queue  = None

def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        # Must match pipeline/stage3_nlp/embedder.py — same model at index time and
        # query time, or query vectors land in a different embedding space than the
        # indexed segments and search/chat retrieval silently degrades.
        _embedder = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    return _embedder

def _get_qdrant():
    global _qdrant
    if _qdrant is None:
        from qdrant_client import QdrantClient
        if config.IS_KAGGLE:
            _qdrant = QdrantClient(path=os.path.join(config.WORK_DIR, "qdrant_db"))
        else:
            _qdrant = QdrantClient(url=config.QDRANT_URL)
    return _qdrant

def _get_storage_reader():
    """Read-side access to video_segments — separate connection from whatever
    the worker uses to write, but same underlying DB (SQLite file on Kaggle,
    same Postgres server in dev/prod), so this always sees committed writes."""
    global _storage_reader
    if _storage_reader is None:
        from pipeline.stage6_storage.postgres import PostgresWriter
        _storage_reader = PostgresWriter()
    return _storage_reader

def _get_kaggle_worker():
    """Kaggle has no RabbitMQ broker and no separate worker process — one
    background thread does the job instead, fed by an in-process queue. A
    single thread (not a pool) is deliberate: all 6 GPU stages share the one
    GPU Kaggle gives you, so jobs must run one at a time anyway."""
    global _kaggle_worker, _kaggle_job_queue
    if _kaggle_worker is None:
        import threading, queue as _queue, traceback
        from orchestrator.worker import VIPWorker
        _kaggle_worker    = VIPWorker()
        _kaggle_job_queue = _queue.Queue()

        def _loop():
            while True:
                job = _kaggle_job_queue.get()
                try:
                    _kaggle_worker.process(job)
                except Exception:
                    traceback.print_exc()
                    _kaggle_worker.state.failed(job.get("video_id", "?"), traceback.format_exc())

        threading.Thread(target=_loop, daemon=True, name="kaggle-worker").start()
        print("[API] Kaggle in-process worker started (single background thread)")
    return _kaggle_worker, _kaggle_job_queue

def _job_state():
    """Same JobState interface (set/get/list_recent) regardless of environment
    — Redis-backed in dev/prod, in-memory in Kaggle. On Kaggle this MUST be the
    worker's own JobState instance (not a fresh one), since the in-memory
    backend only exists inside that one object."""
    global _job_state_single
    if config.IS_KAGGLE:
        worker, _ = _get_kaggle_worker()
        return worker.state
    if _job_state_single is None:
        from orchestrator.job_state import JobState
        _job_state_single = JobState()
    return _job_state_single

app = FastAPI(title="Katbook VIP API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_frontend = Path(__file__).parent.parent / "frontend"
if _frontend.exists():
    app.mount("/ui", StaticFiles(directory=str(_frontend), html=True), name="frontend")

QUEUE_IN  = "katbook.vip.ingest"
QUEUE_DLQ = "katbook.vip.dlq"
UPLOAD_DIR = Path(config.WORK_DIR) / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _publish(job: dict):
    if config.IS_KAGGLE:
        # No RabbitMQ broker on Kaggle — run in-process instead. Upload/url
        # handlers still return immediately and the frontend still polls
        # /status exactly as it does against the real queue in dev/prod.
        _, q = _get_kaggle_worker()
        q.put(job)
        return

    conn = pika.BlockingConnection(pika.URLParameters(config.RMQ_URL))
    ch   = conn.channel()
    # Must match orchestrator/worker.py's queue_declare exactly (same queue,
    # durable, no extra arguments) or RabbitMQ raises PRECONDITION_FAILED on
    # whichever process declares second. DLQ routing is handled explicitly by
    # the worker on exhausted retries, not via a (broken) x-dead-letter-exchange
    # argument here — see orchestrator/worker.py for why.
    ch.queue_declare(queue=QUEUE_IN, durable=True)
    ch.basic_publish(exchange="", routing_key=QUEUE_IN, body=json.dumps(job),
                     properties=pika.BasicProperties(delivery_mode=2))
    conn.close()


# ── Upload video file ──────────────────────────────────────────────────────────
@app.post("/api/v1/videos/upload")
async def upload_video(file: UploadFile = File(...)):
    video_id = str(uuid.uuid4())
    ext  = Path(file.filename).suffix or ".mp4"
    dest = UPLOAD_DIR / f"{video_id}{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    # Seed state BEFORE publishing so /status and /videos have something to
    # show immediately, and so the title survives — the worker's own
    # JobState.set() calls only ever add "stage"/"updated_at", never touch
    # fields already in the hash (Redis HSET is a partial update).
    _job_state().set(video_id, Stage.QUEUED, {"title": file.filename, "source": "upload"})
    _publish({"video_id": video_id, "source_path": str(dest)})
    print(f"[API] queued video_id={video_id} file={file.filename}")
    return {"video_id": video_id, "status": "queued", "filename": file.filename}


# ── Submit URL ────────────────────────────────────────────────────────────────
class URLRequest(BaseModel):
    url: str
    video_id: str | None = None

@app.post("/api/v1/videos/url")
async def submit_url(body: URLRequest):
    vid = body.video_id or str(uuid.uuid4())
    _job_state().set(vid, Stage.QUEUED, {"title": body.url, "source": "url"})
    _publish({"video_id": vid, "source_path": body.url})
    return {"video_id": vid, "status": "queued"}


# ── Job status ────────────────────────────────────────────────────────────────
@app.get("/api/v1/videos/{video_id}/status")
async def job_status(video_id: str):
    data = _job_state().get(video_id)
    if not data:
        raise HTTPException(404, "Job not found")
    return data


# ── Video list (for the library screen) ───────────────────────────────────────
@app.get("/api/v1/videos")
async def list_videos(limit: int = 50):
    return {"videos": _job_state().list_recent(limit=limit)}


# ── Original video file (playback) ────────────────────────────────────────────
@app.get("/api/v1/videos/{video_id}/file")
async def get_video_file(video_id: str):
    data = _job_state().get(video_id)
    local_path = data.get("local_path") if data else None
    if not local_path or not os.path.exists(local_path):
        raise HTTPException(404, "Video file not available yet")
    return FileResponse(local_path)


# ── Timestamped taxonomy map (frontend clickable player) ──────────────────────
@app.get("/api/v1/videos/{video_id}/timeline")
async def get_timeline(video_id: str):
    rows = _get_storage_reader().get_timeline(video_id)

    if not rows:
        raise HTTPException(404, "No segments found for this video")

    def fmt(s, e):
        def t(x):
            m, sc = divmod(int(x), 60)
            h, m  = divmod(m, 60)
            return f"{h}:{m:02d}:{sc:02d}" if h else f"{m}:{sc:02d}"
        return f"{t(s)} -> {t(e)}"

    return {
        "video_id":      video_id,
        "segment_count": len(rows),
        "segments": [
            {"id":           r["segment_index"],
             "start_time":   r["start_time"],
             "end_time":     r["end_time"],
             "display":      fmt(r["start_time"], r["end_time"]),
             "taxonomy":     {"subject":    r["subject"],
                              "topic":      r["topic"],
                              "difficulty": r["difficulty"]},
             "summary":      r["summary"],
             "content_type": r["content_type"],
             "tags":         r["tags"] or [],
             "confidence":   r["confidence"]}
            for r in rows
        ],
    }


# ── Similar segments across all videos (Qdrant) ───────────────────────────────
@app.get("/api/v1/videos/{video_id}/similar")
async def get_similar(video_id: str, segment_index: int, limit: int = 5):
    import uuid as _uuid
    client   = _get_qdrant()  # was its own QdrantClient(url=...) — broke on Kaggle's local file mode
    point_id = str(_uuid.uuid5(_uuid.NAMESPACE_DNS, f"{video_id}_{segment_index}"))
    results  = client.recommend(collection_name="katbook_segments",
                                positive=[point_id], limit=limit + 1)
    return {"similar": [
        {"video_id":      r.payload["video_id"],
         "segment_index": r.payload["segment_index"],
         "start_time":    r.payload["start_time"],
         "end_time":      r.payload["end_time"],
         "topic":         r.payload["topic"],
         "score":         r.score}
        for r in results if r.payload["video_id"] != video_id
    ][:limit]}


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    """Liveness only — proves the process is up. No dependency calls, stays fast
    for frequent polling (frontend hits this every 30s)."""
    return {"status": "ok", "env": config.ENV}


@app.get("/ready")
async def ready():
    """Readiness — for Docker HEALTHCHECK / k8s readiness probes in dev/prod
    (KAVES gap analysis §3.6). On Kaggle there's no Postgres/Redis/RabbitMQ to
    check by design (SQLite + in-memory + in-process worker instead), so this
    checks the SQLite file and local-file-mode Qdrant are usable there rather
    than reporting a permanently-red status for services that architecturally
    don't exist in that environment."""
    checks = {}

    if config.IS_KAGGLE:
        try:
            db_path = os.path.join(config.WORK_DIR, "katbook.db")
            checks["sqlite"] = os.path.exists(os.path.dirname(db_path) or ".")
        except Exception:
            checks["sqlite"] = False
        try:
            _get_qdrant().get_collections()
            checks["qdrant"] = True
        except Exception:
            checks["qdrant"] = False
        checks["kaggle_worker"] = True  # lazily created on first job — nothing to fail here yet
    else:
        try:
            conn = psycopg2.connect(config.POSTGRES_DSN, connect_timeout=2)
            conn.close()
            checks["postgres"] = True
        except Exception:
            checks["postgres"] = False

        try:
            from qdrant_client import QdrantClient
            QdrantClient(url=config.QDRANT_URL, timeout=2).get_collections()
            checks["qdrant"] = True
        except Exception:
            checks["qdrant"] = False

        try:
            import redis
            redis.from_url(config.REDIS_URL, socket_connect_timeout=2).ping()
            checks["redis"] = True
        except Exception:
            checks["redis"] = False

        try:
            params = pika.URLParameters(config.RMQ_URL)
            params.socket_timeout = 2
            pika.BlockingConnection(params).close()
            checks["rabbitmq"] = True
        except Exception:
            checks["rabbitmq"] = False

    all_ok = all(checks.values())
    return JSONResponse(status_code=200 if all_ok else 503,
                         content={"ready": all_ok, "checks": checks})


# ── Semantic search (Qdrant + sentence-transformers) ──────────────────────────
class SearchRequest(BaseModel):
    query: str
    subject: Optional[str] = None
    limit: int = 10

@app.post("/api/v1/search")
async def semantic_search(body: SearchRequest):
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    embedder = _get_embedder()
    client   = _get_qdrant()
    vector   = embedder.encode(body.query).tolist()

    flt = None
    if body.subject:
        flt = Filter(must=[FieldCondition(key="subject", match=MatchValue(value=body.subject))])

    hits = client.search(
        collection_name="katbook_segments",
        query_vector=vector,
        limit=body.limit,
        query_filter=flt,
        with_payload=True,
    )

    return {"query": body.query, "results": [
        {
            "video_id":      h.payload.get("video_id"),
            "video_name":    h.payload.get("video_id", ""),
            "segment_index": h.payload.get("segment_index"),
            "start_time":    h.payload.get("start_time"),
            "end_time":      h.payload.get("end_time"),
            "transcript":    h.payload.get("transcript", ""),
            "summary":       h.payload.get("summary", ""),
            "subject":       h.payload.get("subject", ""),
            "topic":         h.payload.get("topic", ""),
            "type":          "transcript",
            "score":         h.score,
        }
        for h in hits
    ]}


# ── Chat / Q&A (LLM with Qdrant context retrieval) ───────────────────────────
class ChatRequest(BaseModel):
    video_id: str
    question: str
    top_k: int = 5

@app.post("/api/v1/chat")
async def chat_with_video(body: ChatRequest):
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    from openai import OpenAI

    embedder = _get_embedder()
    client   = _get_qdrant()
    vector   = embedder.encode(body.question).tolist()

    flt  = Filter(must=[FieldCondition(key="video_id", match=MatchValue(value=body.video_id))])
    hits = client.search(
        collection_name="katbook_segments",
        query_vector=vector,
        limit=body.top_k,
        query_filter=flt,
        with_payload=True,
    )

    if not hits:
        return {"answer": "I couldn't find relevant content for that question in this video.", "source_timestamp": None}

    best_ts = hits[0].payload.get("start_time") if hits else None
    context = "\n".join(
        f"[{int(h.payload.get('start_time',0)//60)}:{int(h.payload.get('start_time',0)%60):02d}] "
        f"{h.payload.get('transcript') or h.payload.get('summary','')}"
        for h in hits
    )

    prompt = (
        "You are an educational assistant. Answer the student's question using ONLY "
        "the video transcript excerpts below. Be concise (2-4 sentences). "
        "If the answer isn't in the excerpts, say so.\n\n"
        f"Transcript excerpts:\n{context}\n\n"
        f"Question: {body.question}\n\nAnswer:"
    )

    llm  = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
    resp = llm.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.3,
    )
    return {"answer": resp.choices[0].message.content.strip(), "source_timestamp": best_ts}
