import time
from enum import Enum
import config


class Stage(str, Enum):
    QUEUED       = "queued"
    INGEST       = "ingest"
    AUDIO        = "audio"
    VISUAL       = "visual"
    NLP          = "nlp"
    SEGMENTATION = "segmentation"
    LLM          = "llm"
    STORAGE      = "storage"
    DONE         = "done"
    FAILED       = "failed"


class _MemoryBackend:
    """In-memory job state for Kaggle (no Redis required)."""
    def __init__(self):
        self._store: dict = {}

    def hset(self, key, mapping):
        self._store.setdefault(key, {}).update({k: str(v) for k, v in mapping.items()})

    def expire(self, key, ttl):
        pass

    def hgetall(self, key):
        return {k.encode(): v.encode() for k, v in self._store.get(key, {}).items()}

    def scan_keys(self, prefix: str):
        return [k for k in self._store if k.startswith(prefix)]

    def delete(self, key):
        self._store.pop(key, None)


class JobState:
    TTL = 60 * 60 * 24 * 7  # 7 days

    def __init__(self):
        if config.IS_KAGGLE:
            self.r = _MemoryBackend()
        else:
            import redis
            self.r = redis.from_url(config.REDIS_URL)

    def set(self, video_id: str, stage: Stage, meta: dict = None):
        key = f"vip:job:{video_id}"
        self.r.hset(key, mapping={"stage": stage.value,
                                   "updated_at": str(time.time()),
                                   **(meta or {})})
        self.r.expire(key, self.TTL)

    def done(self, video_id: str, n: int):
        self.set(video_id, Stage.DONE, {"segment_count": str(n)})

    def failed(self, video_id: str, error: str):
        self.set(video_id, Stage.FAILED, {"error": error[:500]})

    def get(self, video_id: str) -> dict:
        raw = self.r.hgetall(f"vip:job:{video_id}")
        return {k.decode(): v.decode() for k, v in raw.items()} if raw else {}

    def delete(self, video_id: str):
        self.r.delete(f"vip:job:{video_id}")

    def list_recent(self, limit: int = 50) -> list:
        """All jobs known to this backend, newest first. Redis: only sees jobs
        within TTL (7 days) — older videos are still directly reachable by
        video_id, just won't show up in a listing. In-memory (Kaggle): sees
        everything since process start, since nothing expires there."""
        prefix = "vip:job:"
        if isinstance(self.r, _MemoryBackend):
            keys = self.r.scan_keys(prefix)
        else:
            keys = [k.decode() if isinstance(k, bytes) else k
                   for k in self.r.scan_iter(f"{prefix}*")]

        jobs = []
        for key in keys:
            raw = self.r.hgetall(key)
            if not raw:
                continue
            data = {k.decode(): v.decode() for k, v in raw.items()}
            data["video_id"] = key[len(prefix):]
            jobs.append(data)

        jobs.sort(key=lambda j: float(j.get("updated_at", 0)), reverse=True)
        return jobs[:limit]