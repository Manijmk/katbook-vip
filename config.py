import os, tempfile
import gpu_profile

ENV       = os.environ.get("KATBOOK_ENV", "development")
IS_DEV    = ENV == "development"
IS_PROD   = ENV == "production"
IS_KAGGLE = ENV == "kaggle"

# ── GPU-VRAM-tier-dependent settings ────────────────────────────────────────
# These used to be flat IS_PROD/IS_KAGGLE-vs-else constants baking in ONE
# assumed GPU profile. They're now resolved from gpu_profile.py, which
# detects real hardware and picks the largest model tier that fits in
# ACTUAL free VRAM — see gpu_profile.py's module docstring for why this has
# to be a fresh-per-read lookup (module __getattr__ below) rather than a
# value computed once when config.py is first imported: all 6 GPU stages
# load once in a fixed sequence at worker startup and stay resident, so free
# VRAM keeps shrinking across that sequence and each stage must see the
# state as of ITS OWN load moment, not whatever was free before anything
# had loaded.
_GPU_TIER_ATTRS = {
    "WHISPER_MODEL":       lambda: gpu_profile.resolve_whisper()["model"],
    "WHISPER_DEVICE":      lambda: gpu_profile.resolve_whisper()["device"],
    "WHISPER_COMPUTE":     lambda: gpu_profile.resolve_whisper()["compute_type"],
    "DIARIZATION_MODEL":   lambda: gpu_profile.resolve_diarizer()["model"],
    "DIARIZATION_DEVICE":  lambda: gpu_profile.resolve_diarizer()["device"],
    "SIGLIP_DEVICE":       lambda: gpu_profile.resolve_siglip()["device"],
    "YOLO_MODEL":          lambda: gpu_profile.resolve_yolo()["model"],
    "YOLO_DEVICE":         lambda: gpu_profile.resolve_yolo()["device"],
    "PADDLE_USE_GPU":      gpu_profile.resolve_paddle_use_gpu,
    "CAPTIONING_ENABLED":  gpu_profile.resolve_captioning_enabled,
}


def __getattr__(name):
    # PEP 562 module __getattr__ — only fires for names not already bound as
    # plain module attributes (everything below this point), so it can't
    # accidentally shadow anything else in this file.
    if name in _GPU_TIER_ATTRS:
        return _GPU_TIER_ATTRS[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Not a VRAM-tier decision — stays governed by dev/prod, same as before.
DIARIZATION_ENABLED = not IS_DEV

# PaddleOCR loads one language model per process and can't switch per-frame, so this
# can't auto-detect per-video (OCR runs in stage2b, in parallel with stage2a — the
# audio stage that detects language — see AudioAnalyzer). Set per-deployment/batch
# via env var until the pipeline is restructured to detect language before stage2b
# fans out (KAVES gap analysis §2.1). PaddleOCR lang codes: en, ta, hi, te, ...
OCR_LANG            = os.environ.get("OCR_LANG", "en")
FRAME_INTERVAL_SECS = 60              if IS_DEV   else 5 if IS_KAGGLE else 3
FRAME_SCENE_DETECT  = not IS_DEV

SPACY_MODEL = "en_core_web_sm" if IS_DEV else "en_core_web_trf"

# LLM backend: Ollama (dev, MIT) | vLLM (Kaggle+prod, Apache 2.0) — all open source.
# Kaggle: start vLLM with `from kaggle_runner import start_llm_server; start_llm_server()`
# Dev: run `ollama pull qwen2.5:7b` (~4.7GB). Fallback: qwen2.5:3b if VRAM limited.
LLM_BASE_URL = "http://localhost:11434/v1" if IS_DEV else "http://localhost:8001/v1"
LLM_API_KEY  = "none"
LLM_MODEL    = os.environ.get("LLM_MODEL",
    "qwen2.5:7b"                    if IS_DEV    else
    "Qwen/Qwen2.5-7B-Instruct-AWQ" if IS_KAGGLE else
    "Qwen/Qwen3-32B-AWQ"
)
LLM_MAX_TOKENS = 700

POSTGRES_DSN = os.environ.get("PG_DSN",     "postgresql://katbook:devpassword@localhost:5432/katbook_vip")
QDRANT_URL   = os.environ.get("QDRANT_URL", "http://localhost:6333")
ES_URL       = os.environ.get("ES_URL",     "http://localhost:9200")
REDIS_URL    = os.environ.get("REDIS_URL",  "redis://localhost:6379")
RMQ_URL      = os.environ.get("RMQ_URL",   "amqp://katbook:devpassword@localhost:5672/")

_work_default = "/kaggle/working" if IS_KAGGLE else os.path.join(tempfile.gettempdir(), "katbook-vip")
WORK_DIR   = os.environ.get("WORK_DIR",   _work_default)
DOMAIN_DIR = os.environ.get("DOMAIN_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "domain"))
