"""
Katbook-VIP — Kaggle notebook entry point.

All tools are open source:
  - faster-whisper (MIT)         — transcription
  - open_clip / SigLIP (MIT)     — scene classification
  - YOLOv10 / ultralytics (AGPL) — object detection
  - PaddleOCR (Apache 2.0)       — slide text extraction
  - sentence-transformers (Apache 2.0) — semantic embeddings
  - KeyBERT / YAKE (MIT)         — keyword extraction
  - spaCy (MIT)                  — named entity recognition
  - Qdrant (Apache 2.0)          — vector search (local file mode)
  - SQLite (public domain)       — structured storage
  - vLLM (Apache 2.0)            — LLM serving (Qwen2.5 on GPU)
  - Qwen2.5 (Apache 2.0)         — classification model

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NOTEBOOK SETUP (run cells in this order)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

## Cell 1 — install packages
```python
!pip install -q \
    faster-whisper open-clip-torch timm \
    ultralytics paddlepaddle-gpu paddleocr \
    sentence-transformers keybert yake \
    "spacy>=3.7" qdrant-client \
    vllm noisereduce soundfile ffmpeg-python \
    jinja2 "pydantic>=2.7" kneed python-dotenv
!python -m spacy download en_core_web_trf -q
```

## Cell 2 — start local vLLM server (loads Qwen2.5-7B-AWQ onto GPU, ~90 s)
```python
import sys, os
sys.path.insert(0, "/kaggle/working/katbook-vip")
os.environ["KATBOOK_ENV"] = "kaggle"

from kaggle_runner import start_llm_server
start_llm_server()
```

## Cell 3 — process a video
```python
from kaggle_runner import run_video
result = run_video("/kaggle/input/my-dataset/lecture.mp4")

# Inspect results
for seg in result["segments"]:
    t = seg["tag"]
    print(f"[{seg['start']:.0f}s–{seg['end']:.0f}s] "
          f"{t['subject']} / {t['topic']}  conf={t['confidence']:.2f}")
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("KATBOOK_ENV", "kaggle")


def _detect_gpu_count() -> int:
    """Count GPUs via nvidia-smi, NOT torch — torch.cuda.* would initialize a
    CUDA context in this process before we get a chance to set
    CUDA_VISIBLE_DEVICES below, which makes the env var a no-op for the rest
    of this process's life."""
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], stderr=subprocess.DEVNULL)
        return len(out.decode().strip().splitlines())
    except Exception:
        return 0


_NGPU = _detect_gpu_count()
if _NGPU >= 2:
    # Kaggle's "GPU T4 x2" gives two separate 16GB pools. Split them: this
    # process (the CV/NLP pipeline, loaded lazily via VIPWorker below) gets
    # GPU 1; start_llm_server() pins vLLM to GPU 0. Must happen before torch
    # is imported anywhere in this process — see _detect_gpu_count docstring.
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    print(f"[kaggle_runner] {_NGPU} GPUs detected — pipeline pinned to GPU 1, vLLM will use GPU 0")
elif _NGPU == 1:
    print("[kaggle_runner] 1 GPU detected (e.g. Kaggle P100) — vLLM and the "
          "pipeline will share it; start_llm_server() defaults to a lower "
          "--gpu-memory-utilization to leave room for the CV/NLP stages")

_VLLM_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
_VLLM_PORT  = 8001
_vllm_proc  = None


def start_llm_server(model: str = _VLLM_MODEL, port: int = _VLLM_PORT,
                     timeout: int = 180, gpu_memory_utilization: float = None) -> None:
    """Start a local vLLM OpenAI-compatible server. Blocks until ready.

    On a single small GPU (16GB-class: T4, P100), vLLM and the rest of the
    pipeline share the card, so this defaults to a much lower memory
    fraction than a dedicated-GPU deployment would use. Override with
    gpu_memory_utilization= if you still hit OOMs or want more headroom for
    a longer max-model-len.
    """
    global _vllm_proc

    health_url = f"http://localhost:{port}/health"
    try:
        import urllib.request
        urllib.request.urlopen(health_url, timeout=2)
        print(f"[vLLM] already running on port {port}")
        return
    except Exception:
        pass

    env = os.environ.copy()
    if _NGPU >= 2:
        env["CUDA_VISIBLE_DEVICES"] = "0"  # vLLM's own GPU, separate from the pipeline's GPU 1
        mem_util = gpu_memory_utilization or 0.85
    else:
        mem_util = gpu_memory_utilization or 0.40  # sharing one small GPU with the CV/NLP pipeline

    print(f"[vLLM] starting {model} on port {port} (gpu-memory-utilization={mem_util}) ...")
    _vllm_proc = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
         "--model", model,
         "--quantization", "awq",
         "--max-model-len", "4096",
         "--gpu-memory-utilization", str(mem_util),
         "--port", str(port)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(health_url, timeout=2)
            print(f"[vLLM] server ready on port {port}")
            return
        except Exception:
            pass
        time.sleep(5)

    stderr = _vllm_proc.stderr.read(2000).decode(errors="replace")
    raise RuntimeError(
        f"[vLLM] server did not start within {timeout}s.\n"
        f"stderr:\n{stderr}"
    )


def run_video(source_path: str, video_id: str = None) -> dict:
    """Run the full pipeline on one video file. Returns the segmented result dict."""
    if video_id is None:
        from pathlib import Path
        video_id = Path(source_path).stem

    from orchestrator.worker import VIPWorker
    worker = VIPWorker()
    result = worker.process({"video_id": video_id, "source_path": source_path})

    out_path = os.path.join("/kaggle/working", f"{video_id}_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[Runner] results → {out_path}")
    return result