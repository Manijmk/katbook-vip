"""
katbook_kaggle.py — Complete Katbook-VIP pipeline for Kaggle
=============================================================
How to use on Kaggle:

  BATCH MODE — process every video already in /kaggle/input, no UI:
    1. Upload this file + the katbook-vip project folder as a dataset
    2. Create a Kaggle notebook, set accelerator = GPU T4 x2
    3. Add your video dataset
    4. In a code cell run:
           !python /kaggle/input/katbook-vip/katbook_kaggle.py
       or import and call run_all() directly from a notebook cell.

  INTERACTIVE UI MODE — upload/paste-URL, semantic search, chat, taxonomy,
  from a real browser tab via an ngrok tunnel (Kaggle doesn't expose ports):
    1. Add an NGROK_AUTHTOKEN Kaggle Secret (free at ngrok.com), same as HF_TOKEN
    2. In a notebook cell:
           import sys; sys.path.insert(0, "/kaggle/input/katbook-vip")
           from katbook_kaggle import install_dependencies, start_llm_server, start_ui_server
           install_dependencies()
           start_llm_server()
           url = start_ui_server()   # prints the public UI URL — open f"{url}/ui"

All tools used are 100% open source:
  faster-whisper   MIT       — transcription
  open_clip        MIT       — scene classification (SigLIP)
  ultralytics      AGPL-3.0  — YOLOv10 object detection
  PaddleOCR        Apache-2  — slide / board OCR
  sentence-trans.  Apache-2  — semantic embeddings
  KeyBERT / YAKE   MIT       — keyword extraction
  spaCy            MIT       — named entity recognition
  Qdrant           Apache-2  — vector search (local file, no server)
  SQLite           Public D. — structured storage (Python stdlib)
  vLLM             Apache-2  — LLM serving on Kaggle GPU
  Qwen2.5-7B-AWQ   Apache-2  — classification model
"""

# ─────────────────────────────────────────────────────────────────────────────
# 0. ENVIRONMENT
# ─────────────────────────────────────────────────────────────────────────────
import os
import sys
import json
import time
import glob
import subprocess

os.environ["KATBOOK_ENV"] = "kaggle"

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_DIR)

WORK_DIR   = "/kaggle/working"
INPUT_DIR  = "/kaggle/input"
RESULT_DIR = os.path.join(WORK_DIR, "results")
os.makedirs(RESULT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. INSTALL DEPENDENCIES
# ─────────────────────────────────────────────────────────────────────────────
def install_dependencies():
    print("=" * 60)
    print("STEP 1 — Installing open-source dependencies")
    print("=" * 60)

    packages = [
        # Base
        "python-dotenv",
        "pydantic>=2.7",
        "jinja2",
        "ffmpeg-python",
        "noisereduce",
        "soundfile",
        "librosa",
        "yt-dlp",                   # Unlicense — resolves pasted video URLs before ffmpeg
        # API + UI (for the upload/search/chat/taxonomy UI, tunneled out via pyngrok)
        "fastapi",                  # MIT
        "uvicorn",                  # BSD
        "pyngrok",                  # MIT — public URL for the UI, since Kaggle doesn't expose ports
        "psycopg2-binary",          # api/main.py imports this at module level (top of the file) even
        "pika",                     # though both are only ever CALLED in the non-Kaggle branches —
                                     # without installing them, `import api.main` fails before it ever
                                     # reaches the IS_KAGGLE-aware logic that would skip using them
        # Audio
        "faster-whisper",           # MIT — Whisper transcription
        # Visual
        "open-clip-torch",          # MIT — SigLIP scene classifier
        "timm",
        "ultralytics",              # AGPL-3.0 — YOLOv10 object detection
        "paddlepaddle-gpu",         # Apache-2.0 — PaddleOCR GPU backend
        "paddleocr",                # Apache-2.0 — OCR
        "Pillow",
        "opencv-python",
        # NLP
        "sentence-transformers",    # Apache-2.0 — semantic embeddings
        "keybert",                  # MIT — keyword extraction
        "yake",                     # MIT — unsupervised keywords
        "spacy",                    # MIT — named entity recognition
        "kneed",                    # BSD  — elbow detection for segmentation
        # LLM (open-source serving — no cloud API)
        "openai",                   # Apache-2.0 — SDK, points to local vLLM
        "vllm",                     # Apache-2.0 — local GPU inference server
        # Storage
        "qdrant-client",            # Apache-2.0 — vector DB, local file mode
    ]

    print("[Install] pip installing packages ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--upgrade"] + packages,
        check=True,
    )

    print("[Install] downloading spaCy en_core_web_trf model ...")
    subprocess.run(
        [sys.executable, "-m", "spacy", "download", "en_core_web_trf", "-q"],
        check=True,
    )
    print("[Install] all dependencies ready.\n")


# ─────────────────────────────────────────────────────────────────────────────
# 2. START LOCAL vLLM SERVER (open-source LLM serving, Apache 2.0)
#    Serves Qwen2.5-7B-Instruct-AWQ on the Kaggle T4 GPU.
#    No Groq, no OpenAI cloud — fully local and open source.
# ─────────────────────────────────────────────────────────────────────────────
_VLLM_MODEL   = "Qwen/Qwen2.5-7B-Instruct-AWQ"
_VLLM_PORT    = 8001
_vllm_proc    = None


def start_llm_server(model: str = _VLLM_MODEL, port: int = _VLLM_PORT,
                     timeout: int = 240) -> None:
    """Launch vLLM as a background process and wait until it is healthy."""
    global _vllm_proc

    import urllib.request
    health_url = f"http://localhost:{port}/health"

    # Already running?
    try:
        urllib.request.urlopen(health_url, timeout=2)
        print(f"[vLLM] server already running on port {port}")
        return
    except Exception:
        pass

    print("=" * 60)
    print(f"STEP 2 — Starting vLLM server ({model})")
    print("         This loads the model onto GPU — takes ~90 s")
    print("=" * 60)

    _vllm_proc = subprocess.Popen(
        [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model",                  model,
            "--quantization",           "awq",
            "--max-model-len",          "4096",
            "--gpu-memory-utilization", "0.85",
            "--port",                   str(port),
            "--disable-log-requests",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(health_url, timeout=2)
            print(f"[vLLM] server ready on port {port}\n")
            return
        except Exception:
            pass
        time.sleep(5)

    stderr_out = _vllm_proc.stderr.read(3000).decode(errors="replace")
    raise RuntimeError(
        f"[vLLM] server did not become healthy within {timeout}s.\n"
        f"--- stderr ---\n{stderr_out}"
    )


def stop_llm_server() -> None:
    if _vllm_proc and _vllm_proc.poll() is None:
        _vllm_proc.terminate()
        print("[vLLM] server stopped")


# ─────────────────────────────────────────────────────────────────────────────
# 2b. START THE API + UI, TUNNELED OUT (Kaggle doesn't expose ports directly)
#     Serves the upload/paste-URL, semantic search, chat, and taxonomy UI —
#     the same api/main.py + frontend/index.html used in dev/prod, just with
#     RabbitMQ/Postgres/Redis routed around via config.IS_KAGGLE (see
#     api/main.py's _job_state()/_publish()/_get_storage_reader()).
# ─────────────────────────────────────────────────────────────────────────────
_UI_PORT = 8000
_uvicorn_proc = None


def start_ui_server(port: int = _UI_PORT, ngrok_authtoken: str = None, timeout: int = 60) -> str:
    """Start api/main.py as a background process, then tunnel it out via
    pyngrok. Returns the public base URL — open f"{url}/ui" for the UI itself,
    f"{url}/docs" for the raw API.

    ngrok_authtoken: get a free one at https://dashboard.ngrok.com/get-started/your-authtoken
    and pass it here, or set it as a Kaggle Secret named NGROK_AUTHTOKEN (same
    pattern as HF_TOKEN elsewhere in this project). Required — ngrok's fully
    anonymous tier is heavily rate-limited and may simply refuse the tunnel.
    """
    global _uvicorn_proc

    import urllib.request
    health_url = f"http://localhost:{port}/health"

    try:
        urllib.request.urlopen(health_url, timeout=2)
        print(f"[UI] server already running on port {port}")
    except Exception:
        print("=" * 60)
        print(f"STEP — Starting API + UI server on port {port}")
        print("=" * 60)
        _uvicorn_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "api.main:app",
             "--host", "0.0.0.0", "--port", str(port)],
            cwd=PROJECT_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                urllib.request.urlopen(health_url, timeout=2)
                print(f"[UI] server ready on port {port}")
                break
            except Exception:
                time.sleep(2)
        else:
            stderr_out = _uvicorn_proc.stderr.read(3000).decode(errors="replace")
            raise RuntimeError(
                f"[UI] server did not start within {timeout}s.\n--- stderr ---\n{stderr_out}"
            )

    from pyngrok import ngrok, conf
    token = ngrok_authtoken or os.environ.get("NGROK_AUTHTOKEN")
    if token:
        conf.get_default().auth_token = token
    else:
        print("[UI] WARNING: no ngrok authtoken (pass ngrok_authtoken=... or set the "
              "NGROK_AUTHTOKEN Kaggle Secret) — the anonymous tier is heavily "
              "rate-limited and the tunnel below may fail.")

    tunnel     = ngrok.connect(port, "http")
    public_url = tunnel.public_url
    print(f"\n[UI] UI:       {public_url}/ui")
    print(f"[UI] API docs: {public_url}/docs\n")
    return public_url


def stop_ui_server() -> None:
    if _uvicorn_proc and _uvicorn_proc.poll() is None:
        _uvicorn_proc.terminate()
        print("[UI] server stopped")
    try:
        from pyngrok import ngrok
        ngrok.kill()
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# 3. PROCESS ONE VIDEO
# ─────────────────────────────────────────────────────────────────────────────
def process_video(source_path: str, video_id: str = None) -> dict:
    """Run the full 6-stage pipeline on one video file."""
    if video_id is None:
        from pathlib import Path
        video_id = Path(source_path).stem

    print(f"\n[Pipeline] processing: {source_path}  (id={video_id})")

    from orchestrator.worker import VIPWorker
    worker = VIPWorker()
    result = worker.process({"video_id": video_id, "source_path": source_path})

    out_path = os.path.join(RESULT_DIR, f"{video_id}_result.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[Pipeline] saved → {out_path}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4. PROCESS ALL VIDEOS IN /kaggle/input
# ─────────────────────────────────────────────────────────────────────────────
def find_videos(root: str = INPUT_DIR) -> list:
    """Find all .mp4 / .avi / .mov / .mkv files under the input directory."""
    exts   = ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm")
    videos = []
    for ext in exts:
        videos.extend(glob.glob(os.path.join(root, "**", ext), recursive=True))
    return sorted(videos)


def run_all(video_dir: str = INPUT_DIR) -> list:
    """Install deps → start vLLM → process every video → return all results."""
    install_dependencies()
    start_llm_server()

    videos = find_videos(video_dir)
    if not videos:
        print(f"[Runner] no video files found under {video_dir}")
        return []

    print(f"\n[Runner] found {len(videos)} video(s) to process")
    all_results = []

    for i, path in enumerate(videos, 1):
        print(f"\n[Runner] ── video {i}/{len(videos)} ─────────────────")
        try:
            result = process_video(path)
            all_results.append(result)

            # Print a quick summary per segment
            for seg in result.get("segments", []):
                t = seg["tag"]
                print(f"  [{seg['start']:.0f}s–{seg['end']:.0f}s]  "
                      f"{t.get('subject','?')} / {t.get('topic','?')}  "
                      f"conf={t.get('confidence', 0):.2f}")
        except Exception as e:
            print(f"[Runner] ERROR processing {path}: {e}")

    # Save combined results
    combined_path = os.path.join(WORK_DIR, "all_results.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[Runner] all done — combined results → {combined_path}")

    stop_llm_server()
    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# 5. ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Katbook-VIP Kaggle runner")
    parser.add_argument(
        "--video",
        help="Path to a single video file. If omitted, processes all videos in /kaggle/input",
        default=None,
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip pip install (use if packages are already installed)",
    )
    args = parser.parse_args()

    if not args.skip_install:
        install_dependencies()

    start_llm_server()

    if args.video:
        result = process_video(args.video)
        print(json.dumps(result, indent=2, default=str))
    else:
        run_all()