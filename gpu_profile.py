"""GPU detection + VRAM-based model tier selection.

Replaces config.py's old flat KATBOOK_ENV-driven model choices — which baked
in ONE assumed GPU profile (basically "the 5090, or nothing") — with real
hardware detection, so the same code adapts to whatever VRAM is actually
free instead of only being correct on the one box it was hardcoded for.

Scope: this module answers exactly one question per stage — "which model
tier fits in the VRAM that's actually free right now" — nothing else. It
does NOT decide dev-vs-prod behavior that isn't about VRAM (frame interval,
spaCy model, whether diarization runs at all, WORK_DIR, ...) — that stays in
config.py's existing IS_DEV/IS_PROD/IS_KAGGLE branching untouched.

It also does NOT spawn, supervise, or coordinate multiple worker processes.
GPU_INDEX / CUDA_VISIBLE_DEVICES only decide which ONE GPU *this* process
uses, so a future second worker pinned to a different GPU works without
code changes here — today there is exactly one GPU (RTX 5090, 32GB) and
GPU_INDEX always resolves to 0.

WHY FREE VRAM MUST BE QUERIED FRESH, NOT ONCE AT BOOT:
All 6 GPU-consuming stages (Whisper, diarizer, SigLIP, YOLO, PaddleOCR,
captioner) load once, sequentially, at worker startup and stay resident for
the process's whole life — nothing currently calls torch.cuda.empty_cache()
or unloads a model between videos (verified: no such call exists anywhere
in pipeline/ or orchestrator/ as of this change). So by the time e.g. the
captioner loads (last in the sequence), Whisper/diarizer/SigLIP/YOLO/OCR
have already claimed their share of VRAM — and a separate vLLM server
process may have claimed more on top of that. Querying free VRAM fresh at
each stage's actual load moment is what makes tier selection correctly
reflect that cumulative reality instead of everything seeing the same
"100% free" snapshot from before anything loaded.
"""
import os
from dataclasses import dataclass


@dataclass
class GPUInfo:
    index: int
    name: str
    total_vram_gb: float
    free_vram_gb_at_boot: float
    compute_capability: str  # "major.minor", e.g. "12.0" on Blackwell (RTX 5090)


@dataclass
class GPUProfile:
    gpus: list           # GPUInfo for every visible GPU; empty if none/no torch
    assigned_index: int  # which GPU THIS process uses; -1 if CPU-only
    cpu_only: bool


def _detect() -> GPUProfile:
    try:
        import torch
    except ImportError:
        return GPUProfile(gpus=[], assigned_index=-1, cpu_only=True)

    if not torch.cuda.is_available():
        return GPUProfile(gpus=[], assigned_index=-1, cpu_only=True)

    gpus = []
    for i in range(torch.cuda.device_count()):
        free_b, total_b = torch.cuda.mem_get_info(i)
        props = torch.cuda.get_device_properties(i)
        gpus.append(GPUInfo(
            index=i,
            name=props.name,
            total_vram_gb=total_b / 1e9,
            free_vram_gb_at_boot=free_b / 1e9,
            compute_capability=f"{props.major}.{props.minor}",
        ))

    if "CUDA_VISIBLE_DEVICES" in os.environ:
        # Already remapped by the driver/launcher — index 0 inside this
        # process IS whichever physical GPU was assigned to it.
        assigned = 0
    else:
        assigned = int(os.environ.get("GPU_INDEX", "0"))
        if assigned >= len(gpus):
            print(f"[gpu_profile] GPU_INDEX={assigned} but only {len(gpus)} GPU(s) "
                  f"visible — falling back to GPU 0")
            assigned = 0

    return GPUProfile(gpus=gpus, assigned_index=assigned, cpu_only=False)


PROFILE = _detect()


def free_vram_gb() -> float:
    """Free VRAM on the assigned GPU, queried fresh via cudaMemGetInfo — this
    reflects ALL processes on the device (e.g. a separately-running vLLM
    server), not just this process's PyTorch allocator stats."""
    if PROFILE.cpu_only:
        return 0.0
    import torch
    free_b, _ = torch.cuda.mem_get_info(PROFILE.assigned_index)
    return free_b / 1e9


def suggest_batch_size(free_gb: float, per_item_gb: float, cap: int = 8) -> int:
    """Coarse linear scaling from remaining VRAM headroom. Deliberately not
    modeling real activation-memory growth per item — just a conservative
    cap so a large batch can't blow past whatever's left after the model
    itself loaded. Secondary concern; revisit only if OOMs show up in
    practice."""
    if per_item_gb <= 0:
        return cap
    return max(1, min(cap, int(free_gb // per_item_gb)))


def _largest_fitting(tiers: list, free_gb: float) -> dict:
    """tiers: ordered smallest -> largest, each dict has a 'vram_gb' key.
    Returns the largest tier that fits, or the smallest tier if NONE fit —
    never raises, always degrades to the cheapest option rather than
    crashing a stage outright."""
    fitting = [t for t in tiers if t["vram_gb"] <= free_gb]
    return fitting[-1] if fitting else tiers[0]


# Real decisions made during actual startup, keyed by stage — populated as
# each resolve_*() function is actually called (i.e. as each stage really
# loads). log_summary() prints this AS-IS rather than recomputing at the
# end, because by the end most VRAM is already claimed by everything that
# already loaded — recomputing then would report much smaller tiers than
# what was actually chosen at the time each stage loaded.
_RESOLVED_LOG = {}


def _record(stage: str, result: dict) -> dict:
    _RESOLVED_LOG[stage] = {**result, "free_vram_gb_at_call": round(free_vram_gb(), 2)}
    return result


# ── Whisper (faster-whisper) ────────────────────────────────────────────────
# Source: faster-whisper / CTranslate2 published benchmarks, float16 on GPU.
# int8 alternates exist for medium/large-v3-turbo/large-v3 (roughly 2-3GB /
# 1.6GB / 3GB) but aren't used here — compute_type is a precision/quality
# choice, not a VRAM-tier one, and today's code fixes float16 on GPU / int8
# on CPU regardless of model size, which this preserves.
WHISPER_TIERS = [
    {"model": "tiny",           "vram_gb": 1},
    {"model": "base",           "vram_gb": 1},
    {"model": "small",          "vram_gb": 2},
    {"model": "medium",         "vram_gb": 5},
    {"model": "large-v3-turbo", "vram_gb": 6},   # today's hardcoded prod default
    {"model": "large-v3",       "vram_gb": 10},  # highest accuracy tier
]


def resolve_whisper() -> dict:
    if PROFILE.cpu_only:
        return _record("whisper", {"model": "tiny", "device": "cpu", "compute_type": "int8"})
    tier = _largest_fitting(WHISPER_TIERS, free_vram_gb())
    return _record("whisper", {"model": tier["model"], "device": "cuda", "compute_type": "float16"})


# ── YOLO (ultralytics, stage2b object detection) ────────────────────────────
# ESTIMATED — no official per-model VRAM benchmark was available; scaled
# roughly by relative parameter count off yolov10n/s's known-working
# footprint. Validate against nvidia-smi once this runs on the real 5090 and
# tell me if these are off — don't silently "correct" them yourself.
YOLO_TIERS = [
    {"model": "yolov10n.pt", "vram_gb": 1},    # today's hardcoded dev default
    {"model": "yolov10s.pt", "vram_gb": 1.5},  # today's hardcoded prod default
    {"model": "yolov10m.pt", "vram_gb": 2},
    {"model": "yolov10l.pt", "vram_gb": 2.5},
    {"model": "yolov10x.pt", "vram_gb": 3},
]


def resolve_yolo() -> dict:
    if PROFILE.cpu_only:
        return _record("yolo", {"model": "yolov10n.pt", "device": "cpu"})
    tier = _largest_fitting(YOLO_TIERS, free_vram_gb())
    return _record("yolo", {"model": tier["model"], "device": "cuda"})


# ── SigLIP (open_clip, stage2b scene classification) ────────────────────────
# ESTIMATED. Only tier currently used (pipeline/stage2b_visual/classifier.py
# hardcodes "ViT-B-16-SigLIP" directly — there is no config.SIGLIP_MODEL
# today, only SIGLIP_DEVICE). Table shaped to add a larger SigLIP variant
# later without restructuring, but classifier.py isn't wired to read a model
# name from here yet — only device is resolved below, matching what
# config.py actually exposes today.
SIGLIP_TIERS = [
    {"model": "ViT-B-16-SigLIP", "pretrained": "webli", "vram_gb": 1.5},
]


def resolve_siglip() -> dict:
    if PROFILE.cpu_only:
        return _record("siglip", {"device": "cpu"})
    _largest_fitting(SIGLIP_TIERS, free_vram_gb())  # only one tier — kept for symmetry/logging
    return _record("siglip", {"device": "cuda"})


# ── PaddleOCR ────────────────────────────────────────────────────────────────
# No meaningful tiering — PP-OCRv4 standard pipeline is consistently <1GB
# regardless of GPU. GPU mode is used whenever there's any free VRAM at all.
def resolve_paddle_use_gpu() -> bool:
    use_gpu = (not PROFILE.cpu_only) and free_vram_gb() > 0
    _record("paddle_ocr", {"use_gpu": use_gpu})
    return use_gpu


# ── Captioner (moondream2, stage2b frame captioning) ────────────────────────
# CONFIRMED (approx.) — two independent sources agree ~4GB/4.3GB in bfloat16.
# Only tier currently used.
CAPTIONER_TIERS = [
    {"model": "vikhyatk/moondream2", "revision": "2025-01-09",
     "dtype": "bfloat16", "vram_gb": 4},
]
# Per-item VRAM guess for batch_answer() over a list of frames — UNVERIFIED,
# picked conservatively. pipeline/stage2b_visual/captioner.py's caption_batch()
# doesn't currently cap batch size at all (processes whatever list it's given
# in one shot), and isn't wired to read this — it's computed here purely so
# log_summary() can show a recommended figure. Wire it into captioner.py as a
# follow-up if you want it enforced, not done in this pass.
_CAPTIONER_PER_ITEM_GB = 0.3


def resolve_captioning_enabled() -> bool:
    if PROFILE.cpu_only:
        _record("captioner", {"enabled": False, "reason": "cpu_only"})
        return False
    tier = CAPTIONER_TIERS[0]
    free = free_vram_gb()
    enabled = free >= tier["vram_gb"]
    batch_size = suggest_batch_size(free - tier["vram_gb"], _CAPTIONER_PER_ITEM_GB) if enabled else 0
    _record("captioner", {"enabled": enabled, "model": tier["model"],
                          "suggested_batch_size": batch_size})
    return enabled


# ── Diarizer (pyannote.audio, stage2a speaker diarization) ──────────────────
# CONFIRMED (approx.) figures, but read the warnings below before trusting
# the community-1 entry:
#   1. requirements/dev-audio.txt pins pyannote.audio==3.1.1 RIGHT NOW — not
#      3.3.2. Whether speaker-diarization-community-1 even loads on 3.1.1 is
#      NOT verified here (no internet access in this environment to check).
#      If it requires a newer pyannote.audio, selecting this tier will fail
#      at runtime the first time free VRAM allows it to be picked — which,
#      on the 5090, is basically always. Verify compatibility (or bump the
#      pin deliberately) before this tier is ever actually exercised.
#   2. speaker-diarization-community-1 on pyannote.audio>=4.0.x has a KNOWN
#      BUG causing ~9.5GB peak VRAM — a 6x regression from the ~2.6GB figure
#      below (github.com/pyannote/pyannote-audio/issues/1963, open as of
#      Dec 2025). Do NOT upgrade pyannote.audio past 3.3.2 without checking
#      whether that issue is fixed.
#   3. "Largest tier that fits" will pick community-1 over 3.1 on the 5090
#      (2.6GB trivially fits) — i.e. this changes the diarization model
#      actually used in production away from what's hardcoded today
#      (speaker-diarization-3.1), not just an infra refactor.
DIARIZER_TIERS = [
    {"model": "pyannote/speaker-diarization-3.1", "vram_gb": 1.6},          # today's actual hardcoded model
    {"model": "pyannote/speaker-diarization-community-1", "vram_gb": 2.6},  # see warnings above
]


def resolve_diarizer() -> dict:
    if PROFILE.cpu_only:
        return _record("diarizer", {"model": DIARIZER_TIERS[0]["model"], "device": "cpu"})
    tier = _largest_fitting(DIARIZER_TIERS, free_vram_gb())
    return _record("diarizer", {"model": tier["model"], "device": "cuda"})


def log_summary() -> None:
    """Call once at worker startup, after all stages have loaded, so this
    reports what was ACTUALLY picked (see _RESOLVED_LOG docstring above) —
    not a recomputation against post-load leftover VRAM."""
    if PROFILE.cpu_only:
        print("[gpu_profile] no GPU detected — CPU mode")
    else:
        for g in PROFILE.gpus:
            tag = " <- assigned to this process" if g.index == PROFILE.assigned_index else ""
            print(f"[gpu_profile] GPU {g.index}: {g.name} — "
                  f"{g.total_vram_gb:.1f}GB total, {g.free_vram_gb_at_boot:.1f}GB free at boot, "
                  f"compute capability {g.compute_capability}{tag}")

    if not _RESOLVED_LOG:
        print("[gpu_profile] no stages resolved yet (nothing has read a "
              "GPU-tier config.* attribute)")
        return

    for stage, result in _RESOLVED_LOG.items():
        print(f"[gpu_profile] {stage}: {result}")
