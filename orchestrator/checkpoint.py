import json
import os


class Checkpoint:
    """Per-video JSON checkpoint so a worker crash doesn't force a full re-run.

    Stage 2 (Whisper/diarization/SigLIP/YOLO/PaddleOCR/captioning on GPU) is the
    expensive part of a job — re-running it on every retry wastes GPU-hours at
    99k-video scale (KAVES gap analysis §3.1). This persists stage outputs per
    video under its work_dir so a retry resumes from the last completed stage
    instead of restarting from stage 1.
    """

    def __init__(self, work_dir: str):
        self.path = os.path.join(work_dir, "checkpoint.json")

    def load(self) -> dict:
        if not os.path.exists(self.path):
            return {}
        try:
            with open(self.path) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}

    def save(self, **updates) -> None:
        data = self.load()
        data.update(updates)
        tmp = f"{self.path}.tmp"
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)  # atomic — a crash mid-write can't corrupt the checkpoint

    def clear(self) -> None:
        try:
            os.remove(self.path)
        except FileNotFoundError:
            pass
