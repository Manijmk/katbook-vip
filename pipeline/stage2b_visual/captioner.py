import config


class FrameCaptioner:
    """
    moondream2 frame captioning.
    Disabled when config.CAPTIONING_ENABLED=False (default on 16GB dev machine).
    Re-enabled automatically in production when KATBOOK_ENV=production.
    """
    def __init__(self):
        self._model = None
        if config.CAPTIONING_ENABLED:
            self._load()
        else:
            print("[FrameCaptioner] Disabled (CAPTIONING_ENABLED=False). "
                  "OCR + SigLIP will substitute.")

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM
        device = "cuda" if config.WHISPER_DEVICE == "cuda" else "cpu"
        self._model = AutoModelForCausalLM.from_pretrained(
            "vikhyatk/moondream2", revision="2025-01-09",
            trust_remote_code=True, torch_dtype=torch.bfloat16,
        ).to(device).eval()

    def caption(self, image_path: str) -> str:
        if not self._model:
            return ""
        from PIL import Image
        import torch
        with torch.no_grad():
            result = self._model.caption(Image.open(image_path).convert("RGB"), length="normal")
        return result.get("caption", "") if isinstance(result, dict) else str(result)

    def caption_batch(self, paths: list) -> list:
        if not self._model:
            return [""] * len(paths)
        from PIL import Image
        import torch
        images = [Image.open(p).convert("RGB") for p in paths]
        with torch.no_grad():
            return self._model.batch_answer(
                images=images,
                prompts=["Describe this educational video frame."] * len(images),
            )
