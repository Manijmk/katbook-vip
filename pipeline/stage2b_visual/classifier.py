import open_clip
import torch
from PIL import Image
import config

SCENE_PROMPTS = [
    "teacher at whiteboard explaining",
    "slide presentation with text and diagrams",
    "laboratory experiment with scientific equipment",
    "student discussion or question and answer",
    "diagram or chart explanation",
    "animated educational visualization",
    "text-heavy information slide",
    "demonstration with physical objects",
]


class SceneClassifier:
    def __init__(self):
        self.device = config.SIGLIP_DEVICE
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-16-SigLIP", pretrained="webli"
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer("ViT-B-16-SigLIP")
        self._text_feats = self._encode_prompts()
        print(f"[SceneClassifier] SigLIP-B/16 on {self.device}")

    def _encode_prompts(self):
        tokens = self.tokenizer(SCENE_PROMPTS).to(self.device)
        with torch.no_grad():
            feats = self.model.encode_text(tokens)
            return feats / feats.norm(dim=-1, keepdim=True)

    def classify(self, image_path: str) -> dict:
        img = self.preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            img_feats = self.model.encode_image(img)
            img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
            probs = (100.0 * img_feats @ self._text_feats.T).softmax(dim=-1)
        scores = {SCENE_PROMPTS[i]: float(probs[0][i]) for i in range(len(SCENE_PROMPTS))}
        return {"scores": scores, "dominant": max(scores, key=scores.get),
                "dominant_confidence": max(scores.values())}
