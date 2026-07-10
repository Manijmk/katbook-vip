import json
import os
from openai import OpenAI
from jinja2 import Environment, FileSystemLoader
from .schema import VideoSegmentTag
import config

CONFIDENCE_RETRY_THRESHOLD = 0.60  # re-ask if first pass is less certain than this


class LLMFuser:
    def __init__(self, taxonomy: dict, glossary: list):
        self.client   = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)
        self.taxonomy = taxonomy
        # Precomputed once — the prompt only ever needs subject NAMES (the model
        # picks/derives its own topic freely), never the full chapters/topics
        # tree. Passing the whole taxonomy dict into the template on every call
        # was bloating every single LLM request (first pass AND refinement) with
        # tens of KB of JSON that was never actually used by the model.
        self.subject_names = [s["name"] for s in taxonomy.get("subjects", [])]
        self.glossary = glossary
        prompt_dir    = os.path.join(os.path.dirname(__file__), "prompts")
        env           = Environment(loader=FileSystemLoader(prompt_dir))
        self.template = env.get_template("fusion.j2")
        print(f"[LLM] {config.LLM_BASE_URL} model={config.LLM_MODEL}")

    # ── Public entry-point ─────────────────────────────────────────────────
    def tag_segment(self, transcript_text: str, nlp: dict, frames: list) -> VideoSegmentTag:
        tag = self._call(transcript_text, nlp, frames)

        # Second pass: if confidence is low, give the model its own draft and
        # ask it to reconsider with a stricter "no General" instruction.
        if tag.confidence < CONFIDENCE_RETRY_THRESHOLD:
            print(f"[LLM] low confidence ({tag.confidence:.2f}), running refinement pass")
            tag = self._refinement_pass(tag, transcript_text, nlp, frames)

        return tag

    # ── First pass ─────────────────────────────────────────────────────────
    def _call(self, transcript_text: str, nlp: dict, frames: list) -> VideoSegmentTag:
        prompt = self.template.render(
            subjects           = self.subject_names,
            glossary           = self.glossary[:100],
            transcript         = transcript_text[:3000],
            ocr_text           = " | ".join(t for f in frames for t in f.get("ocr_text", []))[:800],
            scene_labels       = [f["scene"]["dominant"] for f in frames[:5]],
            detected_objects   = list({d["class"] for f in frames for d in f.get("objects", [])}),
            frame_captions     = [f.get("caption", "") for f in frames[:3]],
            candidate_keywords = nlp.get("keywords", [])[:20],
            named_entities     = [e["text"] for e in nlp.get("entities", [])[:15]],
        )
        return self._complete(prompt, temperature=0.0)

    # ── Refinement pass ────────────────────────────────────────────────────
    def _refinement_pass(self, draft: VideoSegmentTag, transcript_text: str,
                         nlp: dict, frames: list) -> VideoSegmentTag:
        subjects = self.subject_names
        chapters = {
            s["name"]: [c["name"] for c in s.get("chapters", [])]
            for s in self.taxonomy.get("subjects", [])
        }

        refinement_prompt = f"""Your previous classification of this video segment was:
{json.dumps(draft.model_dump(), indent=2)}

STRICT REVIEW RULES — you MUST fix any violation:
1. subject: must be one of {subjects}
2. topic: must NOT be "General", "Unknown", or vague — derive it from the transcript below
3. summary: must be 2-3 student-facing sentences that mention the specific concept covered
4. confidence: set to 0.0 ONLY if the transcript is completely unintelligible

TRANSCRIPT (re-read carefully):
{transcript_text[:3000]}

OCR FROM SLIDES:
{" | ".join(t for f in frames for t in f.get("ocr_text", []))[:800] or "None"}

KEYWORDS DETECTED: {", ".join(nlp.get("keywords", [])[:20]) or "None"}

Available chapters per subject:
{json.dumps(chapters, indent=2)}

Return ONLY corrected JSON. No markdown. No explanation."""

        refined = self._complete(refinement_prompt, temperature=0.1)

        # Keep whichever result is more confident
        if refined.confidence >= draft.confidence:
            return refined
        return draft

    # ── Shared LLM call ────────────────────────────────────────────────────
    def _complete(self, prompt: str, temperature: float = 0.0) -> VideoSegmentTag:
        system_msg = (
            "You are a precise educational content tagger for the Katbook platform. "
            "Return ONLY valid JSON matching this exact schema, nothing else:\n"
            + json.dumps(VideoSegmentTag.model_json_schema(), indent=2)
        )

        response = self.client.chat.completions.create(
            model       = config.LLM_MODEL,
            messages    = [{"role": "system", "content": system_msg},
                           {"role": "user",   "content": prompt}],
            max_tokens  = config.LLM_MAX_TOKENS,
            temperature = temperature,
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown code fences if the model wraps output
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        try:
            return VideoSegmentTag(**json.loads(raw))
        except Exception as e:
            print(f"[LLM] JSON parse error: {e}  raw={raw[:200]}")
            return VideoSegmentTag(
                topic="Unknown", subtopics=[], content_type="lecture",
                difficulty="intermediate", grade_level="Unknown",
                subject="Unknown", summary="Classification failed.",
                tags=[], speaker_role="unknown", language="en",
                has_visual_content=False, confidence=0.0,
            )