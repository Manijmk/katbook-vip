import spacy
import config

KEEP = {"PERSON", "ORG", "GPE", "PRODUCT", "EVENT", "LAW", "WORK_OF_ART"}

# spaCy ships no trained NER pipeline for Tamil or Telugu (and none of the
# stock Hindi options are worth trusting either) — config.SPACY_MODEL only
# covers English. Running it on other languages doesn't error, it just tags
# garbage silently, which is worse than skipping (KAVES gap analysis §2.1).
# Real multilingual NER needs a different model (e.g. ai4bharat/IndicNER).
SUPPORTED_LANGUAGES = {"en"}


class NERExtractor:
    def __init__(self):
        self.nlp = spacy.load(config.SPACY_MODEL)
        print(f"[NER] spaCy model: {config.SPACY_MODEL} (supports: {SUPPORTED_LANGUAGES})")

    def extract(self, text: str, language: str = "en") -> list:
        if language not in SUPPORTED_LANGUAGES:
            print(f"[NER] skipping — no NER model available for language={language!r}")
            return []
        doc = self.nlp(text[:50000])
        seen, out = set(), []
        for ent in doc.ents:
            if ent.label_ in KEEP and ent.text.lower() not in seen:
                seen.add(ent.text.lower())
                out.append({"text": ent.text, "label": ent.label_})
        return out
