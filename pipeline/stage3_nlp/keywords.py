from keybert import KeyBERT
from yake import KeywordExtractor


class KeywordExtractorHybrid:
    def __init__(self):
        # Multilingual so KeyBERT's semantic half works for Tamil/Hindi/Telugu too,
        # not just English (matches pipeline/stage3_nlp/embedder.py's model choice).
        self.kbert = KeyBERT(model="paraphrase-multilingual-MiniLM-L12-v2")
        self._yake_cache = {}
        print("[Keywords] KeyBERT (multilingual) + YAKE ready")

    def _yake_for(self, lang: str) -> KeywordExtractor:
        if lang not in self._yake_cache:
            try:
                self._yake_cache[lang] = KeywordExtractor(lan=lang, n=3, dedupLim=0.7, top=20)
            except Exception:
                # YAKE has no stopword list for this language (e.g. Tamil/Telugu) —
                # fall back to the language-agnostic default rather than erroring.
                print(f"[Keywords] YAKE has no '{lang}' stopword list, falling back to 'en'")
                self._yake_cache[lang] = self._yake_cache.setdefault(
                    "en", KeywordExtractor(lan="en", n=3, dedupLim=0.7, top=20))
        return self._yake_cache[lang]

    def extract(self, text: str, top_n: int = 25, language: str = "en") -> list:
        if not text.strip():
            return []
        semantic = {kw: score for kw, score in
                    self.kbert.extract_keywords(text, keyphrase_ngram_range=(1, 3),
                                                top_n=top_n, use_mmr=True, diversity=0.5)}
        yake = self._yake_for(language)
        statistical = {kw: (1 - score) for kw, score in yake.extract_keywords(text)
                       if kw.lower() not in {k.lower() for k in semantic}}
        merged = {**semantic, **statistical}
        return sorted(merged, key=merged.get, reverse=True)[:top_n]
