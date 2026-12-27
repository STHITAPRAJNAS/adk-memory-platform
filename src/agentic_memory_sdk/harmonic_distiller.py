
import re


from .models import (
    ExtractionPayload,
)

class HarmonicDistiller:
    """
    Distills raw episodic turns and ontology `ExtractionPayload`s into:
      - `primary_abstraction` (6-10 word entity-anchored canonical topic phrase)
      - `cue_anchors` (1-4 distinct 2-5 word `[Main Entity] + [Key Aspect]` semantic hooks)
    """

    _LEAD_IN_PATTERNS = (
        re.compile(r"^(?:hi|hello|hey|FYI|fyi|note|please note|just letting you know|update)\s*[,:\-!]\s*", re.I),
        re.compile(r"^(?:user|assistant|agent|system)\s*:\s*", re.I),
    )
    _STOPWORDS = frozenset(
        {
            "the",
            "a",
            "an",
            "and",
            "or",
            "but",
            "if",
            "then",
            "than",
            "that",
            "this",
            "these",
            "those",
            "with",
            "from",
            "into",
            "onto",
            "for",
            "about",
            "over",
            "under",
            "after",
            "before",
            "during",
            "while",
            "where",
            "when",
            "what",
            "which",
            "who",
            "whom",
            "whose",
            "why",
            "how",
            "was",
            "were",
            "is",
            "are",
            "am",
            "be",
            "been",
            "being",
            "has",
            "have",
            "had",
            "did",
            "does",
            "do",
            "will",
            "would",
            "should",
            "could",
            "might",
            "must",
            "can",
            "may",
            "very",
            "really",
            "just",
            "also",
            "only",
            "some",
            "more",
            "most",
            "other",
            "such",
            "there",
            "their",
            "they",
            "them",
            "his",
            "her",
            "hers",
            "him",
            "he",
            "she",
            "it",
            "its",
            "our",
            "ours",
            "your",
            "yours",
            "you",
            "me",
            "my",
            "mine",
            "we",
            "us",
            "to",
            "in",
            "on",
            "at",
            "by",
            "of",
            "as",
            "so",
            "up",
            "out",
            "no",
            "not",
            "all",
            "any",
            "hey",
            "hi",
            "hello",
            "wow",
            "yeah",
            "yep",
            "nope",
            "cool",
            "good",
            "great",
            "nice",
            "awesome",
            "thanks",
            "thank",
            "oh",
            "ah",
            "haha",
            "lol",
            "well",
            "sure",
            "okay",
            "ok",
            "anything",
            "something",
            "nothing",
            "everything",
        }
    )
    _NON_ENTITY_WORDS = frozenset(
        {
            "policy",
            "guardrail",
            "lesson",
            "hypothesis",
            "pending",
            "completed",
            "routine",
            "hey",
            "hi",
            "hello",
            "wow",
            "yeah",
            "yep",
            "cool",
            "good",
            "great",
            "nice",
            "awesome",
            "thanks",
            "thank",
            "love",
            "happy",
            "glad",
            "sorry",
            "sure",
            "well",
            "also",
            "just",
            "today",
            "yesterday",
            "tomorrow",
            "yes",
            "no",
        }
    )
    # Explicit identifier tokens like ORD-88410, FC-Dallas-03, payment-router-01, Project Nexus
    _ID_TOKEN_RE = re.compile(
        r"\b(?:[A-Z]{2,}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[a-z]{3,}(?:-[a-z0-9]+){1,3}|[A-Z][a-z]+(?:\s+[A-Z][a-z0-9]+){0,2})\b"
    )
    _CLAUSE_SPLIT_RE = re.compile(
        r"(?:\s*[;|]\s*|\.\s+|\s+(?:because|after|due to|while|and also|and flagged|and requested|but|whereas)\s+)",
        re.I,
    )

    @classmethod
    def _clean_text(cls, text: str) -> str:
        s = " ".join(text.strip().split())
        for pat in cls._LEAD_IN_PATTERNS:
            s = pat.sub("", s).strip()
        return s

    @classmethod
    def _extract_anchor_entities(
        cls, text: str, payload: ExtractionPayload | None
    ) -> list[str]:
        anchors: list[str] = []
        if payload:
            for ent in payload.entities:
                name = ent.canonical_name.strip()
                if name and name not in anchors:
                    anchors.append(name)
            for fact in payload.facts:
                for name in (fact.source_entity.strip(), fact.target_entity.strip()):
                    if name and name not in anchors:
                        anchors.append(name)

        for m in cls._ID_TOKEN_RE.finditer(text):
            cand = m.group(0).strip()
            # Strip leading conversational interjections from multi-word capitalized matches ("Hey Mel" -> "Mel")
            parts = cand.split()
            while parts and (
                parts[0].lower() in cls._STOPWORDS or parts[0].lower() in cls._NON_ENTITY_WORDS
            ):
                parts.pop(0)
            while parts and (
                parts[-1].lower() in cls._STOPWORDS or parts[-1].lower() in cls._NON_ENTITY_WORDS
            ):
                parts.pop()
            cand = " ".join(parts).strip()
            if not cand or cand.lower() in cls._STOPWORDS or cand.lower() in cls._NON_ENTITY_WORDS or len(cand) < 3:
                continue
            if cand not in anchors:
                anchors.append(cand)
        return anchors[:5]

    @classmethod
    def _extract_candidate_entities(cls, text: str) -> list[str]:
        return cls._extract_anchor_entities(text, None)

    @classmethod
    def distill_primary_abstraction(cls, text: str, max_words: int = 10) -> str:
        primary, _cues = cls.distill(text, payload=None, max_cues=1)
        words = primary.split()
        return " ".join(words[:max_words]).rstrip(".,;:")

    @classmethod
    def distill_cue_anchors(
        cls,
        text: str,
        primary_abstraction: str = "",
        max_cues: int = 4,
    ) -> list[str]:
        _primary, cues = cls.distill(text, payload=None, max_cues=max_cues + 1)
        if primary_abstraction:
            p_norm = " ".join(primary_abstraction.strip().lower().split())
            cues = [c for c in cues if " ".join(c.lower().split()) != p_norm]
        return cues[:max_cues]

    @classmethod
    def _meaningful_words(cls, phrase: str, exclude: set[str] | None = None) -> list[str]:
        excl = exclude or set()
        words: list[str] = []
        for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]*", phrase):
            low = tok.lower()
            if low in cls._STOPWORDS or low in excl or len(low) < 2:
                continue
            words.append(tok)
        return words

    @classmethod
    def distill(
        cls,
        content_text: str,
        payload: ExtractionPayload | None = None,
        max_cues: int = 4,
    ) -> tuple[str, list[str]]:
        """
        Returns `(primary_abstraction, cue_anchors)` for an episodic turn.
        """
        cleaned = cls._clean_text(content_text)
        if not cleaned:
            return "", []

        anchors = cls._extract_anchor_entities(cleaned, payload)
        main_entity = anchors[0] if anchors else ""

        # 1. Primary Abstraction (6-10 words, self-contained & entity-anchored)
        primary = ""
        if payload and payload.primary_abstraction.strip():
            words = payload.primary_abstraction.strip().split()
            primary = " ".join(words[:12]).rstrip(".,;:")

        if not primary and payload and payload.facts:
            f0 = payload.facts[0]
            pred_human = f0.predicate.lower().replace("_", " ")
            primary = f"{f0.source_entity} {pred_human} {f0.target_entity}"
            if len(payload.facts) > 1:
                f1 = payload.facts[1]
                extra = f"and {f1.target_entity}"
                if len((primary + " " + extra).split()) <= 11:
                    primary = f"{primary} {extra}"

        if not primary:
            clauses = [c.strip() for c in cls._CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]
            first_clause = clauses[0] if clauses else cleaned
            clause_words = first_clause.split()
            if len(clause_words) <= 10:
                primary = first_clause.rstrip(".,;:")
            else:
                salient = cls._meaningful_words(first_clause)
                if main_entity:
                    ent_tokens = set(main_entity.lower().split())
                    rest = [w for w in salient if w.lower() not in ent_tokens][:7]
                    primary = f"{main_entity} {' '.join(rest)}".strip()
                else:
                    primary = " ".join(salient[:9]).strip()
            if not primary:
                primary = " ".join(cleaned.split()[:9]).rstrip(".,;:")

        primary_norm = " ".join(primary.lower().split())
        primary_token_set = {w.lower() for w in re.findall(r"[A-Za-z0-9_\-]+", primary)}

        # 2. Cue Anchors (1-4 distinct 2-5 word `[Main Entity] + [Key Aspect]` phrases)
        raw_cues: list[str] = []
        if payload and payload.cue_anchors:
            for c in payload.cue_anchors:
                cs = " ".join(c.strip().split()).rstrip(".,;:")
                if cs:
                    raw_cues.append(cs)

        # Ontology fact & entity facet cues
        if payload:
            for fact in payload.facts:
                pred_words = [
                    w for w in fact.predicate.lower().split("_") if w not in cls._STOPWORDS and len(w) > 2
                ]
                aspect = " ".join(pred_words[:2])
                if fact.source_entity and aspect:
                    raw_cues.append(f"{fact.source_entity} {aspect}")
                if fact.target_entity and aspect:
                    raw_cues.append(f"{fact.target_entity} {aspect}")
            for ent in payload.entities:
                cls_tail = ent.entity_class.split(":")[-1]
                cls_words = re.sub(r"([a-z])([A-Z])", r"\1 \2", cls_tail).lower().strip()
                if ent.canonical_name and cls_words and cls_words not in ("object", "concept", "actor", "thing"):
                    raw_cues.append(f"{ent.canonical_name} {cls_words}")

        # Multi-clause secondary facet cues (perspectives beyond the first clause / primary abstraction)
        clauses = [c.strip() for c in cls._CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]
        ent_prefix = main_entity
        ent_low_tokens = {w.lower() for w in ent_prefix.split()} if ent_prefix else set()
        for idx, clause in enumerate(clauses):
            aspect_words = cls._meaningful_words(clause, exclude=ent_low_tokens)
            # For clause 0, prefer tail aspect words not already dominating primary_abstraction
            if idx == 0 and len(aspect_words) > 3:
                novel_tail = [w for w in aspect_words if w.lower() not in primary_token_set]
                chosen = (novel_tail or aspect_words[-2:])[:3]
            else:
                chosen = aspect_words[:3]
            if not chosen:
                continue
            if ent_prefix:
                cue_cand = f"{ent_prefix} {' '.join(chosen)}"
                raw_cues.append(cue_cand)
            elif payload is not None and len(chosen) >= 2:
                raw_cues.append(" ".join(chosen[:4]))

        # Pair secondary entities with key aspect words for cross-entity bridging
        for sec_ent in anchors[1:3]:
            sec_low = {w.lower() for w in sec_ent.split()}
            aspect_words = [
                w for w in cls._meaningful_words(cleaned, exclude=sec_low | ent_low_tokens)
            ][:2]
            if aspect_words:
                raw_cues.append(f"{sec_ent} {' '.join(aspect_words)}")

        # Filter & deduplicate cues:
        # - 2 to 5 words
        # - Not identical to primary_abstraction
        # - Distinct facets (avoid near-duplicate token sets)
        final_cues: list[str] = []
        seen_token_sets: list[set[str]] = []
        for cand in raw_cues:
            words = cand.split()
            if len(words) < 2:
                continue
            if len(words) > 5:
                cand = " ".join(words[:5])
                words = cand.split()
            cand_norm = " ".join(cand.lower().split())
            if cand_norm == primary_norm:
                continue
            tset = {w.lower() for w in words}
            if any(
                len(tset & prev) / max(1, min(len(tset), len(prev))) >= 0.80
                for prev in seen_token_sets
            ):
                continue
            final_cues.append(cand)
            seen_token_sets.append(tset)
            if len(final_cues) >= max_cues:
                break

        return primary, final_cues
