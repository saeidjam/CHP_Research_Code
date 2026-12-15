from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from . import prompts
from .llm import LLM

HEDGES = ("may ", "might ", "could ", "possibly", "perhaps", "likely", "unlikely", "it is believed", "some argue",
          "it seems", "arguably", "probably", "suggests that", "it is thought")
OPINION = ("i think", "i believe", "in my opinion", "we believe", "fascinating", "interesting", "important to note",
           "remarkable", "should ", "it is worth", "best ", "beautiful", "amazing")
PRONOUNS = {"it", "they", "this", "these", "that", "those", "he", "she", "its", "their", "his", "her", "them"}


@dataclass
class PostProcessor:
    nlp: Any = None

    @classmethod
    def load(cls, model: str = "en_core_web_trf") -> "PostProcessor":
        try:
            import spacy
            nlp = spacy.load(model)
            try:
                if "coreferee" not in nlp.pipe_names:
                    nlp.add_pipe("coreferee")
            except Exception:
                pass
            return cls(nlp=nlp)
        except Exception:
            return cls(nlp=None)

    def sentences(self, text: str) -> list[str]:
        if self.nlp is not None:
            return [s.text.strip() for s in self.nlp(text).sents if s.text.strip()]
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
        return [p.strip() for p in parts if p.strip()]

    def _coref(self, text: str, context: str) -> str:
        if self.nlp is None or not self.nlp.has_pipe("coreferee"):
            return text
        doc = self.nlp(context + " " + text)
        off = len(context) + 1
        out, last = [], off
        for tok in doc:
            if tok.idx < off or tok.lower_ not in PRONOUNS or tok.pos_ != "PRON":
                continue
            ants = doc._.coref_chains.resolve(tok)
            if not ants:
                continue
            rep = " ".join(a.text for a in ants)
            out.append(doc.text[last:tok.idx])
            out.append(rep + ("'s" if tok.lower_ in {"its", "their", "his", "her"} else ""))
            last = tok.idx + len(tok.text)
        out.append(doc.text[last:])
        return "".join(out).strip()

    def _subject(self, text: str) -> str | None:
        if self.nlp is None:
            m = re.match(r"^((?:The |A |An )?[A-Z][\w\-]*(?: [A-Z][\w\-]*)*)\s", text)
            return m.group(1) if m else None
        for t in self.nlp(text):
            if t.dep_ in ("nsubj", "nsubjpass") and t.head.dep_ == "ROOT":
                return " ".join(x.text for x in t.subtree)
        return None

    def _has_subject_and_verb(self, text: str) -> tuple[bool, bool]:
        if self.nlp is None:
            words = text.split()
            verbish = any(re.search(r"(ed|es|s|ing)$", w) or w.lower() in {"is", "are", "was", "were", "has", "have", "had", "occurs", "began"} for w in words[1:])
            return (bool(words) and words[0][:1].isupper() and words[0].lower() not in {"and", "but", "which"}), verbish
        doc = self.nlp(text)
        subj = any(t.dep_ in ("nsubj", "nsubjpass", "expl") for t in doc)
        verb = any(t.pos_ in ("VERB", "AUX") for t in doc)
        return subj, verb

    def __call__(self, candidates: list[str], response: str) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        prev_subject: str | None = None
        context = ""
        for cand in candidates:
            for sent in self.sentences(cand):
                s = sent.strip().strip("-•* ").strip()
                if not s:
                    continue
                low = s.lower()
                if s.endswith("?") or any(h in low for h in HEDGES) or any(o in low for o in OPINION):
                    continue
                has_subj, has_verb = self._has_subject_and_verb(s)
                if not has_subj and prev_subject and has_verb:
                    s = f"{prev_subject} {s[0].lower() + s[1:]}"
                    has_subj = True
                s = self._coref(s, context or response[:2000])
                if not (has_subj and has_verb) or len(s.split()) < 3:
                    continue
                if not s.endswith("."):
                    s += "."
                key = re.sub(r"\W+", " ", s.lower()).strip()
                if key in seen:
                    continue
                seen.add(key)
                out.append(s)
                prev_subject = self._subject(s) or prev_subject
                context = (context + " " + s)[-2000:]
        return out


class ClaimExtractor:
    def __init__(self, llm: LLM, model_key: str, post: PostProcessor):
        self.llm, self.model_key, self.post = llm, model_key, post

    async def __call__(self, response: str) -> list[str]:
        if not response.strip():
            return []
        data, _ = await self.llm.json(self.model_key, [
            {"role": "system", "content": prompts.EXTRACTOR},
            {"role": "user", "content": response},
        ], max_tokens=2048)
        cands = data.get("claims", data) if isinstance(data, dict) else data
        cands = [c.strip() for c in cands if isinstance(c, str) and c.strip()]
        return self.post(cands, response)
