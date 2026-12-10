"""Transformers generation and context-bound citation checks."""

from __future__ import annotations

import re
from typing import Any


CITATION_RE = re.compile(r"\[(?!ABSTAIN\])([^\]]+)\]")


def render_context(selected: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{p['passage_id']}] {p['text']}" for p in selected)


def check_citations(answer: str, context_passage_ids: list[str]) -> dict[str, Any]:
    ids = CITATION_RE.findall(answer)
    allowed = set(context_passage_ids)
    invalid = sorted({pid for pid in ids if pid not in allowed})
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+|\n+", answer) if s.strip()]
    claim_sentences = [s for s in sentences if not s.startswith("[")]
    uncited_claims = [s for s in claim_sentences if not CITATION_RE.search(s)]
    return {
        "citation_ids": ids,
        "citation_count": len(ids),
        "invalid_citation_ids": invalid,
        "citation_valid": not invalid,
        "claim_sentence_count": len(claim_sentences),
        "uncited_claim_sentence_count": len(uncited_claims),
        "all_claim_sentences_cited": not uncited_claims,
    }


class TransformersGenerator:
    def __init__(self, model_name: str, revision: str = "main", do_sample: bool = False, enable_thinking: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, device_map="auto")
        self.do_sample = do_sample
        self.enable_thinking = enable_thinking

    def token_count(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def answer(self, question: str, language: str, selected: list[dict[str, Any]], max_new_tokens: int) -> tuple[str, int, int]:
        language_name = {"en": "English", "ta": "Tamil"}[language]
        context = render_context(selected)
        prompt = (
            f"Answer only in {language_name}. Use only the supplied passages. If they do not support an answer, "
            "begin with the exact marker [ABSTAIN], then explain the abstention in the requested language. "
            "For an answer, do not include [ABSTAIN]. End every factual claim sentence with one or more exact passage IDs in square brackets. "
            "Do not cite an ID that is not present in the context.\n\n"
            f"Question: {question}\n\nPassages:\n{context}"
        )
        messages = [{"role": "user", "content": prompt}]
        try:
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking)
        except TypeError:
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)
        input_length = int(inputs["input_ids"].shape[1])
        output = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=self.do_sample, pad_token_id=self.tokenizer.eos_token_id)
        new_tokens = output[0, input_length:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text, self.token_count(context), int(new_tokens.shape[0])
