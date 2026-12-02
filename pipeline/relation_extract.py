"""Bedrock relation extraction with claim-level evidence quotes.

Replaces Semantica's RelationExtractor LLM path while keeping the same user-prompt
shape and returning Semantica ``Relation`` objects for the rest of the pipeline.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator
from semantica.semantic_extract.methods import match_entity
from semantica.semantic_extract.types import Entity, Relation
from semantica.utils.exceptions import ProcessingError

__all__ = ["extract_relations_with_evidence"]

# Cap entity list size in the prompt (same default as Semantica extract_relations_llm).
_MAX_ENTITIES_PROMPT = 80


class _RelationOut(BaseModel):
    subject: str
    predicate: str
    object: str
    confidence: float = 0.9
    evidence_quote: str = ""

    @field_validator("subject", "predicate", "object", "evidence_quote", mode="before")
    @classmethod
    def _as_str(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value).strip()

    @field_validator("confidence", mode="before")
    @classmethod
    def _as_conf(cls, value: Any) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.9


class _RelationsResponse(BaseModel):
    relations: list[_RelationOut] = Field(default_factory=list)


def _relation_types_instruction(relation_types: list[str] | None) -> str:
    """Mirror Semantica's preferred-types instruction block."""
    if relation_types:
        relation_types_str = ", ".join(relation_types)
        return f"""
Preferred relation types: {relation_types_str}.
You may also use related or similar relation types if they better capture the relationship (e.g., variations, synonyms, or domain-specific relations).
If a relation doesn't fit any of the preferred types, use the most appropriate type from the preferred list or a closely related type that accurately describes the relationship."""
    return """
Extract meaningful relationships between entities. Use appropriate relation types that accurately describe how entities are connected.
Common relation types include: related_to, part_of, located_in, created_by, uses, depends_on, interacts_with, and similar variations."""


def _build_user_prompt(
    text: str,
    entities: list[Any],
    relation_types: list[str] | None,
) -> str:
    """Semantica relation user prompt + evidence_quote requirement."""
    prompt_entities = list(entities or [])
    if len(prompt_entities) > _MAX_ENTITIES_PROMPT:
        prompt_entities = prompt_entities[:_MAX_ENTITIES_PROMPT]

    entities_str = ", ".join(
        f"{getattr(e, 'text', '')} ({getattr(e, 'label', '')})" for e in prompt_entities
    )
    types_instruction = _relation_types_instruction(relation_types)

    # Based on semantica.semantic_extract.methods.extract_relations_llm (base prompt),
    # extended with a verified evidence_quote field.
    return f"""Extract relations between entities from the provided text.
Return the result as a JSON object with a "relations" key containing the list of relations.
Each relation must have 'subject', 'predicate', 'object', 'confidence', and 'evidence_quote' fields.

Example output (JSON format only):
{{
  "relations": [
    {{
      "subject": "Entity A",
      "predicate": "related_to",
      "object": "Entity B",
      "confidence": 0.95,
      "evidence_quote": "Entity A is related to Entity B in this exact sentence from the text."
    }},
    {{
      "subject": "Subject Entity",
      "predicate": "action_verb",
      "object": "Object Entity",
      "confidence": 0.90,
      "evidence_quote": "Subject Entity action_verb Object Entity"
    }}
  ]
}}

Instructions:
1. Extract relations ONLY from the text provided below.
2. Do not include any relations from the example above.
3. Use the provided entities list as a reference for subjects and objects.
4. {types_instruction}
5. evidence_quote MUST be an exact verbatim substring copied from the text below (a sentence, clause, or table row that supports the relation). Do not paraphrase. Prefer a span that mentions both subject and object when possible. If no supporting span exists, omit that relation.

Text to extract from:
{text}
Entities found in text: {entities_str}"""


def _locate_quote_in_text(text: str, quote: str) -> str | None:
    """Return the exact chunk substring for quote, or None if not grounded."""
    q = (quote or "").strip()
    if not q or not text:
        return None
    if q in text:
        return q
    pos = text.casefold().find(q.casefold())
    if pos < 0:
        return None
    exact = text[pos : pos + len(q)]
    return exact if exact.casefold() == q.casefold() else None


def _resolve_bedrock(model: str | None, **kwargs: Any) -> Any:
    """Relation evidence extraction is Bedrock-only."""
    from semantica.semantic_extract.registry import provider_registry

    from .config import get_settings
    from .provider import register_bedrock_provider

    register_bedrock_provider()
    provider_cls = provider_registry.get("bedrock")
    if provider_cls is None:
        raise ProcessingError("Bedrock provider failed to register")
    settings = get_settings()
    return provider_cls(model=model or settings.bedrock_model_id, **kwargs)


def _to_entity(text: str, entities: list[Any], *, synthetic_label: str = "UNKNOWN") -> Entity:
    matched = match_entity(text, entities) if entities else None
    if matched is not None:
        return matched
    cleaned = text.strip()
    return Entity(
        text=cleaned,
        label=synthetic_label,
        start_char=0,
        end_char=len(cleaned),
        confidence=0.8,
        metadata={"synthetic": True},
    )


def extract_relations_with_evidence(
    text: str,
    entities: list[Any],
    *,
    relation_types: list[str] | None = None,
    system_prompt: str | None = None,
    provider: str = "bedrock",  # accepted for call-site compat; always Bedrock
    llm_model: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    max_retries: int = 3,
    source_file: str = "",
    min_confidence: float = 0.0,
    **_: Any,
) -> list[Relation]:
    """Extract ontology-guided relations and attach verified claim evidence quotes.

    Uses the same Semantica-style user prompt (plus ``evidence_quote``), your
    ontology ``system_prompt``, and returns Semantica ``Relation`` objects.
    Evidence is kept only when the quote is an exact substring of ``text``.
    Always calls Bedrock (ignores ``LLM_PROVIDER=ollama``).
    """
    if not (text or "").strip():
        return []
    if not entities:
        return []

    from .config import get_settings

    settings = get_settings()
    # Never honor LLM_PROVIDER=ollama — this path is Bedrock-only.
    resolved_model = settings.bedrock_model_id
    # Nova Pro Converse max output is 10000; stay at that ceiling.
    out_tokens = 9900
    if max_tokens and int(max_tokens) > 0:
        out_tokens = min(int(max_tokens), 10000)
    _ = provider, llm_model, model

    llm = _resolve_bedrock(
        resolved_model,
        temperature=temperature if temperature is not None else settings.bedrock_temperature,
        max_tokens=out_tokens,
        max_retries=max_retries or settings.llm_max_retries,
    )
    prompt = _build_user_prompt(text, entities, relation_types)
    call_kwargs: dict[str, Any] = {
        "max_retries": max_retries,
        "temperature": temperature,
        "max_tokens": out_tokens,
    }
    if system_prompt:
        call_kwargs["system_prompt"] = system_prompt

    try:
        parsed = llm.generate_typed(prompt, _RelationsResponse, **call_kwargs)
    except Exception as exc:
        raise ProcessingError(f"Relation extraction with evidence failed: {exc}") from exc

    items = list(getattr(parsed, "relations", None) or [])
    out: list[Relation] = []
    for item in items:
        subject_text = item.subject.strip()
        object_text = item.object.strip()
        predicate = item.predicate.strip()
        if not subject_text or not object_text or not predicate:
            continue
        if float(item.confidence) < float(min_confidence or 0.0):
            continue

        subject_ent = _to_entity(subject_text, entities)
        object_ent = _to_entity(object_text, entities)

        metadata: dict[str, Any] = {
            "provider": "bedrock",
            "model": resolved_model,
            "extraction_method": "bedrock_relations_with_evidence",
        }

        grounded = _locate_quote_in_text(text, item.evidence_quote)
        if grounded:
            start = text.find(grounded)
            metadata["evidence"] = {
                "source_text": grounded,
                "quote": grounded,
                "source_file": source_file,
                "start_char": start if start >= 0 else None,
                "end_char": (start + len(grounded)) if start >= 0 else None,
                "method": "llm_verified",
                "endpoints_in_quote": (
                    subject_text.casefold() in grounded.casefold()
                    and object_text.casefold() in grounded.casefold()
                ),
            }
        else:
            metadata["evidence_missing"] = True
            if item.evidence_quote:
                metadata["evidence_rejected"] = {
                    "reason": "evidence_quote not an exact substring of chunk",
                    "proposed_quote": item.evidence_quote[:500],
                }

        out.append(
            Relation(
                subject=subject_ent,
                predicate=predicate,
                object=object_ent,
                confidence=float(item.confidence),
                context=text,
                metadata=metadata,
            )
        )
    return out
