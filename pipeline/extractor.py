"""Ontology-guided entity, relation, and triplet extraction using Semantica."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from semantica.deduplication import DuplicateDetector, EntityMerger
from semantica.semantic_extract import (
    CoreferenceResolver,
    NamedEntityRecognizer,
    RelationExtractor,
    TripletExtractor,
)

from .chunker import chunk_document
from .config import Settings, get_settings
from .ontology_loader import LoadedOntology
from .provider import register_bedrock_provider


def _dump_entity(entity: Any) -> dict[str, Any]:
    if isinstance(entity, dict):
        return {
            "text": str(entity.get("text") or entity.get("name") or ""),
            "label": str(entity.get("label") or entity.get("type") or ""),
            "confidence": float(entity.get("confidence", 1.0) or 1.0),
            "metadata": entity.get("metadata") or {},
        }
    return {
        "text": str(getattr(entity, "text", "") or ""),
        "label": str(getattr(entity, "label", "") or ""),
        "confidence": float(getattr(entity, "confidence", 1.0) or 1.0),
        "metadata": getattr(entity, "metadata", None) or {},
    }


def _dump_relation(rel: Any) -> dict[str, Any]:
    subj = getattr(rel, "subject", None)
    obj = getattr(rel, "object", None)
    return {
        "subject": str(getattr(subj, "text", subj) or ""),
        "predicate": str(getattr(rel, "predicate", "") or ""),
        "object": str(getattr(obj, "text", obj) or ""),
        "confidence": float(getattr(rel, "confidence", 1.0) or 1.0),
        "metadata": getattr(rel, "metadata", None) or {},
    }


def _dump_triplet(triplet: Any) -> dict[str, Any]:
    return {
        "subject": str(getattr(triplet, "subject", "") or ""),
        "predicate": str(getattr(triplet, "predicate", "") or ""),
        "object": str(getattr(triplet, "object", "") or ""),
        "confidence": float(getattr(triplet, "confidence", 1.0) or 1.0),
        "metadata": getattr(triplet, "metadata", None) or {},
    }


def _write_step(step_dir: Path | None, filename: str, payload: dict[str, Any]) -> None:
    if step_dir is None:
        return
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / filename).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


@dataclass
class RawExtractionResult:
    """Raw outputs from Semantica extractors prior to schema validation."""

    entities: list[Any] = field(default_factory=list)
    relations: list[Any] = field(default_factory=list)
    triplets: list[Any] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


FALLBACK_ENTITY_LABEL = "Other"
FALLBACK_RELATION_PREDICATE = "otherRelation"


def _set_metadata_field(obj: Any, key: str, value: Any) -> None:
    """Safely attach a key/value pair to an extracted object's metadata dict."""
    meta = getattr(obj, "metadata", None)
    if not isinstance(meta, dict):
        meta = {}
        try:
            obj.metadata = meta
        except Exception:
            return
    meta[key] = value


class OntologyGuidedExtractor:
    """Runs Semantica NER, coreference, deduplication, relations, and triplets."""

    def __init__(
        self,
        ontology: LoadedOntology,
        *,
        settings: Settings | None = None,
        provider: str = "bedrock",
    ):
        self.ontology = ontology
        self.settings = settings or get_settings()
        self.provider = provider
        self.model = self.settings.bedrock_model_id

        if self.provider == "bedrock":
            register_bedrock_provider()

        self.ner = NamedEntityRecognizer(
            methods=["llm"],
            entity_types=self.ontology.entity_types,
            confidence_threshold=self.settings.min_extraction_confidence,
            merge_overlapping=True,
            merge_strategy="union",
        )
        self.coref_resolver = CoreferenceResolver(method="llm", provider=self.provider)
        self.duplicate_detector = DuplicateDetector(
            similarity_threshold=0.9,
            confidence_threshold=0.75,
        )
        self.entity_merger = EntityMerger(preserve_provenance=True)
        self.relation_extractor = RelationExtractor(
            method="llm",
            relation_types=self.ontology.relation_types,
            confidence_threshold=self.settings.min_extraction_confidence,
        )
        self.triplet_extractor = TripletExtractor(method="llm", include_provenance=True)

    def _build_entity_system_prompt(self) -> str:
        allowed = ", ".join(self.ontology.entity_types)
        return (
            "You are a strict ontology-constrained entity extractor. "
            f"You MUST ONLY use entity types from this exact list: [{allowed}]. "
            f"Do NOT invent, rename, or create any new entity types. "
            f"If an extracted entity does not clearly match any provided type, "
            f"you MUST label it as '{FALLBACK_ENTITY_LABEL}'."
        )

    def _build_relation_system_prompt(self) -> str:
        allowed = ", ".join(self.ontology.relation_types)
        return (
            "You are a strict ontology-constrained relationship extractor. "
            f"You MUST ONLY use relationship predicates from this exact list: [{allowed}]. "
            f"Do NOT invent, rename, or create any new predicates. "
            f"If a relationship does not clearly match any provided predicate, "
            f"you MUST use '{FALLBACK_RELATION_PREDICATE}'."
        )

    def _normalize_entities(
        self,
        entities: list[Any],
        applied_aliases: dict[str, str] | None = None,
    ) -> list[Any]:
        """Map extracted entity labels to canonical ontology concepts; fallback unknown labels to Other."""
        concepts = self.ontology.schema.concepts
        for entity in entities:
            raw_label = getattr(entity, "label", None)
            if not isinstance(raw_label, str) or not raw_label.strip():
                try:
                    entity.label = FALLBACK_ENTITY_LABEL
                    _set_metadata_field(entity, "original_label", raw_label or "")
                    _set_metadata_field(entity, "fallback_reason", "empty_label")
                except Exception:
                    pass
                continue

            canonical = self.ontology.normalize_entity_label(raw_label)
            if canonical in concepts:
                if canonical != raw_label:
                    if applied_aliases is not None:
                        applied_aliases[raw_label] = canonical
                    _set_metadata_field(entity, "original_label", raw_label)
                    _set_metadata_field(entity, "mapped_from_alias", True)
                    try:
                        entity.label = canonical
                    except Exception:
                        pass
            else:
                _set_metadata_field(entity, "original_label", raw_label)
                _set_metadata_field(entity, "fallback_reason", "out_of_vocabulary")
                try:
                    entity.label = FALLBACK_ENTITY_LABEL
                except Exception:
                    pass
        return entities

    def _pick_best_member(self, members: list[dict[str, Any]]) -> Any | None:
        """Select the best underlying entity from a duplicate group, preferring in-schema labels."""
        concepts = self.ontology.schema.concepts
        ranked = sorted(
            (m for m in members if isinstance(m, dict) and m.get("_src") is not None),
            key=lambda m: (
                1 if str(m.get("label") or "") in concepts else 0,
                float(m.get("confidence", 0.0) or 0.0),
            ),
            reverse=True,
        )
        return ranked[0]["_src"] if ranked else None

    def _deduplicate(self, entities: list[Any], warnings: list[str]) -> list[Any]:
        if len(entities) < 2:
            return entities

        # 1. Exact case-insensitive / whitespace-normalized deduplication first
        exact_groups: dict[str, list[Any]] = {}
        for e in entities:
            txt = " ".join(str(getattr(e, "text", "") or "").split())
            if not txt:
                continue
            exact_groups.setdefault(txt.casefold(), []).append(e)

        concepts = self.ontology.schema.concepts
        pre_dedup: list[Any] = []
        for group in exact_groups.values():
            best = max(
                group,
                key=lambda e: (
                    1 if str(getattr(e, "label", "") or "") in concepts else 0,
                    float(getattr(e, "confidence", 0.0) or 0.0),
                ),
            )
            pre_dedup.append(best)

        if len(pre_dedup) < 2:
            return pre_dedup

        # 2. Fuzzy duplicate detection via Semantica DuplicateDetector + EntityMerger
        rows = [
            {
                "id": f"e{idx}",
                "name": getattr(e, "text", ""),
                "text": getattr(e, "text", ""),
                "type": getattr(e, "label", ""),
                "label": getattr(e, "label", ""),
                "confidence": float(getattr(e, "confidence", 0.0) or 0.0),
                "metadata": getattr(e, "metadata", None) or {},
                "_src": e,
            }
            for idx, e in enumerate(pre_dedup)
            if getattr(e, "text", "")
        ]
        try:
            groups = self.duplicate_detector.detect_duplicate_groups(rows) or []
            consumed: set[str] = set()
            kept: list[Any] = []
            for group in groups:
                members = list(getattr(group, "entities", None) or [])
                if len(members) < 2:
                    continue
                op = self.entity_merger.merge_entity_group(
                    members, strategy="keep_highest_confidence"
                )
                merged = getattr(op, "merged_entity", None) or members[0]
                src = merged.get("_src") if isinstance(merged, dict) else None
                if src is None or str(getattr(src, "label", "") or "") not in concepts:
                    src = self._pick_best_member(members) or src
                if src is not None:
                    kept.append(src)
                    for m in members:
                        if isinstance(m, dict) and m.get("id"):
                            consumed.add(m["id"])
            for row in rows:
                if row["id"] not in consumed:
                    kept.append(row["_src"])
            return kept
        except Exception as exc:
            warnings.append(f"deduplication skipped: {exc}")
            return pre_dedup

    def _normalize_and_deduplicate_relations(
        self,
        relations: list[Any],
        applied_entity_aliases: dict[str, str] | None = None,
        applied_predicate_aliases: dict[str, str] | None = None,
    ) -> list[Any]:
        """Normalize relation predicates strictly via domain.ttl aliases, fallback unknowns, and remove duplicates."""
        concepts = self.ontology.schema.concepts

        deduped: dict[tuple[str, str, str], Any] = {}
        for rel in relations:
            subj = getattr(rel, "subject", None)
            obj = getattr(rel, "object", None)
            if not subj or not obj:
                continue

            # Ensure endpoint labels are normalized (or fallback to Other)
            for ep in (subj, obj):
                lbl = getattr(ep, "label", None)
                if isinstance(lbl, str) and lbl:
                    norm_lbl = self.ontology.normalize_entity_label(lbl)
                    if norm_lbl in concepts:
                        if norm_lbl != lbl:
                            if applied_entity_aliases is not None:
                                applied_entity_aliases[lbl] = norm_lbl
                            try:
                                ep.label = norm_lbl
                            except Exception:
                                pass
                    else:
                        _set_metadata_field(ep, "original_label", lbl)
                        _set_metadata_field(ep, "fallback_reason", "out_of_vocabulary")
                        try:
                            ep.label = FALLBACK_ENTITY_LABEL
                        except Exception:
                            pass

            pred = str(getattr(rel, "predicate", "") or "").strip()
            canonical = self.ontology.normalize_predicate(pred)

            if canonical in self.ontology.schema.predicates:
                pred_spec = self.ontology.schema.predicates[canonical]
                subj_label = str(getattr(subj, "label", "") or "")
                obj_label = str(getattr(obj, "label", "") or "")
                domain_ok = not pred_spec.domain or subj_label in pred_spec.domain
                range_ok = not pred_spec.range or obj_label in pred_spec.range
                if domain_ok and range_ok:
                    if canonical != pred:
                        if applied_predicate_aliases is not None:
                            applied_predicate_aliases[pred] = canonical
                        _set_metadata_field(rel, "original_predicate", pred)
                        _set_metadata_field(rel, "mapped_from_alias", True)
                        try:
                            rel.predicate = canonical
                        except Exception:
                            pass
                else:
                    _set_metadata_field(rel, "original_predicate", canonical)
                    _set_metadata_field(rel, "fallback_reason", "domain_range_violation")
                    try:
                        rel.predicate = FALLBACK_RELATION_PREDICATE
                    except Exception:
                        pass
            else:
                _set_metadata_field(rel, "original_predicate", pred)
                _set_metadata_field(rel, "fallback_reason", "out_of_vocabulary")
                try:
                    rel.predicate = FALLBACK_RELATION_PREDICATE
                except Exception:
                    pass

            dedup_key = (
                str(getattr(subj, "text", subj) or "").strip().casefold(),
                str(getattr(rel, "predicate", "") or ""),
                str(getattr(obj, "text", obj) or "").strip().casefold(),
            )
            existing = deduped.get(dedup_key)
            if existing is None or float(getattr(rel, "confidence", 0.0) or 0.0) > float(
                getattr(existing, "confidence", 0.0) or 0.0
            ):
                deduped[dedup_key] = rel

        return list(deduped.values())

    def _apply_coreference(self, entities: list[Any], coref_chains: Any) -> list[Any]:
        """Resolve pronoun and same-type coreferent entity mentions to their canonical representative."""
        if not coref_chains or not isinstance(coref_chains, list):
            return entities

        mention_to_rep: dict[tuple[str, str], str] = {}
        pronoun_to_rep: dict[str, str] = {}

        for chain in coref_chains:
            rep = getattr(chain, "representative", None)
            rep_text = str(getattr(rep, "text", "") or "").strip()
            chain_type = str(getattr(chain, "entity_type", "") or "").strip()
            if not rep_text:
                continue
            for m in getattr(chain, "mentions", None) or []:
                m_text = str(getattr(m, "text", "") or "").strip()
                if not m_text or m_text.casefold() == rep_text.casefold():
                    continue
                m_type = str(getattr(m, "mention_type", "") or "")
                m_meta = getattr(m, "metadata", None) or {}
                m_label = str(m_meta.get("entity_label") or "")
                if m_type == "pronoun":
                    target = str(getattr(m, "entity_id", "") or rep_text).strip()
                    if target:
                        pronoun_to_rep[m_text.casefold()] = target
                elif m_label and chain_type and m_label == chain_type:
                    mention_to_rep[(m_text.casefold(), m_label)] = rep_text

        for entity in entities:
            text = str(getattr(entity, "text", "") or "").strip()
            label = str(getattr(entity, "label", "") or "").strip()
            if not text:
                continue
            resolved = mention_to_rep.get((text.casefold(), label)) or pronoun_to_rep.get(text.casefold())
            if resolved and resolved != text:
                _set_metadata_field(entity, "coref_original_text", text)
                try:
                    entity.text = resolved
                except Exception:
                    pass
        return entities

    def _normalize_triplets(
        self,
        triplets: list[Any],
        applied_predicate_aliases: dict[str, str] | None = None,
    ) -> list[Any]:
        """Normalize triplet predicates via domain.ttl aliases and fall back unknowns to otherRelation."""
        for triplet in triplets:
            pred = str(getattr(triplet, "predicate", "") or "").strip()
            if not pred:
                continue
            canonical = self.ontology.normalize_predicate(pred)
            if canonical in self.ontology.schema.predicates:
                if canonical != pred:
                    if applied_predicate_aliases is not None:
                        applied_predicate_aliases[pred] = canonical
                    _set_metadata_field(triplet, "original_predicate", pred)
                    _set_metadata_field(triplet, "mapped_from_alias", True)
                    try:
                        triplet.predicate = canonical
                    except Exception:
                        pass
            else:
                _set_metadata_field(triplet, "original_predicate", pred)
                _set_metadata_field(triplet, "fallback_reason", "out_of_vocabulary")
                try:
                    triplet.predicate = FALLBACK_RELATION_PREDICATE
                except Exception:
                    pass
        return triplets

    def extract(self, text: str, *, step_dir: Path | None = None) -> RawExtractionResult:
        result = RawExtractionResult()
        chunks = chunk_document(
            text,
            chunk_size=self.settings.extraction_chunk_chars,
            chunk_overlap=self.settings.extraction_chunk_overlap,
        )
        _write_step(
            step_dir,
            "01_chunks.json",
            {"chunk_count": len(chunks), "chunks": chunks},
        )
        if not chunks:
            return result

        common_opts = {
            "provider": self.provider,
            "llm_model": self.model,
            "model": self.model,
            "temperature": self.settings.bedrock_temperature,
            "max_tokens": self.settings.bedrock_max_tokens,
        }
        entity_opts = {**common_opts, "system_prompt": self._build_entity_system_prompt()}
        relation_opts = {**common_opts, "system_prompt": self._build_relation_system_prompt()}

        applied_entity_aliases: dict[str, str] = {}
        applied_predicate_aliases: dict[str, str] = {}

        # 1. Entities per chunk
        for chunk in chunks:
            try:
                found = self.ner.extract_entities(chunk, **entity_opts) or []
                result.entities.extend(found)
            except Exception as exc:
                result.warnings.append(f"extract_entities failed on chunk: {exc}")
        result.entities = self._normalize_entities(
            result.entities, applied_aliases=applied_entity_aliases
        )
        _write_step(
            step_dir,
            "02_ner_entities.json",
            {
                "entity_count": len(result.entities),
                "entities": [_dump_entity(e) for e in result.entities],
                "warnings": list(result.warnings),
            },
        )

        # 2. Coreference resolution (apply chains to entities before deduplication)
        coref_result: Any = None
        if result.entities:
            try:
                coref_result = self.coref_resolver.resolve_coreferences(
                    text, entities=result.entities, **common_opts
                )
                result.entities = self._apply_coreference(result.entities, coref_result)
            except Exception as exc:
                result.warnings.append(f"coreference skipped: {exc}")
        _write_step(
            step_dir,
            "03_coreference.json",
            {
                "entity_count": len(result.entities),
                "entities": [_dump_entity(e) for e in result.entities],
                "coreference_result": coref_result,
                "warnings": list(result.warnings),
            },
        )

        # 3. Deduplication
        result.entities = self._deduplicate(result.entities, result.warnings)
        _write_step(
            step_dir,
            "04_deduplicated_entities.json",
            {
                "entity_count": len(result.entities),
                "entities": [_dump_entity(e) for e in result.entities],
                "warnings": list(result.warnings),
            },
        )

        # 4. Relations & triplets per chunk (scoped to entities appearing in each chunk)
        for chunk in chunks:
            chunk_lower = chunk.casefold()
            chunk_entities = [
                e
                for e in result.entities
                if str(getattr(e, "text", "") or "").strip().casefold() in chunk_lower
            ]
            if not chunk_entities:
                chunk_entities = result.entities

            chunk_rels: list[Any] = []
            try:
                chunk_rels = (
                    self.relation_extractor.extract_relations(
                        chunk, entities=chunk_entities, **relation_opts
                    )
                    or []
                )
                result.relations.extend(chunk_rels)
            except Exception as exc:
                result.warnings.append(f"extract_relations failed on chunk: {exc}")

            try:
                trips = (
                    self.triplet_extractor.extract_triplets(
                        chunk,
                        entities=chunk_entities,
                        relations=chunk_rels,
                        **relation_opts,
                    )
                    or []
                )
                result.triplets.extend(trips)
            except Exception as exc:
                result.warnings.append(f"extract_triplets failed on chunk: {exc}")

        result.relations = self._normalize_and_deduplicate_relations(
            result.relations,
            applied_entity_aliases=applied_entity_aliases,
            applied_predicate_aliases=applied_predicate_aliases,
        )
        result.triplets = self._normalize_triplets(
            result.triplets,
            applied_predicate_aliases=applied_predicate_aliases,
        )

        _write_step(
            step_dir,
            "05_raw_relations_triplets.json",
            {
                "relation_count": len(result.relations),
                "triplet_count": len(result.triplets),
                "relations": [_dump_relation(r) for r in result.relations],
                "triplets": [_dump_triplet(t) for t in result.triplets],
                "warnings": list(result.warnings),
            },
        )

        other_entities = [
            _dump_entity(e)
            for e in result.entities
            if str(getattr(e, "label", "") or "") == FALLBACK_ENTITY_LABEL
        ]
        other_relations = [
            _dump_relation(r)
            for r in result.relations
            if str(getattr(r, "predicate", "") or "") == FALLBACK_RELATION_PREDICATE
        ]
        other_triplets = [
            _dump_triplet(t)
            for t in result.triplets
            if str(getattr(t, "predicate", "") or "") == FALLBACK_RELATION_PREDICATE
        ]
        _write_step(
            step_dir,
            "other_extracted.json",
            {
                "fallback_entity_label": FALLBACK_ENTITY_LABEL,
                "fallback_relation_predicate": FALLBACK_RELATION_PREDICATE,
                "other_entity_count": len(other_entities),
                "other_relation_count": len(other_relations),
                "other_triplet_count": len(other_triplets),
                "other_entities": other_entities,
                "other_relations": other_relations,
                "other_triplets": other_triplets,
            },
        )

        _write_step(
            step_dir,
            "aliases.json",
            {
                "ontology_class_alias_count": len(self.ontology.class_aliases),
                "ontology_predicate_alias_count": len(self.ontology.predicate_aliases),
                "applied_entity_alias_count": len(applied_entity_aliases),
                "applied_predicate_alias_count": len(applied_predicate_aliases),
                "applied_entity_aliases": applied_entity_aliases,
                "applied_predicate_aliases": applied_predicate_aliases,
                "ontology_class_aliases": dict(sorted(self.ontology.class_aliases.items())),
                "ontology_predicate_aliases": dict(sorted(self.ontology.predicate_aliases.items())),
            },
        )

        return result
