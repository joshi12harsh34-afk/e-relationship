"""Ontology-guided entity, relation, and triplet extraction using Semantica."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from semantica.semantic_extract import (
    CoreferenceResolver,
    NamedEntityRecognizer,
    RelationExtractor,
    TripletExtractor,
)

from .chunker import chunk_document
from .config import Settings, get_settings
from .entity_resolution import (
    MultiStageEntityResolver,
    build_llm_adjudicator,
    have_conflicting_tags as _have_conflicting_tags,
    record_surface_form as _record_surface_form,
)
from .evidence import attach_endpoint_evidence_to_extractions
from .ontology_loader import LoadedOntology
from .provider import register_bedrock_provider


_EVIDENCE_META_KEYS = ("subject_evidence", "object_evidence", "evidence")
_SLIM_META_KEYS = (
    "provider",
    "model",
    "extraction_method",
    "original_predicate",
    "out_of_vocabulary",
    "mapped_from_alias",
)


def _slim_metadata(meta: Any) -> dict[str, Any]:
    """Keep extraction provenance only; drop duplicated evidence / context noise."""
    if not isinstance(meta, dict):
        return {}
    return {k: meta[k] for k in _SLIM_META_KEYS if k in meta and meta[k] is not None}


def _attach_evidence_once(out: dict[str, Any], meta: dict[str, Any], obj: Any = None) -> None:
    """Promote evidence to top-level once (prefer object attrs, then meta)."""
    for key in _EVIDENCE_META_KEYS:
        val = None
        if obj is not None:
            val = getattr(obj, key, None)
        if val is None and isinstance(meta, dict):
            val = meta.get(key)
        if val is not None:
            out[key] = val


def _dump_entity(entity: Any) -> dict[str, Any]:
    if isinstance(entity, dict):
        meta = dict(entity.get("metadata") or {})
        out = {
            "text": str(entity.get("text") or entity.get("name") or ""),
            "label": str(entity.get("label") or entity.get("type") or ""),
            "confidence": float(entity.get("confidence", 1.0) or 1.0),
            "metadata": _slim_metadata(meta),
        }
        if meta.get("evidence") is not None:
            out["evidence"] = meta["evidence"]
        elif entity.get("evidence") is not None:
            out["evidence"] = entity["evidence"]
        return out
    meta = dict(getattr(entity, "metadata", None) or {})
    out = {
        "text": str(getattr(entity, "text", "") or ""),
        "label": str(getattr(entity, "label", "") or ""),
        "confidence": float(getattr(entity, "confidence", 1.0) or 1.0),
        "metadata": _slim_metadata(meta),
    }
    if meta.get("evidence") is not None:
        out["evidence"] = meta["evidence"]
    return out


def _dump_relation(rel: Any) -> dict[str, Any]:
    if isinstance(rel, dict):
        meta = dict(rel.get("metadata") or {})
        out = {
            "subject": str(rel.get("subject") or ""),
            "predicate": str(rel.get("predicate") or ""),
            "object": str(rel.get("object") or ""),
            "confidence": float(rel.get("confidence", 1.0) or 1.0),
            "metadata": _slim_metadata(meta),
        }
        for key in _EVIDENCE_META_KEYS:
            val = rel.get(key, meta.get(key))
            if val is not None:
                out[key] = val
        return out
    subj = getattr(rel, "subject", None)
    obj = getattr(rel, "object", None)
    meta = dict(getattr(rel, "metadata", None) or {})
    out = {
        "subject": str(getattr(subj, "text", subj) or ""),
        "predicate": str(getattr(rel, "predicate", "") or ""),
        "object": str(getattr(obj, "text", obj) or ""),
        "confidence": float(getattr(rel, "confidence", 1.0) or 1.0),
        "metadata": _slim_metadata(meta),
    }
    _attach_evidence_once(out, meta, rel)
    return out


def _dump_triplet(triplet: Any) -> dict[str, Any]:
    if isinstance(triplet, dict):
        meta = dict(triplet.get("metadata") or {})
        out = {
            "subject": str(triplet.get("subject") or ""),
            "predicate": str(triplet.get("predicate") or ""),
            "object": str(triplet.get("object") or ""),
            "confidence": float(triplet.get("confidence", 1.0) or 1.0),
            "metadata": _slim_metadata(meta),
        }
        for key in _EVIDENCE_META_KEYS:
            val = triplet.get(key, meta.get(key))
            if val is not None:
                out[key] = val
        return out
    meta = dict(getattr(triplet, "metadata", None) or {})
    out = {
        "subject": str(getattr(triplet, "subject", "") or ""),
        "predicate": str(getattr(triplet, "predicate", "") or ""),
        "object": str(getattr(triplet, "object", "") or ""),
        "confidence": float(getattr(triplet, "confidence", 1.0) or 1.0),
        "metadata": _slim_metadata(meta),
    }
    _attach_evidence_once(out, meta, triplet)
    return out


def _dump_rejected(entry: Any) -> dict[str, Any]:
    """Compact rejected row for 06_validated (no Python repr / context dumps)."""
    if not isinstance(entry, dict):
        return {"kind": "unknown", "item": str(entry), "reason": ""}
    kind = str(entry.get("kind") or "")
    item = entry.get("item")
    reason = str(entry.get("reason") or "")
    if kind == "entity":
        dumped = _dump_entity(item)
        slim = {
            "text": dumped.get("text", ""),
            "label": dumped.get("label", ""),
            "confidence": dumped.get("confidence", 1.0),
        }
    elif kind == "relation":
        dumped = _dump_relation(item)
        slim = {
            "subject": dumped.get("subject", ""),
            "predicate": dumped.get("predicate", ""),
            "object": dumped.get("object", ""),
            "confidence": dumped.get("confidence", 1.0),
        }
    elif kind == "triplet":
        dumped = _dump_triplet(item)
        slim = {
            "subject": dumped.get("subject", ""),
            "predicate": dumped.get("predicate", ""),
            "object": dumped.get("object", ""),
            "confidence": dumped.get("confidence", 1.0),
        }
    elif isinstance(item, dict):
        slim = item
    else:
        slim = {"raw": str(item)[:500]}
    return {"kind": kind, "item": slim, "reason": reason}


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
    chunks: list[str] = field(default_factory=list)
    source_file: str = ""
    warnings: list[str] = field(default_factory=list)


FALLBACK_ENTITY_LABEL = "Other"
FALLBACK_RELATION_PREDICATE = "otherRelation"

# Matches compound multi-entity conjunctions (e.g. "OrgA and OrgB", "A & B")
_COMPOUND_CONJ_RE = re.compile(r"\s+(?:and|&|/)\s+", re.IGNORECASE)


def _is_compound_conjunction(text: str) -> bool:
    """Return True if text joins multiple entities with 'and', '&', or '/'."""
    return bool(_COMPOUND_CONJ_RE.search(text or ""))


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
        provider: str | None = None,
    ):
        self.ontology = ontology
        self.settings = settings or get_settings()
        self.provider = (provider or self.settings.llm_provider or "bedrock").strip().casefold()
        self.model = (
            self.settings.ollama_model
            if self.provider == "ollama"
            else self.settings.bedrock_model_id
        )

        if self.provider == "bedrock":
            register_bedrock_provider()
        elif self.provider == "ollama":
            import os

            os.environ.setdefault("OLLAMA_BASE_URL", self.settings.ollama_base_url)
            os.environ.setdefault("OLLAMA_HOST", self.settings.ollama_base_url)

        self.ner = NamedEntityRecognizer(
            methods=["llm"],
            entity_types=self.ontology.entity_types,
            confidence_threshold=self.settings.min_extraction_confidence,
            merge_overlapping=True,
            merge_strategy="union",
        )
        self.coref_resolver = CoreferenceResolver(method="llm", provider=self.provider)
        self.entity_resolver = MultiStageEntityResolver(
            ontology=self.ontology,
            llm_adjudicator=build_llm_adjudicator(
                self.provider,
                self.model,
                temperature=self.settings.bedrock_temperature,
            ),
        )
        self.relation_extractor = RelationExtractor(
            method="llm",
            relation_types=self.ontology.relation_types,
            confidence_threshold=self.settings.min_extraction_confidence,
        )
        self.triplet_extractor = TripletExtractor(method="llm", include_provenance=True)

    def _build_entity_system_prompt(self) -> str:
        lines = []
        for cls in self.ontology.entity_types:
            defn = self.ontology.class_definitions.get(cls, "")
            lines.append(f"- {cls}: {defn}" if defn else f"- {cls}")
        catalog = "\n".join(lines)
        return (
            "You are an ontology-guided entity extractor.\n"
            "Prefer entity types from this ontology catalog:\n"
            f"{catalog}\n\n"
            "Rules:\n"
            "1. Use the exact canonical class name from the list above whenever a class applies.\n"
            "2. Split comma-separated lists of distinct equipment/valve/document tags into separate entities.\n"
            "3. Skip boilerplate table-of-contents lines, bare revision/page numbers (e.g., '00', '01', '02'), "
            "and generic approval-code legend rows.\n"
            "4. Only if a genuinely domain-relevant entity does not match any ontology class, "
            "assign a concise PascalCase candidate type name rather than guessing an unrelated class."
        )

    def _build_relation_system_prompt(self) -> str:
        lines = []
        for pred in self.ontology.relation_types:
            doms, rngs = self.ontology.compact_signatures.get(pred, ([], []))
            dom_str = "|".join(doms) if doms else "Any"
            rng_str = "|".join(rngs) if rngs else "Any"
            defn = self.ontology.predicate_definitions.get(pred, "")
            sig = f"{pred} ({dom_str} -> {rng_str})"
            lines.append(f"- {sig}: {defn}" if defn else f"- {sig}")
        catalog = "\n".join(lines)
        return (
            "You are an ontology-guided relationship extractor.\n"
            "Prefer predicates from this ontology catalog and respect each predicate's (Domain -> Range) types:\n"
            f"{catalog}\n\n"
            "Rules:\n"
            "1. Use the exact canonical predicate name whose (Domain -> Range) matches the subject and object entity types.\n"
            "2. Only link entities that actually appear in the text; do not invent full-sentence objects.\n"
            "3. If a clear factual relation is not covered by any predicate above, "
            "use a concise camelCase candidate predicate rather than misapplying an incompatible predicate."
        )

    def _build_triplet_system_prompt(self) -> str:
        lines = []
        for pred in self.ontology.all_predicate_types:
            doms, rngs = self.ontology.compact_signatures.get(pred, ([], []))
            dom_str = "|".join(doms) if doms else "Any"
            is_dt = pred in self.ontology.datatype_properties
            rng_str = f"literal:{'|'.join(rngs)}" if is_dt and rngs else ("|".join(rngs) if rngs else "Any")
            defn = self.ontology.predicate_definitions.get(pred, "")
            sig = f"{pred} ({dom_str} -> {rng_str})"
            lines.append(f"- {sig}: {defn}" if defn else f"- {sig}")
        catalog = "\n".join(lines)
        return (
            "You are an ontology-guided triplet extractor for both entity-entity relations and scalar attributes.\n"
            "Use predicates from this catalog (object properties link two entities; literal properties attach concise scalar values):\n"
            f"{catalog}\n\n"
            "Rules:\n"
            "1. Use datatype predicates (literal:...) for concise scalar values like tags, revisions, pressures, temperatures, capacities, and codes.\n"
            "2. Do not copy long prose sentences as literal objects.\n"
            "3. Use the exact canonical predicate names listed above whenever they apply."
        )

    def _normalize_entities(
        self,
        entities: list[Any],
        applied_aliases: dict[str, str] | None = None,
    ) -> list[Any]:
        """Map extracted entity label aliases to canonical ontology concepts without masking OOV labels."""
        concepts = self.ontology.schema.concepts
        for entity in entities:
            _record_surface_form(entity, getattr(entity, "text", ""))
            raw_label = getattr(entity, "label", None)
            if not isinstance(raw_label, str) or not raw_label.strip():
                _set_metadata_field(entity, "original_label", raw_label or "")
                _set_metadata_field(entity, "out_of_vocabulary", True)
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
                _set_metadata_field(entity, "out_of_vocabulary", True)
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
            for member in group:
                _record_surface_form(best, getattr(member, "text", ""))
                for sf in (getattr(member, "metadata", None) or {}).get("surface_forms") or []:
                    _record_surface_form(best, sf)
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
                # Guard: never fuzzy-merge entities with conflicting structured tags (e.g. 22-PK-3801 vs 22-PK-3804)
                member_texts = [str(m.get("text") or "") for m in members if isinstance(m, dict)]
                if any(
                    _have_conflicting_tags(member_texts[i], member_texts[j])
                    for i in range(len(member_texts))
                    for j in range(i + 1, len(member_texts))
                ):
                    continue
                op = self.entity_merger.merge_entity_group(
                    members, strategy="keep_highest_confidence"
                )
                merged = getattr(op, "merged_entity", None) or members[0]
                src = merged.get("_src") if isinstance(merged, dict) else None
                if src is None or str(getattr(src, "label", "") or "") not in concepts:
                    src = self._pick_best_member(members) or src
                if src is not None:
                    for m in members:
                        if isinstance(m, dict):
                            _record_surface_form(src, m.get("text", ""))
                            for sf in (m.get("metadata") or {}).get("surface_forms") or []:
                                _record_surface_form(src, sf)
                            if m.get("id"):
                                consumed.add(m["id"])
                    kept.append(src)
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
        """Normalize relation endpoint/predicate aliases via domain.ttl and deduplicate without masking violations."""
        concepts = self.ontology.schema.concepts

        deduped: dict[tuple[str, str, str], Any] = {}
        for rel in relations:
            subj = getattr(rel, "subject", None)
            obj = getattr(rel, "object", None)
            if not subj or not obj:
                continue

            for ep in (subj, obj):
                lbl = getattr(ep, "label", None)
                if isinstance(lbl, str) and lbl:
                    norm_lbl = self.ontology.normalize_entity_label(lbl)
                    if norm_lbl in concepts and norm_lbl != lbl:
                        if applied_entity_aliases is not None:
                            applied_entity_aliases[lbl] = norm_lbl
                        _set_metadata_field(ep, "original_label", lbl)
                        _set_metadata_field(ep, "mapped_from_alias", True)
                        try:
                            ep.label = norm_lbl
                        except Exception:
                            pass

            pred = str(getattr(rel, "predicate", "") or "").strip()
            canonical = self.ontology.normalize_predicate(pred)

            if canonical in self.ontology.schema.predicates:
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
                _set_metadata_field(rel, "original_predicate", pred)
                _set_metadata_field(rel, "out_of_vocabulary", True)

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
        """Resolve pronouns and safe same-type coreferent mentions while protecting distinct tags & specific titles."""
        if not coref_chains or not isinstance(coref_chains, list):
            return entities

        mention_to_rep: dict[tuple[str, str], str] = {}
        pronoun_to_rep: dict[str, str] = {}

        for chain in coref_chains:
            mentions = list(getattr(chain, "mentions", None) or [])
            if len(mentions) < 2:
                continue

            chain_type = str(getattr(chain, "entity_type", "") or "").strip()
            non_pronoun_texts = [
                str(getattr(m, "text", "") or "").strip()
                for m in mentions
                if str(getattr(m, "mention_type", "") or "") != "pronoun"
                and str(getattr(m, "text", "") or "").strip()
            ]
            # Prefer the most informative (longest) valid non-pronoun mention as canonical representative
            rep = getattr(chain, "representative", None)
            rep_text = str(getattr(rep, "text", "") or "").strip()
            if non_pronoun_texts:
                same_type_texts = [
                    str(getattr(m, "text", "") or "").strip()
                    for m in mentions
                    if str(getattr(m, "mention_type", "") or "") != "pronoun"
                    and str((getattr(m, "metadata", None) or {}).get("entity_label") or "") == chain_type
                    and str(getattr(m, "text", "") or "").strip()
                ]
                candidates = same_type_texts or non_pronoun_texts
                non_compound = [c for c in candidates if not _is_compound_conjunction(c)]
                rep_text = max(non_compound or candidates, key=len)

            # Reject short or purely numeric representatives (e.g. "00", "01", "02")
            if len(rep_text) < 3 or rep_text.isdigit():
                continue

            for m in mentions:
                m_text = str(getattr(m, "text", "") or "").strip()
                if not m_text or m_text.casefold() == rep_text.casefold():
                    continue
                m_type = str(getattr(m, "mention_type", "") or "")
                m_meta = getattr(m, "metadata", None) or {}
                m_label = str(m_meta.get("entity_label") or "")

                if m_type == "pronoun":
                    target = str(getattr(m, "entity_id", "") or rep_text).strip()
                    if len(target) >= 3 and not target.isdigit():
                        pronoun_to_rep[m_text.casefold()] = target
                elif m_label and chain_type and m_label == chain_type:
                    # Never merge mentions that carry conflicting structured tags (e.g. 22-PK-3901 vs 22-PK-3801)
                    if _have_conflicting_tags(m_text, rep_text):
                        continue
                    # Never replace a single entity with a compound "X and Y" phrase
                    if _is_compound_conjunction(rep_text) and not _is_compound_conjunction(m_text):
                        continue
                    # Never replace a longer specific phrase with a shorter generic word
                    if len(rep_text) < len(m_text) and len(rep_text.split()) == 1:
                        continue
                    # Require meaningful lexical overlap (e.g. acronym/substring of representative, not bare digits)
                    m_cf = m_text.casefold()
                    rep_cf = rep_text.casefold()
                    if len(m_text) < 3 or m_text.isdigit():
                        continue
                    if m_cf in rep_cf or rep_cf in m_cf:
                        mention_to_rep[(m_cf, m_label)] = rep_text

        for entity in entities:
            text = str(getattr(entity, "text", "") or "").strip()
            label = str(getattr(entity, "label", "") or "").strip()
            if not text:
                continue
            resolved = mention_to_rep.get((text.casefold(), label)) or pronoun_to_rep.get(text.casefold())
            if resolved and resolved != text and not _have_conflicting_tags(text, resolved):
                _record_surface_form(entity, text)
                _record_surface_form(entity, resolved)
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
        """Normalize triplet predicates via domain.ttl aliases (object + datatype) without masking OOV predicates."""
        known_preds = set(self.ontology.schema.predicates) | set(self.ontology.datatype_properties)
        for triplet in triplets:
            pred = str(getattr(triplet, "predicate", "") or "").strip()
            if not pred:
                continue
            canonical = self.ontology.normalize_predicate(pred)
            if canonical in known_preds:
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
                _set_metadata_field(triplet, "out_of_vocabulary", True)
        return triplets

    def extract(
        self,
        text: str,
        *,
        step_dir: Path | None = None,
        source_file: str = "",
    ) -> RawExtractionResult:
        result = RawExtractionResult(source_file=source_file)
        chunks = chunk_document(
            text,
            chunk_size=self.settings.extraction_chunk_chars,
            chunk_overlap=self.settings.extraction_chunk_overlap,
        )
        result.chunks = list(chunks)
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
        triplet_opts = {**common_opts, "system_prompt": self._build_triplet_system_prompt()}

        applied_entity_aliases: dict[str, str] = {}
        applied_predicate_aliases: dict[str, str] = {}

        # 1. Entities per chunk (track chunk-scoped lists so coreference uses matching offsets)
        chunk_entity_lists: list[list[Any]] = []
        for chunk in chunks:
            found: list[Any] = []
            try:
                found = self.ner.extract_entities(chunk, **entity_opts) or []
            except Exception as exc:
                result.warnings.append(f"extract_entities failed on chunk: {exc}")
            found = self._normalize_entities(found, applied_aliases=applied_entity_aliases)
            chunk_entity_lists.append(found)
            result.entities.extend(found)

        _write_step(
            step_dir,
            "02_ner_entities.json",
            {
                "entity_count": len(result.entities),
                "entities": [_dump_entity(e) for e in result.entities],
                "warnings": list(result.warnings),
            },
        )

        # 2. Coreference resolution per cleaned chunk (matching chunk-relative character offsets)
        all_coref_chains: list[Any] = []
        for chunk, chunk_ents in zip(chunks, chunk_entity_lists):
            if not chunk_ents:
                continue
            try:
                chains = self.coref_resolver.resolve_coreferences(
                    chunk, entities=chunk_ents, **common_opts
                )
                if chains:
                    all_coref_chains.extend(chains)
                    self._apply_coreference(chunk_ents, chains)
            except Exception as exc:
                result.warnings.append(f"coreference skipped on chunk: {exc}")
        _write_step(
            step_dir,
            "03_coreference.json",
            {
                "entity_count": len(result.entities),
                "entities": [_dump_entity(e) for e in result.entities],
                "coreference_result": all_coref_chains,
                "warnings": list(result.warnings),
            },
        )

        # 3. Multi-stage Entity Resolution (split compound lists, block, veto, adjudicate, reconcile types & merge)
        result.entities, resolution_report = self.entity_resolver.resolve(
            result.entities, chunks=chunks
        )
        result.warnings.extend(resolution_report.warnings)
        _write_step(
            step_dir,
            "04_deduplicated_entities.json",
            {
                "entity_count": len(result.entities),
                "entities": [_dump_entity(e) for e in result.entities],
                "resolution_report": resolution_report.to_dict(),
                "warnings": list(result.warnings),
            },
        )

        # 4. Relations & triplets per chunk (scoped to entities whose text or surface forms appear in chunk)
        def _entity_in_chunk(ent: Any, chunk_cf: str) -> bool:
            txt = str(getattr(ent, "text", "") or "").strip().casefold()
            if txt and txt in chunk_cf:
                return True
            for sf in (getattr(ent, "metadata", None) or {}).get("surface_forms") or []:
                sf_cf = str(sf or "").strip().casefold()
                if sf_cf and sf_cf in chunk_cf:
                    return True
            return False

        for chunk in chunks:
            chunk_lower = chunk.casefold()
            chunk_entities = [e for e in result.entities if _entity_in_chunk(e, chunk_lower)]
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
                        **triplet_opts,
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
        attach_endpoint_evidence_to_extractions(
            entities=result.entities,
            relations=result.relations,
            triplets=result.triplets,
            source_file=source_file,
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

        concepts = self.ontology.schema.concepts
        known_obj_preds = self.ontology.schema.predicates
        known_all_preds = set(known_obj_preds) | set(self.ontology.datatype_properties)

        other_entities = [
            _dump_entity(e)
            for e in result.entities
            if str(getattr(e, "label", "") or "") not in concepts
            or str(getattr(e, "label", "") or "") == FALLBACK_ENTITY_LABEL
        ]
        other_relations = [
            _dump_relation(r)
            for r in result.relations
            if str(getattr(r, "predicate", "") or "") not in known_obj_preds
            or str(getattr(r, "predicate", "") or "") == FALLBACK_RELATION_PREDICATE
        ]
        other_triplets = [
            _dump_triplet(t)
            for t in result.triplets
            if str(getattr(t, "predicate", "") or "") not in known_all_preds
            or str(getattr(t, "predicate", "") or "") == FALLBACK_RELATION_PREDICATE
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
