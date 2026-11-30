"""Validate and filter extractions using Semantica's ExtractionValidator and SchemaValidator."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from semantica.semantic_extract import (
    ExtractionSchema,
    ExtractionValidator,
    SchemaValidator,
)


@dataclass
class ValidatedExtraction:
    """Conforming entities/relations/triplets plus validation diagnostics and unmapped candidates."""

    entities: list[Any] = field(default_factory=list)
    relations: list[Any] = field(default_factory=list)
    triplets: list[Any] = field(default_factory=list)
    unmapped_entities: list[Any] = field(default_factory=list)
    unmapped_relations: list[Any] = field(default_factory=list)
    unmapped_triplets: list[Any] = field(default_factory=list)
    entity_validation: dict[str, Any] = field(default_factory=dict)
    relation_validation: dict[str, Any] = field(default_factory=dict)
    triplet_validation: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _entity_lookup_keys(entity: Any) -> list[str]:
    keys: list[str] = []
    text = str(getattr(entity, "text", "") or "").strip().casefold()
    if text:
        keys.append(text)
    for sf in (getattr(entity, "metadata", None) or {}).get("surface_forms") or []:
        sf_cf = str(sf or "").strip().casefold()
        if sf_cf and sf_cf not in keys:
            keys.append(sf_cf)
    return keys


def validate_against_schema(
    *,
    entities: list[Any],
    relations: list[Any],
    triplets: list[Any],
    schema: ExtractionSchema,
    datatype_properties: dict[str, Any] | None = None,
    min_confidence: float = 0.35,
) -> ValidatedExtraction:
    """Apply Semantica confidence filtering followed by ontology schema validation."""
    extraction_validator = ExtractionValidator()
    schema_validator = SchemaValidator(schema)

    # 1. Confidence & structural filtering
    conf_entities = extraction_validator.filter_by_confidence(
        entities, min_confidence=min_confidence
    )
    conf_relations = extraction_validator.filter_relations_by_confidence(
        relations, min_confidence=min_confidence
    )

    # 2. Ontology conformance reports (computed on unmasked extractions)
    ent_report = schema_validator.validate_entities(conf_entities)
    rel_report = schema_validator.validate_relations(conf_relations)

    # 3. Filter to schema-conforming subset & preserve rejected candidates for schema evolution
    valid_entities = schema_validator.filter_by_schema(conf_entities)
    valid_relations = schema_validator.filter_relations_by_schema(conf_relations)

    valid_ent_ids = {id(e) for e in valid_entities}
    valid_rel_ids = {id(r) for r in valid_relations}
    unmapped_entities = [e for e in conf_entities if id(e) not in valid_ent_ids]
    unmapped_relations = [r for r in conf_relations if id(r) not in valid_rel_ids]

    # 4. Validate & deduplicate triplets against schema (object properties + datatype properties)
    entity_key_to_label: dict[str, str] = {}
    for e in valid_entities:
        lbl = str(getattr(e, "label", "") or "")
        for key in _entity_lookup_keys(e):
            entity_key_to_label.setdefault(key, lbl)

    deduped_triplets: dict[tuple[str, str, str], Any] = {}
    unmapped_triplets: list[Any] = []
    total_conf_triplets = 0

    for t in triplets or []:
        conf = float(getattr(t, "confidence", 1.0) or 1.0)
        if conf < min_confidence:
            continue
        subj_key = str(getattr(t, "subject", "") or "").strip().casefold()
        pred_key = str(getattr(t, "predicate", "") or "").strip()
        obj_key = str(getattr(t, "object", "") or "").strip().casefold()
        if not subj_key or not pred_key or not obj_key:
            continue
        total_conf_triplets += 1

        if entity_key_to_label and subj_key not in entity_key_to_label:
            unmapped_triplets.append(t)
            continue

        subj_label = entity_key_to_label.get(subj_key, "")
        obj_is_entity = obj_key in entity_key_to_label
        obj_label = entity_key_to_label.get(obj_key, "")

        is_valid_triplet = True
        if obj_is_entity:
            pred_spec = schema.predicates.get(pred_key)
            if pred_spec is None:
                is_valid_triplet = False
            else:
                domain_ok = not pred_spec.domain or not subj_label or subj_label in pred_spec.domain
                range_ok = not pred_spec.range or not obj_label or obj_label in pred_spec.range
                is_valid_triplet = domain_ok and range_ok
        elif datatype_properties is not None:
            dt_spec = datatype_properties.get(pred_key)
            if dt_spec is None:
                is_valid_triplet = False
            else:
                dt_domain = getattr(dt_spec, "domain", frozenset())
                is_valid_triplet = not dt_domain or not subj_label or subj_label in dt_domain

        if not is_valid_triplet:
            unmapped_triplets.append(t)
            continue

        key = (subj_key, pred_key, obj_key)
        prev = deduped_triplets.get(key)
        if prev is None or conf > float(getattr(prev, "confidence", 0.0) or 0.0):
            deduped_triplets[key] = t
    valid_triplets = list(deduped_triplets.values())

    warnings: list[str] = []
    warnings.extend(getattr(ent_report, "errors", []) or [])
    warnings.extend(getattr(ent_report, "warnings", []) or [])
    warnings.extend(getattr(rel_report, "errors", []) or [])
    warnings.extend(getattr(rel_report, "warnings", []) or [])

    triplet_score = (
        len(valid_triplets) / total_conf_triplets if total_conf_triplets else 1.0
    )

    return ValidatedExtraction(
        entities=valid_entities,
        relations=valid_relations,
        triplets=valid_triplets,
        unmapped_entities=unmapped_entities,
        unmapped_relations=unmapped_relations,
        unmapped_triplets=unmapped_triplets,
        entity_validation={
            "valid": getattr(ent_report, "valid", True),
            "score": getattr(ent_report, "score", 1.0),
            "metrics": getattr(ent_report, "metrics", {}),
        },
        relation_validation={
            "valid": getattr(rel_report, "valid", True),
            "score": getattr(rel_report, "score", 1.0),
            "metrics": getattr(rel_report, "metrics", {}),
        },
        triplet_validation={
            "valid": len(unmapped_triplets) == 0,
            "score": round(triplet_score, 4),
            "metrics": {
                "total_triplets": total_conf_triplets,
                "conforming": len(valid_triplets),
                "rejected": len(unmapped_triplets),
            },
        },
        warnings=warnings,
    )
