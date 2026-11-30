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
    """Conforming entities/relations/triplets plus validation diagnostics."""

    entities: list[Any] = field(default_factory=list)
    relations: list[Any] = field(default_factory=list)
    triplets: list[Any] = field(default_factory=list)
    entity_validation: dict[str, Any] = field(default_factory=dict)
    relation_validation: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def validate_against_schema(
    *,
    entities: list[Any],
    relations: list[Any],
    triplets: list[Any],
    schema: ExtractionSchema,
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

    # 2. Ontology conformance reports
    ent_report = schema_validator.validate_entities(conf_entities)
    rel_report = schema_validator.validate_relations(conf_relations)

    # 3. Filter to schema-conforming subset
    valid_entities = schema_validator.filter_by_schema(conf_entities)
    valid_relations = schema_validator.filter_relations_by_schema(conf_relations)

    # 4. Filter & deduplicate triplets: enforce confidence and require a linked subject entity
    valid_entity_texts = {
        str(getattr(e, "text", "") or "").strip().casefold()
        for e in valid_entities
        if str(getattr(e, "text", "") or "").strip()
    }
    deduped_triplets: dict[tuple[str, str, str], Any] = {}
    for t in triplets or []:
        conf = float(getattr(t, "confidence", 1.0) or 1.0)
        if conf < min_confidence:
            continue
        subj_key = str(getattr(t, "subject", "") or "").strip().casefold()
        pred_key = str(getattr(t, "predicate", "") or "").strip()
        obj_key = str(getattr(t, "object", "") or "").strip().casefold()
        if not subj_key or not pred_key or not obj_key:
            continue
        if valid_entity_texts and subj_key not in valid_entity_texts:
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

    return ValidatedExtraction(
        entities=valid_entities,
        relations=valid_relations,
        triplets=valid_triplets,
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
        warnings=warnings,
    )
