"""Knowledge graph assembly and validation using Semantica's kg and ontology modules."""
from __future__ import annotations

from typing import Any

from semantica.kg import GraphBuilder, GraphValidator

from .evidence import (
    build_evidence_index,
    enrich_edge_endpoint_evidence,
    ensure_entity_evidence,
)
from .ontology_lifecycle import run_quality_gate, validate_graph_shacl
from .ontology_loader import LoadedOntology


def _serialize_entity(entity: Any, idx: int) -> dict[str, Any]:
    if isinstance(entity, dict):
        return {
            "id": str(entity.get("id") or f"e{idx}"),
            "text": str(entity.get("text") or entity.get("name") or ""),
            "label": str(entity.get("label") or entity.get("type") or "Entity"),
            "confidence": float(entity.get("confidence", 1.0) or 1.0),
            "metadata": dict(entity.get("metadata") or {}),
        }
    return {
        "id": f"e{idx}",
        "text": str(getattr(entity, "text", "") or ""),
        "label": str(getattr(entity, "label", "") or "Entity"),
        "confidence": float(getattr(entity, "confidence", 1.0) or 1.0),
        "metadata": dict(getattr(entity, "metadata", None) or {}),
    }


def _serialize_relation(rel: Any, text_to_id: dict[str, str]) -> dict[str, Any]:
    subj = getattr(rel, "subject", None)
    obj = getattr(rel, "object", None)
    subj_text = str(getattr(subj, "text", subj) or "")
    obj_text = str(getattr(obj, "text", obj) or "")
    pred = str(getattr(rel, "predicate", "") or "")
    return {
        "subject_id": text_to_id.get(subj_text.casefold(), ""),
        "subject": subj_text,
        "predicate": pred,
        "object_id": text_to_id.get(obj_text.casefold(), ""),
        "object": obj_text,
        "confidence": float(getattr(rel, "confidence", 1.0) or 1.0),
        "metadata": dict(getattr(rel, "metadata", None) or {}),
    }


def _serialize_triplet(triplet: Any, text_to_id: dict[str, str]) -> dict[str, Any]:
    subj_text = str(getattr(triplet, "subject", "") or "")
    pred = str(getattr(triplet, "predicate", "") or "")
    obj_text = str(getattr(triplet, "object", "") or "")
    return {
        "subject_id": text_to_id.get(subj_text.casefold(), ""),
        "subject": subj_text,
        "predicate": pred,
        "object_id": text_to_id.get(obj_text.casefold(), ""),
        "object_literal": None if obj_text.casefold() in text_to_id else obj_text,
        "object": obj_text,
        "confidence": float(getattr(triplet, "confidence", 1.0) or 1.0),
        "metadata": dict(getattr(triplet, "metadata", None) or {}),
    }


def _build_text_to_id(nodes: list[dict[str, Any]]) -> dict[str, str]:
    """Map canonical node texts and recorded surface forms (casefolded) to node IDs."""
    text_to_id: dict[str, str] = {}
    for n in nodes:
        nid = n["id"]
        txt = str(n.get("text") or "").strip().casefold()
        if txt:
            text_to_id.setdefault(txt, nid)
        for sf in (n.get("metadata") or {}).get("surface_forms") or []:
            sf_cf = str(sf or "").strip().casefold()
            if sf_cf:
                text_to_id.setdefault(sf_cf, nid)
    return text_to_id


def _format_graph_validation(validation: Any) -> dict[str, Any]:
    """Extract Semantica GraphValidator ValidationResult fields cleanly across versions."""
    if hasattr(validation, "to_dict"):
        raw = validation.to_dict()
        issues = raw.get("issues") or []
        errors = [i for i in issues if str(i.get("severity", "")).lower() == "error"]
        warnings = [i for i in issues if str(i.get("severity", "")).lower() == "warning"]
        return {
            "valid": bool(raw.get("is_valid", True)),
            "errors": errors,
            "warnings": warnings,
            "issue_count": len(issues),
            "stats": raw.get("stats") or {},
        }
    return {
        "valid": bool(getattr(validation, "is_valid", getattr(validation, "valid", True))),
        "errors": list(getattr(validation, "errors", []) or []),
        "warnings": list(getattr(validation, "warnings", []) or []),
    }


def build_knowledge_graph(
    *,
    source_file: str,
    entities: list[Any],
    relations: list[Any],
    triplets: list[Any],
    ontology: LoadedOntology | None = None,
) -> dict[str, Any]:
    """Build and validate a knowledge graph via GraphBuilder, GraphValidator, and OntologyQualityGate."""
    # Guarantee per-entity evidence before node serialization.
    ensure_entity_evidence(entities, source_file=source_file)
    nodes = [_serialize_entity(e, i) for i, e in enumerate(entities)]
    ensure_entity_evidence(nodes, source_file=source_file)
    text_to_id = _build_text_to_id(nodes)
    evidence_index = build_evidence_index(nodes)

    rel_edges = [
        enrich_edge_endpoint_evidence(
            _serialize_relation(r, text_to_id),
            evidence_index,
            source_file=source_file,
        )
        for r in relations
    ]
    trip_edges = [
        enrich_edge_endpoint_evidence(
            _serialize_triplet(t, text_to_id),
            evidence_index,
            source_file=source_file,
        )
        for t in triplets
    ]

    # Deduplicate combined edges, drop self-loops, and quarantine dangling endpoints
    deduped_edges: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    dropped_edges: list[dict[str, Any]] = []

    for edge in rel_edges + trip_edges:
        sid = str(edge.get("subject_id") or "")
        oid = str(edge.get("object_id") or "")
        lit = edge.get("object_literal")
        pred = str(edge.get("predicate") or "").strip()

        if not sid or not pred:
            dropped_edges.append({**edge, "drop_reason": "missing_subject_or_predicate"})
            continue
        if not oid and lit is None:
            dropped_edges.append({**edge, "drop_reason": "dangling_object"})
            continue
        if oid and sid == oid:
            dropped_edges.append({**edge, "drop_reason": "self_loop"})
            continue

        key = (sid, pred, oid, "" if oid else str(lit or "").strip().casefold())
        prev = deduped_edges.get(key)
        if prev is None or float(edge.get("confidence", 0.0) or 0.0) > float(
            prev.get("confidence", 0.0) or 0.0
        ):
            deduped_edges[key] = edge

    all_edges = list(deduped_edges.values())

    # Attach literal/datatype triplets as properties on their subject node (preserving multiple values)
    entity_props: dict[str, dict[str, Any]] = {n["id"]: dict(n["metadata"]) for n in nodes}
    for edge in all_edges:
        if edge["subject_id"] and not edge["object_id"] and edge.get("object_literal") is not None:
            props = entity_props.setdefault(edge["subject_id"], {})
            pred = edge["predicate"]
            val = edge["object_literal"]
            if pred not in props:
                props[pred] = val
            elif isinstance(props[pred], list):
                if val not in props[pred]:
                    props[pred].append(val)
            elif props[pred] != val:
                props[pred] = [props[pred], val]

    builder = GraphBuilder(
        merge_entities=True,
        entity_resolution_strategy="exact",
        resolve_conflicts=True,
    )
    kg_input = {
        "entities": [
            {"id": n["id"], "name": n["text"], "type": n["label"], "properties": entity_props.get(n["id"], {})}
            for n in nodes
        ],
        "relationships": [
            {
                "source": e["subject_id"],
                "target": e["object_id"],
                "type": e["predicate"],
            }
            for e in all_edges
            if e.get("predicate") and e.get("subject_id") and e.get("object_id")
        ],
    }
    semantica_graph = builder.build([kg_input])

    validator = GraphValidator()
    validation = validator.validate(semantica_graph)

    result: dict[str, Any] = {
        "source_file": source_file,
        "node_count": len(nodes),
        "edge_count": len(all_edges),
        "dropped_edge_count": len(dropped_edges),
        "nodes": nodes,
        "edges": all_edges,
        "dropped_edges": dropped_edges,
        "graph_validation": _format_graph_validation(validation),
    }

    if ontology is not None:
        result["ontology_quality_gate"] = run_quality_gate(
            ontology, graph_data=semantica_graph
        )
        result["shacl_validation"] = validate_graph_shacl(
            ontology, nodes=nodes, edges=all_edges
        )

    return result
