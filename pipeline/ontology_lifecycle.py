"""Ontology lifecycle operations: quality gates, SHACL export & validation, CQs, docs, versioning/diffing, and bootstrapping."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef

from semantica.ontology import (
    CompetencyQuestionsManager,
    OntologyDocumentationManager,
    OntologyEngine,
    ingest_ontology,
)
from semantica.ontology.bootstrap_schema import bootstrap_schema

from .ontology_loader import LoadedOntology

DEFAULT_COMPETENCY_QUESTIONS: list[dict[str, Any]] = [
    {
        "question": "Which Equipment belongs to a System?",
        "category": "engineering",
        "priority": 1,
    },
    {
        "question": "Which Document specifies a System or Equipment?",
        "category": "engineering",
        "priority": 1,
    },
    {
        "question": "Which Organization is responsible for a Project or Facility?",
        "category": "procurement",
        "priority": 1,
    },
    {
        "question": "Which Person or Role is associated with an Organization or Document?",
        "category": "organizational",
        "priority": 2,
    },
]


def _ontology_base_namespace(ontology: LoadedOntology) -> str:
    uri = str(ontology.ontology_dict.get("uri") or "http://semantica.local/ontology/engineering#")
    if not uri.endswith(("#", "/")):
        uri += "#"
    return uri


def _safe_local_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_") or "entity"


def validate_graph_shacl(
    ontology: LoadedOntology,
    *,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    quality_tier: str | None = None,
) -> dict[str, Any]:
    """Validate a node/edge graph against SHACL shapes from domain.ttl (cached when tier matches)."""
    base_ns = Namespace(_ontology_base_namespace(ontology))
    data_graph = Graph()
    data_graph.bind("", base_ns)

    id_to_uri: dict[str, URIRef] = {}
    for node in nodes:
        node_id = str(node.get("id") or "")
        if not node_id:
            continue
        node_uri = base_ns[_safe_local_name(node_id)]
        id_to_uri[node_id] = node_uri

        label = str(node.get("label") or "").strip()
        if label:
            data_graph.add((node_uri, RDF.type, base_ns[_safe_local_name(label)]))
        text = str(node.get("text") or "").strip()
        if text:
            data_graph.add((node_uri, RDFS.label, Literal(text)))

    for edge in edges:
        subj_uri = id_to_uri.get(str(edge.get("subject_id") or ""))
        pred = str(edge.get("predicate") or "").strip()
        if not subj_uri or not pred:
            continue
        pred_uri = base_ns[_safe_local_name(pred)]
        obj_id = str(edge.get("object_id") or "")
        if obj_id and obj_id in id_to_uri:
            data_graph.add((subj_uri, pred_uri, id_to_uri[obj_id]))
        elif edge.get("object_literal") is not None:
            data_graph.add((subj_uri, pred_uri, Literal(str(edge["object_literal"]))))

    tier = (quality_tier or ontology.shacl_quality_tier or "standard").casefold()
    try:
        if ontology.shacl_ttl and tier == ontology.shacl_quality_tier:
            report = ontology.engine.validate_graph(
                data_graph, shacl=ontology.shacl_ttl, explain=True
            )
        else:
            report = ontology.engine.validate_graph(
                data_graph,
                ontology=ontology.ontology_dict,
                explain=True,
                quality_tier=tier,
            )
    except ImportError as exc:
        return {
            "conforms": True,
            "skipped": True,
            "reason": str(exc),
            "violation_count": 0,
            "violations": [],
            "quality_tier": tier,
        }

    violations = [
        {
            "focus_node": getattr(v, "focus_node", None),
            "path": getattr(v, "result_path", None) or getattr(v, "path", None),
            "message": getattr(v, "message", None),
            "severity": getattr(v, "severity", None),
            "explanation": getattr(v, "explanation", None),
        }
        for v in (getattr(report, "violations", None) or [])
    ]
    return {
        "conforms": bool(getattr(report, "conforms", True)),
        "skipped": False,
        "violation_count": len(violations),
        "violations": violations,
        "quality_tier": tier,
    }


def run_competency_checks(
    ontology: LoadedOntology,
    *,
    questions: list[dict[str, Any]] | None = None,
    questions_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate ontology coverage against domain competency questions."""
    if questions is not None:
        cq_items = questions
    elif questions_path is not None and Path(questions_path).is_file():
        cq_items = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    else:
        cq_items = DEFAULT_COMPETENCY_QUESTIONS

    manager = CompetencyQuestionsManager()
    for item in cq_items:
        if isinstance(item, str):
            manager.add_question(item)
        else:
            manager.add_question(
                question=str(item["question"]),
                category=str(item.get("category", "general")),
                priority=int(item.get("priority", 1)),
            )

    return manager.generate_report(ontology.ontology_dict)


def export_ontology_docs(
    ontology: LoadedOntology,
    dest_path: Path,
    *,
    name: str | None = None,
    description: str | None = None,
    purpose: str = "Domain ontology for engineering and procurement entity-relationship extraction.",
    scope: str = "Engineering systems, equipment, facilities, documents, organizations, roles, and projects.",
) -> Path:
    """Generate and export Markdown documentation for the loaded ontology."""
    ont_name = name or str(ontology.ontology_dict.get("name") or "DomainOntology")
    ont_desc = description or str(
        ontology.ontology_dict.get("description")
        or "Engineering & Procurement Domain Ontology"
    )
    manager = OntologyDocumentationManager()
    manager.create_documentation(
        name=ont_name,
        description=ont_desc,
        purpose=purpose,
        scope=scope,
        version=ontology.version,
        namespace=_ontology_base_namespace(ontology),
    )
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    manager.export_documentation(
        ont_name,
        dest,
        format="markdown",
        ontology=ontology.ontology_dict,
    )
    return dest


def run_quality_gate(
    ontology: LoadedOntology,
    *,
    graph_data: dict[str, Any] | None = None,
    thresholds: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Run Semantica's deterministic OntologyQualityGate on the ontology (and optional graph)."""
    kwargs: dict[str, Any] = {}
    if thresholds is not None:
        kwargs["thresholds"] = thresholds
    report = ontology.engine.quality_check(
        ontology.ontology_dict, graph_data=graph_data, **kwargs
    )
    return report.to_dict()


def export_shacl_shapes(
    ontology: LoadedOntology,
    dest_path: Path,
    *,
    quality_tier: str | None = None,
) -> Path:
    """Generate and write SHACL shapes from the loaded ontology using OntologyEngine."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tier = (quality_tier or ontology.shacl_quality_tier or "standard").casefold()
    if ontology.shacl_ttl and tier == ontology.shacl_quality_tier:
        dest.write_text(ontology.shacl_ttl, encoding="utf-8")
    else:
        ontology.engine.export_shacl(
            ontology.ontology_dict, dest, quality_tier=tier
        )
    return dest


def compare_ontology_versions(
    base_path: Path,
    target_path: Path,
    *,
    engine: OntologyEngine | None = None,
) -> dict[str, Any]:
    """Compare two OWL/Turtle ontology versions and return diff + impact report."""
    ont_engine = engine or OntologyEngine()
    base_dict = getattr(ingest_ontology(str(base_path)), "data", {})
    target_dict = getattr(ingest_ontology(str(target_path)), "data", {})

    base_ver = str(base_dict.get("version") or "base")
    target_ver = str(target_dict.get("version") or "target")

    report = ont_engine.compare_versions(
        base_ver,
        target_ver,
        base_dict=base_dict,
        target_dict=target_dict,
    )
    target_val = ont_engine.validate(target_dict)
    report["target_validation"] = {
        "valid": bool(getattr(target_val, "valid", True)),
        "errors": list(getattr(target_val, "errors", []) or []),
        "warnings": list(getattr(target_val, "warnings", []) or []),
    }
    return report


def bootstrap_draft_ontology(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    **options: Any,
) -> dict[str, Any]:
    """Induce a human-reviewable draft ontology (draft=True) from extracted data."""
    return bootstrap_schema(entities, relationships, **options)
