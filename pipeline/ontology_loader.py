"""Load, validate, evaluate, and version the domain ontology via Semantica's OntologyEngine."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

from rdflib import Graph as RDFGraph, Namespace, OWL, RDF, RDFS
from semantica.ontology import OntologyEngine, ingest_ontology
from semantica.semantic_extract import ExtractionSchema
from semantica.semantic_extract.schema import Predicate

from .config import ONTOLOGY_PATH

SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")


def _norm_key(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", (value or "").strip()).casefold()


def _build_subclass_descendants(ontology_dict: dict[str, Any]):
    """Return a function that computes transitive rdfs:subClassOf descendants."""
    uri_to_name: dict[str, str] = {}
    children: dict[str, set[str]] = {}
    for cls in ontology_dict.get("classes", []) or []:
        uri = str(cls.get("uri") or "")
        name = str(cls.get("name") or cls.get("label") or "")
        if uri and name:
            uri_to_name[uri] = name

    for cls in ontology_dict.get("classes", []) or []:
        name = str(cls.get("name") or cls.get("label") or "")
        if not name:
            continue
        for parent_ref in cls.get("parents", []) or []:
            parent_name = uri_to_name.get(str(parent_ref), str(parent_ref).rsplit("#", 1)[-1].rsplit("/", 1)[-1])
            if parent_name:
                children.setdefault(parent_name, set()).add(name)

    def descendants(root: str) -> set[str]:
        seen: set[str] = {root}
        stack = [root]
        while stack:
            cur = stack.pop()
            for child in children.get(cur, ()):
                if child not in seen:
                    seen.add(child)
                    stack.append(child)
        return seen

    return descendants


def _expand_schema_with_subclasses(
    schema: ExtractionSchema, ontology_dict: dict[str, Any]
) -> tuple[ExtractionSchema, Any]:
    """Expand each predicate's domain and range to include transitive rdfs:subClassOf descendants."""
    descendants = _build_subclass_descendants(ontology_dict)

    expanded_predicates: dict[str, Predicate] = {}
    for pred_name, pred in schema.predicates.items():
        exp_domain: set[str] = set()
        for d in pred.domain:
            exp_domain.update(descendants(d) & schema.concepts)
        exp_range: set[str] = set()
        for r in pred.range:
            exp_range.update(descendants(r) & schema.concepts)
        expanded_predicates[pred_name] = Predicate(
            name=pred.name,
            domain=frozenset(exp_domain) if pred.domain else frozenset(),
            range=frozenset(exp_range) if pred.range else frozenset(),
        )

    return ExtractionSchema(concepts=schema.concepts, predicates=expanded_predicates), descendants


def _extract_ontology_metadata(
    ontology_path: Path,
    schema: ExtractionSchema,
    descendants_fn: Any,
) -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, Predicate],
    dict[str, str],
    dict[str, str],
    dict[str, tuple[list[str], list[str]]],
]:
    """Extract normalized aliases, datatype properties, definitions, and compact domain/range signatures."""
    class_aliases: dict[str, str] = {_norm_key(c): c for c in schema.concepts}
    pred_aliases: dict[str, str] = {_norm_key(p): p for p in schema.predicates}
    datatype_properties: dict[str, Predicate] = {}
    class_definitions: dict[str, str] = {}
    predicate_definitions: dict[str, str] = {}
    compact_signatures: dict[str, tuple[list[str], list[str]]] = {}

    rdf_graph = RDFGraph()
    rdf_graph.parse(str(ontology_path), format="turtle")

    def _local_name(uri: Any) -> str:
        text = str(uri)
        return text.rsplit("#", 1)[-1].rsplit("/", 1)[-1]

    def _first_doc(uri: Any) -> str:
        for doc_pred in (SKOS.definition, RDFS.comment):
            for lit in rdf_graph.objects(uri, doc_pred):
                val = str(lit).strip()
                if val:
                    return val
        return ""

    for cls_uri in rdf_graph.subjects(RDF.type, OWL.Class):
        labels = [str(o) for o in rdf_graph.objects(cls_uri, RDFS.label)]
        canonical = next((lbl for lbl in labels if lbl in schema.concepts), None)
        if not canonical:
            local = _local_name(cls_uri)
            if local in schema.concepts:
                canonical = local
        if not canonical:
            continue
        doc = _first_doc(cls_uri)
        if doc:
            class_definitions[canonical] = doc
        for pred in (RDFS.label, SKOS.prefLabel, SKOS.altLabel):
            for lit in rdf_graph.objects(cls_uri, pred):
                key = _norm_key(str(lit))
                if key and key not in class_aliases:
                    class_aliases[key] = canonical

    for prop_type in (OWL.ObjectProperty, OWL.DatatypeProperty):
        for prop_uri in rdf_graph.subjects(RDF.type, prop_type):
            labels = [str(o) for o in rdf_graph.objects(prop_uri, RDFS.label)]
            local = _local_name(prop_uri)
            if prop_type == OWL.ObjectProperty:
                canonical = next((lbl for lbl in labels if lbl in schema.predicates), None)
                if not canonical and local in schema.predicates:
                    canonical = local
            else:
                canonical = labels[0] if labels else local
                if canonical:
                    raw_domains = [
                        _local_name(d)
                        for d in rdf_graph.objects(prop_uri, RDFS.domain)
                        if _local_name(d) != "Thing"
                    ]
                    raw_ranges = [_local_name(r) for r in rdf_graph.objects(prop_uri, RDFS.range)]
                    exp_domain: set[str] = set()
                    for d in raw_domains:
                        exp_domain.update(descendants_fn(d) & schema.concepts)
                    datatype_properties[canonical] = Predicate(
                        name=canonical,
                        domain=frozenset(exp_domain) if raw_domains else frozenset(),
                        range=frozenset(raw_ranges),
                    )
                    pred_aliases.setdefault(_norm_key(canonical), canonical)
            if not canonical:
                continue

            doc = _first_doc(prop_uri)
            if doc:
                predicate_definitions[canonical] = doc

            raw_dom_names = sorted(
                {
                    _local_name(d)
                    for d in rdf_graph.objects(prop_uri, RDFS.domain)
                    if _local_name(d) and _local_name(d) != "Thing"
                }
            )
            raw_rng_names = sorted(
                {
                    _local_name(r)
                    for r in rdf_graph.objects(prop_uri, RDFS.range)
                    if _local_name(r) and _local_name(r) != "Thing"
                }
            )
            compact_signatures[canonical] = (raw_dom_names, raw_rng_names)

            for pred in (RDFS.label, SKOS.prefLabel, SKOS.altLabel):
                for lit in rdf_graph.objects(prop_uri, pred):
                    key = _norm_key(str(lit))
                    if key and key not in pred_aliases:
                        pred_aliases[key] = canonical

    return (
        class_aliases,
        pred_aliases,
        datatype_properties,
        class_definitions,
        predicate_definitions,
        compact_signatures,
    )


@dataclass
class LoadedOntology:
    """Managed ontology artifact backed by Semantica's OntologyEngine."""

    path: Path
    version: str
    engine: OntologyEngine
    ontology_data: Any
    ontology_dict: dict[str, Any]
    schema: ExtractionSchema
    validation_report: Any
    evaluation_report: Any
    quality_report: Any
    class_aliases: dict[str, str] = field(default_factory=dict)
    predicate_aliases: dict[str, str] = field(default_factory=dict)
    datatype_properties: dict[str, Predicate] = field(default_factory=dict)
    class_definitions: dict[str, str] = field(default_factory=dict)
    predicate_definitions: dict[str, str] = field(default_factory=dict)
    compact_signatures: dict[str, tuple[list[str], list[str]]] = field(default_factory=dict)

    @property
    def entity_types(self) -> list[str]:
        return sorted(self.schema.concepts)

    @property
    def relation_types(self) -> list[str]:
        return sorted(self.schema.predicates.keys())

    @property
    def datatype_property_types(self) -> list[str]:
        return sorted(self.datatype_properties.keys())

    @property
    def all_predicate_types(self) -> list[str]:
        return sorted(set(self.schema.predicates.keys()) | set(self.datatype_properties.keys()))

    def normalize_entity_label(self, label: str) -> str:
        """Map an extracted entity label (e.g., altLabel or spaced name) to its canonical schema concept."""
        if not label:
            return label
        if label in self.schema.concepts:
            return label
        return self.class_aliases.get(_norm_key(label), label)

    def normalize_predicate(self, predicate: str) -> str:
        """Map an extracted predicate (e.g., prefLabel or spacing variant) to its canonical schema predicate."""
        if not predicate:
            return predicate
        if predicate in self.schema.predicates or predicate in self.datatype_properties:
            return predicate
        return self.predicate_aliases.get(_norm_key(predicate), predicate)

    def lifecycle_summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "version": self.version,
            "class_count": len(self.entity_types),
            "predicate_count": len(self.relation_types),
            "datatype_property_count": len(self.datatype_properties),
            "valid": bool(getattr(self.validation_report, "valid", True)),
            "completeness_score": float(
                getattr(self.evaluation_report, "completeness_score", 0.0) or 0.0
            ),
            "quality_gate_passed": bool(getattr(self.quality_report, "passed", True)),
            "quality_errors": int(getattr(self.quality_report, "error_count", 0) or 0),
            "quality_warnings": int(getattr(self.quality_report, "warning_count", 0) or 0),
        }


def load_domain_ontology(
    path: Path | None = None,
    *,
    engine: OntologyEngine | None = None,
    enforce_quality_gate: bool = True,
) -> LoadedOntology:
    """Ingest an OWL/Turtle ontology and run OntologyEngine lifecycle checks."""
    ontology_path = Path(path or ONTOLOGY_PATH)
    if not ontology_path.is_file():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")

    ont_engine = engine or OntologyEngine()
    ontology_data = ingest_ontology(str(ontology_path))
    raw_dict = getattr(ontology_data, "data", ontology_data)
    ontology_dict = raw_dict if isinstance(raw_dict, dict) else {"classes": [], "properties": []}
    version = str(ontology_dict.get("version") or "1.0.0")

    # Lifecycle checks via OntologyEngine
    validation_report = ont_engine.validate(ontology_dict)
    evaluation_report = ont_engine.evaluate(ontology_dict)
    quality_report = ont_engine.quality_check(ontology_dict)

    if enforce_quality_gate and not getattr(quality_report, "passed", True):
        failures = getattr(quality_report, "threshold_failures", []) or []
        raise ValueError(
            f"Ontology quality gate failed for {ontology_path} (errors={quality_report.error_count}): {failures}"
        )

    # Register version in OntologyEngine's VersionManager
    if version not in ont_engine.version_manager.list_versions():
        ont_engine.version_manager.create_version(version, ontology_dict)

    raw_schema = ExtractionSchema.from_owl(str(ontology_path))
    schema, descendants = _expand_schema_with_subclasses(raw_schema, ontology_dict)
    (
        class_aliases,
        predicate_aliases,
        datatype_properties,
        class_definitions,
        predicate_definitions,
        compact_signatures,
    ) = _extract_ontology_metadata(ontology_path, schema, descendants)

    return LoadedOntology(
        path=ontology_path,
        version=version,
        engine=ont_engine,
        ontology_data=ontology_data,
        ontology_dict=ontology_dict,
        schema=schema,
        validation_report=validation_report,
        evaluation_report=evaluation_report,
        quality_report=quality_report,
        class_aliases=class_aliases,
        predicate_aliases=predicate_aliases,
        datatype_properties=datatype_properties,
        class_definitions=class_definitions,
        predicate_definitions=predicate_definitions,
        compact_signatures=compact_signatures,
    )
