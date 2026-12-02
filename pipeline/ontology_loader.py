"""Load, validate, evaluate, and version the domain ontology via Semantica's OntologyEngine."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Callable

from rdflib import Graph as RDFGraph, Literal, Namespace, OWL, RDF, RDFS, URIRef
from rdflib.collection import Collection
from semantica.ontology import OntologyEngine, ingest_ontology
from semantica.semantic_extract import ExtractionSchema
from semantica.semantic_extract.schema import Predicate

from .config import ONTOLOGY_PATH, get_settings

SKOS = Namespace("http://www.w3.org/2004/02/skos/core#")


def _norm_key(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", (value or "").strip()).casefold()


def _local_name(uri: Any) -> str:
    text = str(uri)
    return text.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _term_label(rdf_graph: RDFGraph, term: Any) -> str:
    label = rdf_graph.value(term, RDFS.label)
    if label is not None:
        return str(label)
    return _local_name(term)


def _class_names_from_term(rdf_graph: RDFGraph, term: Any, *, _seen: frozenset[Any] | None = None) -> set[str]:
    """Resolve a domain/range class expression to named classes (URI refs + owl:unionOf)."""
    if term is None or isinstance(term, Literal):
        return set()
    if term == OWL.Thing or _local_name(term) == "Thing":
        return set()

    seen = set(_seen or ())
    if term in seen:
        return set()
    seen.add(term)
    frozen = frozenset(seen)

    union_head = rdf_graph.value(term, OWL.unionOf)
    if union_head is not None:
        names: set[str] = set()
        for member in Collection(rdf_graph, union_head):
            names |= _class_names_from_term(rdf_graph, member, _seen=frozen)
        return names

    # Named classes only; skip anonymous restrictions / intersections for extraction catalogs.
    if isinstance(term, URIRef):
        name = _term_label(rdf_graph, term)
        return {name} if name and name != "Thing" else set()
    return set()


def _property_class_set(rdf_graph: RDFGraph, prop_uri: Any, predicate: Any) -> set[str]:
    """Collect named classes from all rdfs:domain or rdfs:range expressions on a property."""
    names: set[str] = set()
    for term in rdf_graph.objects(prop_uri, predicate):
        names |= _class_names_from_term(rdf_graph, term)
    return names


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


def _expand_predicate_classes(
    classes: set[str],
    descendants_fn: Callable[[str], set[str]],
    concepts: frozenset[str] | set[str],
) -> frozenset[str]:
    expanded: set[str] = set()
    for name in classes:
        expanded.update(descendants_fn(name) & concepts)
    return frozenset(expanded)


def _expand_schema_with_subclasses(
    schema: ExtractionSchema, ontology_dict: dict[str, Any]
) -> tuple[ExtractionSchema, Any]:
    """Expand each predicate's domain and range to include transitive rdfs:subClassOf descendants."""
    descendants = _build_subclass_descendants(ontology_dict)

    expanded_predicates: dict[str, Predicate] = {}
    for pred_name, pred in schema.predicates.items():
        expanded_predicates[pred_name] = Predicate(
            name=pred.name,
            domain=_expand_predicate_classes(set(pred.domain), descendants, schema.concepts)
            if pred.domain
            else frozenset(),
            range=_expand_predicate_classes(set(pred.range), descendants, schema.concepts)
            if pred.range
            else frozenset(),
        )

    return ExtractionSchema(concepts=schema.concepts, predicates=expanded_predicates), descendants


def _load_object_predicates_from_rdf(
    rdf_graph: RDFGraph,
    concepts: frozenset[str],
) -> dict[str, Predicate]:
    """Rebuild object-property predicates with unionOf-aware domain/range resolution."""
    predicates: dict[str, Predicate] = {}
    for prop_uri in rdf_graph.subjects(RDF.type, OWL.ObjectProperty):
        labels = [str(o) for o in rdf_graph.objects(prop_uri, RDFS.label)]
        local = _local_name(prop_uri)
        canonical = next((lbl for lbl in labels if lbl), local)
        if not canonical:
            continue
        domain = _property_class_set(rdf_graph, prop_uri, RDFS.domain) & set(concepts)
        # Keep owl:Thing ranges unconstrained (empty frozenset) like ExtractionSchema.from_owl.
        raw_ranges = _property_class_set(rdf_graph, prop_uri, RDFS.range)
        rng = frozenset(raw_ranges & set(concepts)) if raw_ranges else frozenset()
        predicates[canonical] = Predicate(
            name=canonical,
            domain=frozenset(domain),
            range=rng,
        )
    return predicates


def _enrich_ontology_dict_domains(
    ontology_dict: dict[str, Any],
    rdf_graph: RDFGraph,
    *,
    base_ns: str,
) -> dict[str, Any]:
    """Write unionOf-resolved domain/range class URIs back into ontology_dict for quality gates."""
    if not base_ns.endswith(("#", "/")):
        base_ns = base_ns + "#"

    def _class_uri(name: str) -> str:
        return f"{base_ns}{name}"

    props = ontology_dict.get("properties") or []
    for prop in props:
        if not isinstance(prop, dict):
            continue
        uri = prop.get("uri")
        if not uri:
            continue
        prop_uri = URIRef(str(uri))
        domains = sorted(_property_class_set(rdf_graph, prop_uri, RDFS.domain))
        if domains:
            uris = [_class_uri(n) for n in domains]
            prop["domain"] = uris[0] if len(uris) == 1 else uris

        if str(prop.get("type") or "").lower() in {"data", "datatype", "datatypeproperty"}:
            ranges = sorted(_local_name(r) for r in rdf_graph.objects(prop_uri, RDFS.range))
            if ranges:
                # Preserve full xsd URI when present.
                raw = [str(r) for r in rdf_graph.objects(prop_uri, RDFS.range)]
                prop["range"] = raw[0] if len(raw) == 1 else raw
        else:
            ranges = sorted(_property_class_set(rdf_graph, prop_uri, RDFS.range))
            if ranges:
                uris = [_class_uri(n) for n in ranges]
                prop["range"] = uris[0] if len(uris) == 1 else uris
    ontology_dict["properties"] = props
    return ontology_dict


def _extract_ontology_metadata(
    ontology_path: Path,
    schema: ExtractionSchema,
    descendants_fn: Any,
    rdf_graph: RDFGraph | None = None,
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

    if rdf_graph is None:
        rdf_graph = RDFGraph()
        rdf_graph.parse(str(ontology_path), format="turtle")

    def _first_doc(uri: Any) -> str:
        for doc_pred in (SKOS.definition, RDFS.comment):
            for lit in rdf_graph.objects(uri, doc_pred):
                val = str(lit).strip()
                if val:
                    return val
        return ""

    for cls_uri in rdf_graph.subjects(RDF.type, OWL.Class):
        if not isinstance(cls_uri, URIRef):
            continue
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
            raw_domain = _property_class_set(rdf_graph, prop_uri, RDFS.domain)
            raw_range = _property_class_set(rdf_graph, prop_uri, RDFS.range)
            # Datatype ranges are xsd literals, not OWL classes.
            if prop_type == OWL.DatatypeProperty:
                raw_range = {_local_name(r) for r in rdf_graph.objects(prop_uri, RDFS.range)}

            if prop_type == OWL.ObjectProperty:
                canonical = next((lbl for lbl in labels if lbl in schema.predicates), None)
                if not canonical and local in schema.predicates:
                    canonical = local
            else:
                canonical = labels[0] if labels else local
                if canonical:
                    exp_domain = _expand_predicate_classes(
                        raw_domain, descendants_fn, schema.concepts
                    )
                    datatype_properties[canonical] = Predicate(
                        name=canonical,
                        domain=exp_domain if raw_domain else frozenset(),
                        range=frozenset(raw_range),
                    )
                    pred_aliases.setdefault(_norm_key(canonical), canonical)
            if not canonical:
                continue

            doc = _first_doc(prop_uri)
            if doc:
                predicate_definitions[canonical] = doc

            compact_signatures[canonical] = (sorted(raw_domain), sorted(raw_range))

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
    shacl_quality_tier: str = "standard"
    shacl_ttl: str = ""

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
    quality_tier: str | None = None,
) -> LoadedOntology:
    """Ingest an OWL/Turtle ontology and run OntologyEngine lifecycle checks."""
    ontology_path = Path(path or ONTOLOGY_PATH)
    if not ontology_path.is_file():
        raise FileNotFoundError(f"Ontology file not found: {ontology_path}")

    tier = (quality_tier or get_settings().shacl_quality_tier or "standard").strip().casefold()
    if tier not in {"basic", "standard", "strict"}:
        raise ValueError(f"Invalid SHACL quality_tier: {tier}")

    ont_engine = engine or OntologyEngine()
    ontology_data = ingest_ontology(str(ontology_path))
    raw_dict = getattr(ontology_data, "data", ontology_data)
    ontology_dict = raw_dict if isinstance(raw_dict, dict) else {"classes": [], "properties": []}
    version = str(ontology_dict.get("version") or "1.0.0")

    rdf_graph = RDFGraph()
    rdf_graph.parse(str(ontology_path), format="turtle")
    base_ns = str(
        ontology_dict.get("uri")
        or next(iter(rdf_graph.subjects(RDF.type, OWL.Ontology)), "")
        or "http://semantica.local/ontology/engineering#"
    )
    ontology_dict = _enrich_ontology_dict_domains(ontology_dict, rdf_graph, base_ns=base_ns)

    # Lifecycle checks via OntologyEngine (after unionOf domain enrichment)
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

    # Prefer URI-backed concepts; rebuild object predicates so owl:unionOf domains/ranges
    # are resolved (ExtractionSchema.from_owl treats blank nodes as opaque local names).
    raw_schema = ExtractionSchema.from_owl(str(ontology_path))
    uri_concepts = frozenset(
        _term_label(rdf_graph, cls_uri)
        for class_type in (OWL.Class, RDFS.Class)
        for cls_uri in rdf_graph.subjects(RDF.type, class_type)
        if isinstance(cls_uri, URIRef)
    )
    # Keep only named classes; drop blank-node artifacts introduced by owl:unionOf.
    concepts = frozenset(c for c in (uri_concepts | set(raw_schema.concepts)) if c in uri_concepts)
    object_predicates = _load_object_predicates_from_rdf(rdf_graph, concepts)
    schema = ExtractionSchema(concepts=concepts, predicates=object_predicates)
    schema, descendants = _expand_schema_with_subclasses(schema, ontology_dict)
    (
        class_aliases,
        predicate_aliases,
        datatype_properties,
        class_definitions,
        predicate_definitions,
        compact_signatures,
    ) = _extract_ontology_metadata(ontology_path, schema, descendants, rdf_graph=rdf_graph)

    shacl_ttl = ont_engine.to_shacl(ontology_dict, quality_tier=tier)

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
        shacl_quality_tier=tier,
        shacl_ttl=shacl_ttl,
    )
