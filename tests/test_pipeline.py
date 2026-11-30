"""Unit tests for the modular Semantica ontology-driven pipeline and lifecycle checks."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from semantica.semantic_extract.ner_extractor import Entity
from semantica.semantic_extract.relation_extractor import Relation
from semantica.semantic_extract.triplet_extractor import Triplet

from pipeline.chunker import chunk_document
from pipeline.config import ONTOLOGY_PATH
from pipeline.graph_builder import build_knowledge_graph
from pipeline.ontology_lifecycle import (
    bootstrap_draft_ontology,
    compare_ontology_versions,
    export_ontology_docs,
    export_shacl_shapes,
    run_competency_checks,
    run_quality_gate,
)
from pipeline.ontology_loader import load_domain_ontology
from pipeline.validator import validate_against_schema


class OntologyPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ontology = load_domain_ontology()

    def test_ontology_loads_classes_predicates_and_lifecycle(self) -> None:
        self.assertIn("Equipment", self.ontology.entity_types)
        self.assertIn("System", self.ontology.entity_types)
        self.assertIn("Document", self.ontology.entity_types)
        self.assertIn("hasEquipment", self.ontology.relation_types)
        self.assertIn("specifies", self.ontology.relation_types)

        summary = self.ontology.lifecycle_summary()
        self.assertTrue(summary["valid"])
        self.assertTrue(summary["quality_gate_passed"])
        self.assertEqual(summary["quality_errors"], 0)
        self.assertIn(self.ontology.version, self.ontology.engine.version_manager.list_versions())

    def test_shacl_export_and_version_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shacl_path = export_shacl_shapes(self.ontology, Path(tmp) / "shapes.ttl")
            self.assertTrue(shacl_path.is_file())
            self.assertGreater(len(shacl_path.read_text(encoding="utf-8")), 100)

        diff_report = compare_ontology_versions(ONTOLOGY_PATH, ONTOLOGY_PATH)
        self.assertIn("summary", diff_report)
        self.assertIn("diff", diff_report)
        self.assertTrue(diff_report["target_validation"]["valid"])

    def test_quality_gate_and_bootstrap_draft(self) -> None:
        gate = run_quality_gate(self.ontology)
        self.assertTrue(gate["passed"])

        draft = bootstrap_draft_ontology(
            entities=[
                {"text": "22-PK-3801", "type": "System"},
                {"text": "22-P-3801", "type": "Equipment"},
            ],
            relationships=[
                {"source": "22-PK-3801", "type": "hasEquipment", "target": "22-P-3801"}
            ],
        )
        self.assertTrue(draft.get("draft"))

    def test_chunk_document_short_and_long(self) -> None:
        self.assertEqual(chunk_document(""), [])
        self.assertEqual(chunk_document("short text", chunk_size=100), ["short text"])

        long_text = ("\n## Section\n" + ("word " * 100)) * 5
        chunks = chunk_document(long_text, chunk_size=400, chunk_overlap=50)
        self.assertGreater(len(chunks), 1)

    def test_schema_validation_filters_out_of_vocab(self) -> None:
        sys_ent = Entity(text="22-PK-3801", label="System", start_char=0, end_char=10, confidence=0.9)
        eq_ent = Entity(text="22-P-3801", label="Equipment", start_char=15, end_char=24, confidence=0.9)
        bad_ent = Entity(text="junk", label="UnknownType", start_char=30, end_char=34, confidence=0.9)
        low_conf = Entity(text="weak", label="System", start_char=40, end_char=44, confidence=0.1)

        good_rel = Relation(subject=sys_ent, predicate="hasEquipment", object=eq_ent, confidence=0.9)
        bad_rel = Relation(subject=eq_ent, predicate="hasEquipment", object=sys_ent, confidence=0.9)

        validated = validate_against_schema(
            entities=[sys_ent, eq_ent, bad_ent, low_conf],
            relations=[good_rel, bad_rel],
            triplets=[],
            schema=self.ontology.schema,
            min_confidence=0.35,
        )

        kept_labels = [e.label for e in validated.entities]
        self.assertEqual(kept_labels, ["System", "Equipment"])
        self.assertEqual(len(validated.relations), 1)
        self.assertEqual(validated.relations[0].predicate, "hasEquipment")

    def test_build_knowledge_graph_with_ontology_quality_gate(self) -> None:
        sys_ent = Entity(text="22-PK-3801", label="System", start_char=0, end_char=10, confidence=0.9)
        eq_ent = Entity(text="22-P-3801", label="Equipment", start_char=15, end_char=24, confidence=0.9)
        rel = Relation(subject=sys_ent, predicate="hasEquipment", object=eq_ent, confidence=0.9)
        trip = Triplet(subject="22-P-3801", predicate="hasPressure", object="10 bar", confidence=0.85)

        graph = build_knowledge_graph(
            source_file="inputs/sample.md",
            entities=[sys_ent, eq_ent],
            relations=[rel],
            triplets=[trip],
            ontology=self.ontology,
        )

        self.assertEqual(graph["node_count"], 2)
        self.assertEqual(graph["edge_count"], 2)
        self.assertIn("graph_validation", graph)
        self.assertIn("ontology_quality_gate", graph)
        self.assertTrue(graph["ontology_quality_gate"]["passed"])
        self.assertIn("shacl_validation", graph)
        self.assertFalse(graph["shacl_validation"]["skipped"])
        self.assertIsInstance(graph["shacl_validation"]["conforms"], bool)

    def test_competency_questions_and_docs_export(self) -> None:
        cq_report = run_competency_checks(self.ontology)
        self.assertIn("validation", cq_report)
        self.assertIn("questions", cq_report)
        self.assertGreater(len(cq_report["questions"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            docs_path = export_ontology_docs(self.ontology, Path(tmp) / "domain_docs.md")
            self.assertTrue(docs_path.is_file())
            content = docs_path.read_text(encoding="utf-8")
            self.assertIn("Engineering & Procurement Domain Ontology", content)
            self.assertIn("## Classes", content)
            self.assertIn("## Properties", content)

    def test_ontology_has_no_spaced_names_or_missing_domains(self) -> None:
        self.assertEqual([c for c in self.ontology.entity_types if " " in c], [])
        self.assertEqual([p for p in self.ontology.relation_types if " " in p], [])
        self.assertIn("hasContract", self.ontology.relation_types)
        gate = run_quality_gate(self.ontology)
        missing_dr = [
            i for i in gate["issues"] if i["code"] in {"MISSING_DOMAIN", "MISSING_RANGE"}
        ]
        self.assertEqual(missing_dr, [])

    def test_subclass_aware_validation_and_alias_normalization(self) -> None:
        self.assertEqual(self.ontology.normalize_entity_label("Client"), "Organization")
        self.assertEqual(self.ontology.normalize_entity_label("DocumentID"), "Document")
        self.assertEqual(self.ontology.normalize_entity_label("ContractNo"), "Contract")
        self.assertEqual(
            self.ontology.normalize_entity_label("Technical Requirement"),
            "TechnicalRequirement",
        )
        self.assertEqual(self.ontology.normalize_predicate("has contract"), "hasContract")

        pkg = Entity(text="22-PK-3801", label="EngineeringPackage", start_char=0, end_char=10, confidence=0.95)
        eq = Entity(text="22-K-3904", label="Equipment", start_char=12, end_char=21, confidence=0.95)
        spec = Entity(text="Spec-01", label="Specification", start_char=23, end_char=30, confidence=0.95)

        rel_eq = Relation(subject=pkg, predicate="hasEquipment", object=eq, confidence=0.9)
        rel_doc = Relation(subject=pkg, predicate="hasDocument", object=spec, confidence=0.9)
        linked_trip = Triplet(subject="22-K-3904", predicate="hasPressure", object="5 bar", confidence=0.9)
        orphan_trip = Triplet(subject="PageHeaderNoise", predicate="has", object="Page 2 of 19", confidence=0.9)

        validated = validate_against_schema(
            entities=[pkg, eq, spec],
            relations=[rel_eq, rel_doc],
            triplets=[linked_trip, orphan_trip],
            schema=self.ontology.schema,
            min_confidence=0.35,
        )
        self.assertEqual(len(validated.relations), 2)
        self.assertEqual(len(validated.triplets), 1)
        self.assertEqual(validated.triplets[0].subject, "22-K-3904")

    def test_strip_repeated_page_headers(self) -> None:
        from pipeline.chunker import strip_repeated_page_headers

        sample = (
            "<!-- page 1 -->\n<table><tr><td>Client IOCL</td><td>Page</td><td>1</td><td>of</td><td>3</td></tr></table>\n"
            "## 1 General\nBody text.\n"
            "<!-- page 2 -->\n<table><tr><td>Client IOCL</td><td>Page</td><td>2</td><td>of</td><td>3</td></tr></table>\n"
            "## 2 Standards\nMore text."
        )
        cleaned = strip_repeated_page_headers(sample)
        self.assertIn("Page</td><td>1</td>", cleaned)
        self.assertNotIn("Page</td><td>2</td>", cleaned)
        self.assertIn("## 1 General", cleaned)
        self.assertIn("## 2 Standards", cleaned)


if __name__ == "__main__":
    unittest.main()
