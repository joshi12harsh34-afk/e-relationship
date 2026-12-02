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
from pipeline.evidence import attach_endpoint_evidence_to_extractions, ensure_entity_evidence
from pipeline.graph_builder import build_knowledge_graph
from pipeline.relation_extract import _build_user_prompt, _locate_quote_in_text
from pipeline.ontology_lifecycle import (
    bootstrap_draft_ontology,
    compare_ontology_versions,
    export_ontology_docs,
    export_shacl_shapes,
    run_competency_checks,
    run_quality_gate,
)
from pipeline.ontology_loader import load_domain_ontology
from pipeline.validator import (
    bind_evidence_to_chunks,
    build_source_chunks,
    validate_against_schema,
)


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
        doc = (
            "Package 22-PK-3801 includes equipment 22-P-3801. "
            "Also mentions junk and weak."
        )
        sys_ent = Entity(text="22-PK-3801", label="System", start_char=8, end_char=18, confidence=0.9)
        eq_ent = Entity(text="22-P-3801", label="Equipment", start_char=37, end_char=46, confidence=0.9)
        bad_ent = Entity(text="junk", label="UnknownType", start_char=62, end_char=66, confidence=0.9)
        low_conf = Entity(text="weak", label="System", start_char=71, end_char=75, confidence=0.1)

        good_rel = Relation(subject=sys_ent, predicate="hasEquipment", object=eq_ent, confidence=0.9)
        bad_rel = Relation(subject=eq_ent, predicate="hasEquipment", object=sys_ent, confidence=0.9)

        validated = validate_against_schema(
            entities=[sys_ent, eq_ent, bad_ent, low_conf],
            relations=[good_rel, bad_rel],
            triplets=[],
            schema=self.ontology.schema,
            min_confidence=0.35,
            chunks=[doc],
            document_id="inputs/sample.md",
            ontology_dict=self.ontology.ontology_dict,
        )

        kept_labels = [e.label for e in validated.entities]
        self.assertEqual(kept_labels, ["System", "Equipment"])
        self.assertEqual(len(validated.relations), 1)
        self.assertEqual(validated.relations[0].predicate, "hasEquipment")

    def test_evidence_binding_disambiguates_repeated_mentions_via_offsets(self) -> None:
        doc = (
            "Intro mentions 22-PK-3801 early. "
            "Later details: unit 22-PK-3801 operates at site."
        )
        first = doc.find("22-PK-3801")
        second = doc.find("22-PK-3801", first + 1)
        self.assertNotEqual(first, -1)
        self.assertNotEqual(second, -1)
        self.assertNotEqual(first, second)

        ent_first = Entity(
            text="22-PK-3801",
            label="Equipment",
            start_char=first,
            end_char=first + len("22-PK-3801"),
            confidence=0.95,
            metadata={
                "evidence": {
                    "source_text": "22-PK-3801",
                    "source_file": "inputs/sample.md",
                    "start_char": first,
                    "end_char": first + len("22-PK-3801"),
                }
            },
        )
        ent_second = Entity(
            text="22-PK-3801",
            label="Equipment",
            start_char=second,
            end_char=second + len("22-PK-3801"),
            confidence=0.95,
            metadata={
                "evidence": {
                    "source_text": "22-PK-3801",
                    "source_file": "inputs/sample.md",
                    "start_char": second,
                    "end_char": second + len("22-PK-3801"),
                }
            },
        )
        chunks = build_source_chunks([doc], document_id="inputs/sample.md")
        bind_evidence_to_chunks([ent_first, ent_second], chunks, kind="entity")

        self.assertEqual(ent_first.metadata["evidence"]["chunk_id"], "c0")
        self.assertEqual(ent_first.metadata["evidence"]["start"], first)
        self.assertEqual(ent_second.metadata["evidence"]["chunk_id"], "c0")
        self.assertEqual(ent_second.metadata["evidence"]["start"], second)

        # Distinct local ids so both can be admitted despite same surface text.
        validated = validate_against_schema(
            entities=[ent_first, ent_second],
            relations=[],
            triplets=[],
            schema=self.ontology.schema,
            min_confidence=0.35,
            chunks=[doc],
            document_id="inputs/sample.md",
            ontology_dict=self.ontology.ontology_dict,
            entity_id=lambda e: f"id:{getattr(e, 'start_char', id(e))}",
        )
        self.assertEqual(len(validated.entities), 2)
        self.assertFalse(
            any(r["kind"] == "entity" for r in validated.rejected),
            msg=validated.rejected,
        )

    def test_evidence_binding_uses_context_when_offsets_invalid(self) -> None:
        doc = (
            "Alpha section discusses TAG-100 near pumps. "
            "Beta section discusses TAG-100 near compressors."
        )
        first = doc.find("TAG-100")
        second = doc.find("TAG-100", first + 1)
        ent = Entity(
            text="TAG-100",
            label="Equipment",
            start_char=9999,  # intentionally wrong / unverifiable
            end_char=10006,
            confidence=0.95,
            metadata={
                "context_snippet": "Beta section discusses TAG-100 near compressors",
                "evidence": {
                    "source_text": "TAG-100",
                    "source_file": "inputs/sample.md",
                    "start_char": 9999,
                    "end_char": 10006,
                },
            },
        )
        chunks = build_source_chunks([doc], document_id="inputs/sample.md")
        bind_evidence_to_chunks([ent], chunks, kind="entity")
        self.assertEqual(ent.metadata["evidence"]["chunk_id"], "c0")
        self.assertEqual(ent.metadata["evidence"]["start"], second)

    def test_evidence_binding_rejects_genuinely_unresolved_evidence(self) -> None:
        doc = "Plant has TAG-100 and later TAG-100 again without unique cues."
        ent = Entity(
            text="TAG-100",
            label="Equipment",
            start_char=None,
            end_char=None,
            confidence=0.95,
            metadata={"evidence": {"source_text": "TAG-100", "source_file": "inputs/sample.md"}},
        )
        missing = Entity(
            text="NOT-IN-DOC",
            label="Equipment",
            start_char=0,
            end_char=10,
            confidence=0.95,
            metadata={"evidence": {"source_text": "NOT-IN-DOC", "source_file": "inputs/sample.md"}},
        )
        validated = validate_against_schema(
            entities=[ent, missing],
            relations=[],
            triplets=[],
            schema=self.ontology.schema,
            min_confidence=0.35,
            chunks=[doc],
            document_id="inputs/sample.md",
            ontology_dict=self.ontology.ontology_dict,
        )
        self.assertEqual(len(validated.entities), 0)
        entity_rejects = [r for r in validated.rejected if r["kind"] == "entity"]
        self.assertEqual(len(entity_rejects), 2)
        self.assertTrue(
            all("Unknown source chunk or empty quote" in str(r["reason"]) for r in entity_rejects)
        )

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

        # Every entity node carries evidence; edges carry subject + object evidence.
        for node in graph["nodes"]:
            ev = (node.get("metadata") or {}).get("evidence")
            self.assertIsInstance(ev, dict)
            self.assertEqual(ev.get("source_file"), "inputs/sample.md")
            self.assertEqual(ev.get("source_text"), node["text"])

        rel_edge = next(e for e in graph["edges"] if e["predicate"] == "hasEquipment")
        self.assertEqual(rel_edge["subject_evidence"]["source_text"], "22-PK-3801")
        self.assertEqual(rel_edge["object_evidence"]["source_text"], "22-P-3801")

        trip_edge = next(e for e in graph["edges"] if e["predicate"] == "hasPressure")
        self.assertEqual(trip_edge["subject_evidence"]["source_text"], "22-P-3801")
        self.assertEqual(trip_edge["object_evidence"]["object_literal"], "10 bar")
        self.assertEqual(trip_edge["object_evidence"]["source_file"], "inputs/sample.md")

    def test_relation_evidence_prompt_and_quote_grounding(self) -> None:
        ents = [Entity(text="P-101", label="Equipment", start_char=4, end_char=9, confidence=0.9)]
        prompt = _build_user_prompt(
            "The pump P-101 is installed in Package 22-PK-3801.",
            ents,
            ["installedIn", "hasEquipment"],
        )
        self.assertIn("evidence_quote", prompt)
        self.assertIn("exact verbatim substring", prompt)
        self.assertIn("P-101 (Equipment)", prompt)
        self.assertIn("installedIn", prompt)

        chunk = "The pump P-101 is installed in Package 22-PK-3801."
        self.assertEqual(
            _locate_quote_in_text(chunk, "P-101 is installed in Package 22-PK-3801"),
            "P-101 is installed in Package 22-PK-3801",
        )
        self.assertEqual(
            _locate_quote_in_text(chunk, "p-101 is installed in package 22-pk-3801"),
            "P-101 is installed in Package 22-PK-3801",
        )
        self.assertIsNone(_locate_quote_in_text(chunk, "P-101 belongs to another plant"))

    def test_attach_endpoint_evidence_preserves_claim_evidence(self) -> None:
        sys_ent = Entity(text="22-PK-3801", label="System", start_char=0, end_char=10, confidence=0.9)
        eq_ent = Entity(text="22-P-3801", label="Equipment", start_char=15, end_char=24, confidence=0.9)
        claim = "Package 22-PK-3801 includes equipment 22-P-3801."
        rel = Relation(
            subject=sys_ent,
            predicate="hasEquipment",
            object=eq_ent,
            confidence=0.9,
            metadata={
                "evidence": {
                    "source_text": claim,
                    "quote": claim,
                    "method": "llm_verified",
                    "source_file": "inputs/doc.md",
                }
            },
        )
        attach_endpoint_evidence_to_extractions(
            entities=[sys_ent, eq_ent],
            relations=[rel],
            triplets=[],
            source_file="inputs/doc.md",
        )
        self.assertEqual(rel.metadata["evidence"]["source_text"], claim)
        self.assertEqual(rel.metadata["evidence"]["method"], "llm_verified")

    def test_attach_endpoint_evidence_on_extractions(self) -> None:
        sys_ent = Entity(
            text="22-PK-3801",
            label="System",
            start_char=0,
            end_char=10,
            confidence=0.9,
            metadata={
                "evidence": {
                    "source_text": "22-PK-3801",
                    "source_file": "inputs/doc.md",
                    "start_char": 0,
                    "end_char": 10,
                }
            },
        )
        eq_ent = Entity(text="22-P-3801", label="Equipment", start_char=15, end_char=24, confidence=0.9)
        rel = Relation(subject=sys_ent, predicate="hasEquipment", object=eq_ent, confidence=0.9)
        trip = Triplet(
            subject="22-P-3801",
            predicate="hasPressure",
            object="10 bar",
            confidence=0.85,
            metadata={
                "evidence": {
                    "source_text": "Pressure: 10 bar",
                    "source_file": "inputs/doc.md",
                    "start_char": 40,
                    "end_char": 56,
                    "claim_verified": True,
                }
            },
        )

        ensure_entity_evidence([sys_ent, eq_ent], source_file="inputs/doc.md")
        attach_endpoint_evidence_to_extractions(
            entities=[sys_ent, eq_ent],
            relations=[rel],
            triplets=[trip],
            source_file="inputs/doc.md",
        )

        self.assertEqual(eq_ent.metadata["evidence"]["source_text"], "22-P-3801")
        self.assertEqual(rel.metadata["subject_evidence"]["source_text"], "22-PK-3801")
        self.assertEqual(rel.metadata["object_evidence"]["source_text"], "22-P-3801")
        self.assertEqual(trip.metadata["subject_evidence"]["source_text"], "22-P-3801")
        self.assertEqual(trip.metadata["object_evidence"]["source_text"], "Pressure: 10 bar")
        self.assertEqual(trip.metadata["object_evidence"]["object_literal"], "10 bar")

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

    def test_unionof_domains_and_naming_properties(self) -> None:
        """owl:unionOf domains resolve; hasProject/hasType/hasTitle/hasName stay distinct."""
        # No blank-node local names leaked into concepts.
        self.assertEqual(
            [c for c in self.ontology.entity_types if c.startswith("n") and len(c) > 12],
            [],
        )

        has_project = self.ontology.schema.predicates["hasProject"]
        self.assertIn("Organization", has_project.domain)
        self.assertIn("Bidder", has_project.domain)  # subclass inheritance
        self.assertEqual(set(has_project.range), {"Project"})

        # Multi-class object property via owl:unionOf
        pkg_dom = set(self.ontology.schema.predicates["hasPackage"].domain)
        self.assertTrue({"Document", "Project", "Facility", "System"} <= pkg_dom)

        title = self.ontology.datatype_properties["hasTitle"]
        name = self.ontology.datatype_properties["hasName"]
        typ = self.ontology.datatype_properties["hasType"]
        self.assertIn("Document", title.domain)
        self.assertIn("Project", title.domain)
        self.assertNotIn("Organization", title.domain)
        self.assertIn("Organization", name.domain)
        self.assertIn("Bidder", name.domain)
        self.assertIn("Tender", typ.domain)
        self.assertEqual(self.ontology.normalize_predicate("displayName"), "hasName")
        self.assertEqual(
            self.ontology.compact_signatures["hasTitle"][0],
            ["Document", "ProcurementArtifact", "Project"],
        )

    def test_subclass_aware_validation_and_alias_normalization(self) -> None:
        self.assertEqual(self.ontology.normalize_entity_label("Client"), "Organization")
        self.assertEqual(self.ontology.normalize_entity_label("DocumentID"), "Document")
        self.assertEqual(self.ontology.normalize_entity_label("ContractNo"), "Contract")
        self.assertEqual(
            self.ontology.normalize_entity_label("Technical Requirement"),
            "TechnicalRequirement",
        )
        self.assertEqual(self.ontology.normalize_predicate("has contract"), "hasContract")

        doc = (
            "Engineering package 22-PK-3801 has equipment 22-K-3904 at 5 bar "
            "and document Spec-01. PageHeaderNoise Page 2 of 19."
        )
        pkg = Entity(text="22-PK-3801", label="EngineeringPackage", start_char=20, end_char=30, confidence=0.95)
        eq = Entity(text="22-K-3904", label="Equipment", start_char=46, end_char=55, confidence=0.95)
        spec = Entity(text="Spec-01", label="Specification", start_char=80, end_char=87, confidence=0.95)

        rel_eq = Relation(subject=pkg, predicate="hasEquipment", object=eq, confidence=0.9)
        rel_doc = Relation(subject=pkg, predicate="hasDocument", object=spec, confidence=0.9)
        linked_trip = Triplet(subject="22-K-3904", predicate="hasPressure", object="5 bar", confidence=0.9)
        orphan_trip = Triplet(subject="PageHeaderNoise", predicate="has", object="Page 2 of 19", confidence=0.9)

        validated = validate_against_schema(
            entities=[pkg, eq, spec],
            relations=[rel_eq, rel_doc],
            triplets=[linked_trip, orphan_trip],
            schema=self.ontology.schema,
            datatype_properties=self.ontology.datatype_properties,
            min_confidence=0.35,
            chunks=[doc],
            document_id="inputs/sample.md",
            ontology_dict=self.ontology.ontology_dict,
            ontology=self.ontology,
        )
        self.assertEqual(len(validated.relations), 2)
        self.assertEqual(len(validated.triplets), 1)
        self.assertEqual(validated.triplets[0].subject, "22-K-3904")

    def test_shacl_shapes_cached_and_validate_graph(self) -> None:
        from pipeline.ontology_lifecycle import export_shacl_shapes, validate_graph_shacl

        self.assertTrue(self.ontology.shacl_ttl)
        self.assertEqual(self.ontology.shacl_quality_tier, "standard")
        self.assertIn("sh:NodeShape", self.ontology.shacl_ttl)
        report = validate_graph_shacl(
            self.ontology,
            nodes=[
                {"id": "org1", "text": "Acme", "label": "Organization"},
                {"id": "proj1", "text": "Proj A", "label": "Project"},
            ],
            edges=[
                {
                    "subject_id": "org1",
                    "predicate": "hasProject",
                    "object_id": "proj1",
                }
            ],
        )
        self.assertFalse(report.get("skipped"))
        self.assertEqual(report.get("quality_tier"), "standard")
        self.assertTrue(report.get("conforms"))
        with tempfile.TemporaryDirectory() as tmp:
            dest = export_shacl_shapes(self.ontology, Path(tmp) / "shapes.ttl")
            self.assertGreater(dest.stat().st_size, 0)

    def test_strip_repeated_page_headers(self) -> None:
        from pipeline.chunker import strip_repeated_page_headers, strip_toc_entries

        sample = (
            "<!-- page 1 -->\n<table><tr><td>Client IOCL</td><td>Page</td><td>1</td><td>of</td><td>3</td></tr></table>\n"
            "1 General....3\n2 Applicable Codes....4\n"
            "## 1 General\nBody text.\n"
            "<!-- page 2 -->\n<table><tr><td>Client IOCL</td><td>Page</td><td>2</td><td>of</td><td>3</td></tr></table>\n"
            "## 2 Standards\nMore text."
        )
        cleaned = strip_toc_entries(strip_repeated_page_headers(sample))
        self.assertIn("Page</td><td>1</td>", cleaned)
        self.assertNotIn("Page</td><td>2</td>", cleaned)
        self.assertNotIn("1 General....3", cleaned)
        self.assertIn("## 1 General", cleaned)
        self.assertIn("## 2 Standards", cleaned)

    def test_coreference_guards_tags_numbers_and_titles(self) -> None:
        from types import SimpleNamespace
        from pipeline.extractor import OntologyGuidedExtractor

        ext = OntologyGuidedExtractor.__new__(OntologyGuidedExtractor)
        ext.ontology = self.ontology

        e_sys1 = Entity(text="22-PK-3801", label="System", start_char=0, end_char=10, confidence=0.95)
        e_sys2 = Entity(text="22-PK-3901", label="System", start_char=15, end_char=25, confidence=0.95)
        e_doc = Entity(
            text="Technical Specification For Package",
            label="Document",
            start_char=30,
            end_char=65,
            confidence=0.95,
        )

        # Simulated noisy chains from CoreferenceResolver
        bad_tag_chain = SimpleNamespace(
            entity_type="System",
            representative=SimpleNamespace(text="22-PK-3801"),
            mentions=[
                SimpleNamespace(text="01", mention_type="entity", metadata={"entity_label": "Other"}),
                SimpleNamespace(text="22-PK-3801", mention_type="entity", metadata={"entity_label": "System"}),
                SimpleNamespace(text="22-PK-3901", mention_type="entity", metadata={"entity_label": "System"}),
            ],
        )
        bad_title_chain = SimpleNamespace(
            entity_type="Document",
            representative=SimpleNamespace(text="specification"),
            mentions=[
                SimpleNamespace(
                    text="Technical Specification For Package",
                    mention_type="entity",
                    metadata={"entity_label": "Document"},
                ),
                SimpleNamespace(text="specification", mention_type="entity", metadata={"entity_label": "Document"}),
            ],
        )

        e_org = Entity(text="Acme", label="Organization", start_char=70, end_char=74, confidence=0.95)
        bad_compound_chain = SimpleNamespace(
            entity_type="Organization",
            representative=SimpleNamespace(text="Acme and Partner"),
            mentions=[
                SimpleNamespace(text="Acme", mention_type="entity", metadata={"entity_label": "Organization"}),
                SimpleNamespace(
                    text="Acme and Partner",
                    mention_type="entity",
                    metadata={"entity_label": "Organization"},
                ),
            ],
        )

        resolved = ext._apply_coreference(
            [e_sys1, e_sys2, e_doc, e_org],
            [bad_tag_chain, bad_title_chain, bad_compound_chain],
        )
        texts = [e.text for e in resolved]
        self.assertEqual(
            texts,
            ["22-PK-3801", "22-PK-3901", "Technical Specification For Package", "Acme"],
        )

    def test_datatype_properties_validation_and_unmapped_capture(self) -> None:
        self.assertIn("hasPressure", self.ontology.datatype_properties)
        self.assertEqual(self.ontology.normalize_predicate("hasActivity"), "requiresActivity")
        self.assertEqual(self.ontology.normalize_predicate("conformsTo"), "compliesWith")

        doc = "Pump-101 operates at 12 bar. Mystery inventedAttr foo."
        eq = Entity(text="Pump-101", label="Equipment", start_char=0, end_char=8, confidence=0.95)
        oov = Entity(text="Mystery", label="InventedClass", start_char=28, end_char=35, confidence=0.9)
        valid_trip = Triplet(subject="Pump-101", predicate="hasPressure", object="12 bar", confidence=0.9)
        bad_trip = Triplet(subject="Pump-101", predicate="inventedAttr", object="foo", confidence=0.9)

        validated = validate_against_schema(
            entities=[eq, oov],
            relations=[],
            triplets=[valid_trip, bad_trip],
            schema=self.ontology.schema,
            datatype_properties=self.ontology.datatype_properties,
            min_confidence=0.35,
            chunks=[doc],
            document_id="inputs/sample.md",
            ontology_dict=self.ontology.ontology_dict,
        )
        self.assertEqual(len(validated.entities), 1)
        self.assertEqual(len(validated.unmapped_entities), 1)
        self.assertEqual(validated.unmapped_entities[0].label, "InventedClass")
        self.assertEqual(len(validated.triplets), 1)
        self.assertEqual(validated.triplets[0].predicate, "hasPressure")
        self.assertEqual(len(validated.unmapped_triplets), 1)

    def test_graph_builder_quarantines_dangling_and_self_loops_and_resolves_surface_forms(self) -> None:
        sys_ent = Entity(
            text="System Alpha",
            label="System",
            start_char=0,
            end_char=12,
            confidence=0.95,
            metadata={"surface_forms": ["Alpha"]},
        )
        eq_ent = Entity(text="Pump-101", label="Equipment", start_char=15, end_char=23, confidence=0.95)
        ghost = Entity(text="MissingNode", label="Equipment", start_char=30, end_char=41, confidence=0.9)

        # Uses surface form "Alpha" as subject
        rel_sf = Relation(
            subject=Entity(text="Alpha", label="System", start_char=0, end_char=5, confidence=0.9),
            predicate="hasEquipment",
            object=eq_ent,
            confidence=0.9,
        )
        rel_self = Relation(subject=sys_ent, predicate="hasSystem", object=sys_ent, confidence=0.9)
        rel_dangling = Relation(subject=sys_ent, predicate="hasEquipment", object=ghost, confidence=0.9)
        dup_trip = Triplet(subject="System Alpha", predicate="hasEquipment", object="Pump-101", confidence=0.8)

        graph = build_knowledge_graph(
            source_file="inputs/sample.md",
            entities=[sys_ent, eq_ent],
            relations=[rel_sf, rel_self, rel_dangling],
            triplets=[dup_trip],
            ontology=self.ontology,
        )
        self.assertEqual(graph["edge_count"], 1)
        self.assertEqual(graph["dropped_edge_count"], 2)
        self.assertEqual(graph["edges"][0]["subject_id"], "e0")
        self.assertEqual(graph["edges"][0]["object_id"], "e1")
        self.assertIn("issue_count", graph["graph_validation"])

    def test_multi_stage_entity_resolution_tags_acronyms_orgs_and_vetoes(self) -> None:
        from pipeline.entity_resolution import MultiStageEntityResolver

        # Stub LLM adjudicator confirming org alias pair
        def fake_adjudicator(batch: list[dict]) -> list[dict]:
            out = []
            for item in batch:
                names = {item["entity_a"]["name"], item["entity_b"]["name"]}
                if names == {"Acme", "Acme Industrial Solutions"}:
                    out.append(
                        {
                            "pair_id": item["pair_id"],
                            "verdict": "same",
                            "canonical_name": "Acme Industrial Solutions",
                            "reason": "corporate short name",
                        }
                    )
                else:
                    out.append({"pair_id": item["pair_id"], "verdict": "different"})
            return out

        chunks = [
            "Process flow diagrams (PFD) cover Conveying System 10-PK-1001 and 10-PK-1002.",
            "Annexure 2.1 and Annexure 2.2 are issued by Acme Industrial Solutions (Acme).",
        ]
        entities = [
            # Compound tag list -> should split into 10-PK-1001 and 10-PK-1002
            Entity(text="system 10-PK-1001, 10-PK-1002", label="System", start_char=0, end_char=29, confidence=0.95),
            # Bare tag misclassified as Equipment + titled tag as System -> should merge as System
            Entity(text="10-PK-1001", label="Equipment", start_char=30, end_char=40, confidence=0.95),
            Entity(text="Conveying System 10-PK-1001", label="System", start_char=45, end_char=72, confidence=0.95),
            # Inline acronym pair -> should merge
            Entity(text="PFD", label="Drawing", start_char=0, end_char=3, confidence=0.95),
            Entity(text="Process flow diagrams (PFD)", label="Drawing", start_char=0, end_char=27, confidence=0.95),
            # Non-tag org variants -> should merge via gray-zone LLM adjudicator
            Entity(text="Acme", label="Organization", start_char=0, end_char=4, confidence=0.95),
            Entity(text="Acme Industrial Solutions", label="Organization", start_char=0, end_char=25, confidence=0.95),
            # Conflicting annexure discriminators -> MUST NOT merge (hard veto)
            Entity(text="Annexure 2.1", label="Document", start_char=0, end_char=12, confidence=0.95),
            Entity(text="Annexure 2.2", label="Document", start_char=15, end_char=27, confidence=0.95),
        ]

        resolver = MultiStageEntityResolver(self.ontology, llm_adjudicator=fake_adjudicator)
        resolved, report = resolver.resolve(entities, chunks=chunks)

        by_text = {e.text: e for e in resolved}
        self.assertIn("10-PK-1001", by_text)
        self.assertEqual(by_text["10-PK-1001"].label, "System")
        self.assertIn("Conveying System 10-PK-1001", by_text["10-PK-1001"].metadata.get("surface_forms", []))
        self.assertIn("10-PK-1002", by_text)
        self.assertIn("Acme Industrial Solutions", by_text)
        self.assertNotIn("Acme", by_text)
        self.assertIn("Annexure 2.1", by_text)
        self.assertIn("Annexure 2.2", by_text)
        self.assertGreaterEqual(report.split_count, 1)
        self.assertGreaterEqual(len(report.type_conflicts_resolved), 1)


if __name__ == "__main__":
    unittest.main()
