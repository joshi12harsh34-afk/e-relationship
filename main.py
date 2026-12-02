"""CLI entrypoint for the Semantica ontology-driven extraction pipeline.

Run from this folder:
  python main.py
  python main.py --file inputs/commercial.md
  python main.py --export-shacl ontology/shapes.ttl
  python main.py --export-docs ontology/domain_docs.md
  python main.py --check-cqs ontology/competency_questions.json
  python main.py --compare-ontology ontology/prev.ttl
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from pipeline.config import INPUT_DIR, ONTOLOGY_PATH, OUTPUT_DIR, ROOT, get_settings
from pipeline.extractor import (
    OntologyGuidedExtractor,
    _dump_entity,
    _dump_rejected,
    _dump_relation,
    _dump_triplet,
    _write_step,
)
from pipeline.graph_builder import build_knowledge_graph
from pipeline.ontology_lifecycle import (
    bootstrap_draft_ontology,
    compare_ontology_versions,
    export_ontology_docs,
    export_shacl_shapes,
    run_competency_checks,
)
from pipeline.ontology_loader import load_domain_ontology
from pipeline.validator import validate_against_schema


def discover_inputs(path: Path | None = None) -> list[Path]:
    if path is not None:
        target = path if path.is_absolute() else ROOT / path
        if target.is_file():
            return [target]
        if target.is_dir():
            return sorted(target.glob("*.md"))
        raise FileNotFoundError(f"Input not found: {target}")
    if not INPUT_DIR.is_dir():
        return []
    return sorted(INPUT_DIR.glob("*.md"))


def process_file(
    path: Path,
    extractor: OntologyGuidedExtractor,
    *,
    min_confidence: float,
    step_dir: Path | None = None,
) -> dict:
    text = path.read_text(encoding="utf-8")
    source_rel = (
        path.resolve().relative_to(ROOT).as_posix()
        if path.resolve().is_relative_to(ROOT)
        else path.name
    )
    print(f"[extract] {path.name} ({len(text)} chars)", flush=True)

    raw = extractor.extract(text, step_dir=step_dir, source_file=source_rel)
    validated = validate_against_schema(
        entities=raw.entities,
        relations=raw.relations,
        triplets=raw.triplets,
        schema=extractor.ontology.schema,
        datatype_properties=extractor.ontology.datatype_properties,
        min_confidence=min_confidence,
        chunks=raw.chunks,
        document_id=source_rel,
        ontology_dict=extractor.ontology.ontology_dict,
        ontology=extractor.ontology,
    )
    _write_step(
        step_dir,
        "06_validated.json",
        {
            "entity_count": len(validated.entities),
            "relation_count": len(validated.relations),
            "triplet_count": len(validated.triplets),
            "unmapped_entity_count": len(validated.unmapped_entities),
            "unmapped_relation_count": len(validated.unmapped_relations),
            "unmapped_triplet_count": len(validated.unmapped_triplets),
            "entities": [_dump_entity(e) for e in validated.entities],
            "relations": [_dump_relation(r) for r in validated.relations],
            "triplets": [_dump_triplet(t) for t in validated.triplets],
            "validation": {
                "entities": validated.entity_validation,
                "relations": validated.relation_validation,
                "triplets": validated.triplet_validation,
            },
            "rejected_count": len(getattr(validated, "rejected", []) or []),
            "rejected": [
                _dump_rejected(r) for r in (getattr(validated, "rejected", []) or [])
            ],
            "warnings": list(validated.warnings),
        },
    )
    _write_step(
        step_dir,
        "unmapped_candidates.json",
        {
            "source": source_rel,
            "unmapped_entity_count": len(validated.unmapped_entities),
            "unmapped_relation_count": len(validated.unmapped_relations),
            "unmapped_triplet_count": len(validated.unmapped_triplets),
            "entities": [_dump_entity(e) for e in validated.unmapped_entities],
            "relations": [_dump_relation(r) for r in validated.unmapped_relations],
            "triplets": [_dump_triplet(t) for t in validated.unmapped_triplets],
        },
    )

    graph = build_knowledge_graph(
        source_file=source_rel,
        entities=validated.entities,
        relations=validated.relations,
        triplets=validated.triplets,
        ontology=extractor.ontology,
    )
    _write_step(step_dir, "07_graph.json", graph)

    return {
        "source": source_rel,
        "ontology": extractor.ontology.lifecycle_summary(),
        "entity_count": len(validated.entities),
        "relation_count": len(validated.relations),
        "triplet_count": len(validated.triplets),
        "unmapped_counts": {
            "entities": len(validated.unmapped_entities),
            "relations": len(validated.unmapped_relations),
            "triplets": len(validated.unmapped_triplets),
        },
        "validation": {
            "entities": validated.entity_validation,
            "relations": validated.relation_validation,
            "triplets": validated.triplet_validation,
        },
        "graph": graph,
        "warnings": raw.warnings + validated.warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Semantica ontology-driven entity/relation/triplet extraction"
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Single .md file or folder (default: inputs/)",
    )
    parser.add_argument(
        "--ontology",
        type=Path,
        default=ONTOLOGY_PATH,
        help="Path to OWL/Turtle ontology file (default: ontology/domain.ttl)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory for JSON (default: outputs/)",
    )
    parser.add_argument(
        "--shacl-tier",
        choices=("basic", "standard", "strict"),
        default=None,
        help="SHACL quality tier (default: settings.shacl_quality_tier / standard)",
    )
    parser.add_argument(
        "--export-shacl",
        type=Path,
        default=None,
        help="Export SHACL shapes from the ontology to this path and exit",
    )
    parser.add_argument(
        "--export-docs",
        type=Path,
        default=None,
        help="Export Markdown documentation for the ontology to this path and exit",
    )
    parser.add_argument(
        "--check-cqs",
        type=Path,
        nargs="?",
        const=ROOT / "ontology" / "competency_questions.json",
        default=None,
        help="Validate ontology coverage against competency questions JSON and exit",
    )
    parser.add_argument(
        "--compare-ontology",
        type=Path,
        default=None,
        help="Compare a base .ttl ontology against --ontology and print diff report",
    )
    parser.add_argument(
        "--propose-schema",
        type=Path,
        default=None,
        help="Induce a draft ontology proposal from unmapped_candidates.json file or outputs directory and exit",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = get_settings()

    if args.propose_schema is not None:
        target = args.propose_schema if args.propose_schema.is_absolute() else ROOT / args.propose_schema
        candidate_files = (
            [target]
            if target.is_file()
            else sorted(target.rglob("unmapped_candidates.json"))
            if target.is_dir()
            else []
        )
        if not candidate_files:
            print(f"No unmapped_candidates.json found at {target}")
            return 1
        cand_entities: list[dict] = []
        cand_rels: list[dict] = []
        for cf in candidate_files:
            payload = json.loads(cf.read_text(encoding="utf-8"))
            for e in payload.get("entities") or []:
                cand_entities.append({"text": e.get("text", ""), "type": e.get("label", "Other")})
            for r in payload.get("relations") or []:
                cand_rels.append(
                    {
                        "source": r.get("subject", ""),
                        "type": r.get("predicate", "otherRelation"),
                        "target": r.get("object", ""),
                    }
                )
        draft = bootstrap_draft_ontology(cand_entities, cand_rels)
        print(json.dumps(draft, indent=2, default=str))
        return 0

    if args.compare_ontology is not None:
        report = compare_ontology_versions(args.compare_ontology, args.ontology)
        print(json.dumps(report, indent=2, default=str))
        return 0

    ontology = load_domain_ontology(args.ontology, quality_tier=args.shacl_tier)
    if args.export_shacl is not None:
        dest = export_shacl_shapes(
            ontology, args.export_shacl, quality_tier=args.shacl_tier
        )
        print(f"[shacl] exported shapes ({ontology.shacl_quality_tier}) -> {dest}")
        return 0
    if args.export_docs is not None:
        dest = export_ontology_docs(ontology, args.export_docs)
        print(f"[docs] exported ontology docs -> {dest}")
        return 0
    if args.check_cqs is not None:
        report = run_competency_checks(ontology, questions_path=args.check_cqs)
        print(json.dumps(report, indent=2, default=str))
        return 0

    provider = (settings.llm_provider or "bedrock").strip().casefold()
    if provider == "bedrock":
        has_creds = bool(
            settings.bedrock_api_key
            or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
            or os.environ.get("AWS_ACCESS_KEY_ID")
        )
        if not has_creds:
            print("Missing Bedrock credentials. Set BEDROCK_API_KEY in .env")
            return 1
    elif provider == "ollama":
        print(f"[llm] provider=ollama model={settings.ollama_model}", flush=True)
    else:
        print(f"Unsupported LLM_PROVIDER={provider!r} (use bedrock or ollama)")
        return 1

    extractor = OntologyGuidedExtractor(ontology=ontology, settings=settings)

    files = discover_inputs(args.file)
    if not files:
        print(f"No .md files found under {INPUT_DIR}")
        return 1

    out_dir = args.out if args.out.is_absolute() else ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    for path in files:
        file_out_dir = out_dir / path.stem
        file_out_dir.mkdir(parents=True, exist_ok=True)
        result = process_file(
            path,
            extractor,
            min_confidence=settings.min_extraction_confidence,
            step_dir=file_out_dir,
        )
        dest = file_out_dir / "extraction.json"
        dest.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        graph = result["graph"]
        print(
            f"[done] {path.name} -> {dest.relative_to(ROOT).as_posix() if dest.is_relative_to(ROOT) else dest} "
            f"(entities={result['entity_count']}, relations={result['relation_count']}, "
            f"triplets={result['triplet_count']}, graph_edges={graph['edge_count']}, "
            f"warnings={len(result['warnings'])})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
